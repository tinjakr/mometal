// Pure-C++20 declarative BlockPlan builders for HF Safetensors & GGUF models.

#include "arch_specs.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace mi::blocks {

namespace {

void push_unique_eos(std::vector<int>& dst, int id, int vocab_size) {
    if (id < 0 || (vocab_size > 0 && id >= vocab_size)) return;
    if (std::find(dst.begin(), dst.end(), id) == dst.end()) {
        dst.push_back(id);
    }
}

void collect_eos_from_json(const Json& obj, std::vector<int>& dst, int vocab_size) {
    if (!obj.is_object() || !obj.contains("eos_token_id")) return;
    const Json& ev = obj["eos_token_id"];
    if (ev.is_int()) {
        push_unique_eos(dst, static_cast<int>(ev.as_int()), vocab_size);
    } else if (ev.is_array()) {
        for (const auto& item : ev.as_array()) {
            if (item.is_int()) push_unique_eos(dst, static_cast<int>(item.as_int()), vocab_size);
        }
    }
}

std::string read_optional_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

int read_int_any(const Json& a, const Json& b, const char* key, int def) {
    if (a.is_object() && a.contains(key) && a[key].is_number()) return static_cast<int>(a[key].as_int(def));
    if (b.is_object() && b.contains(key) && b[key].is_number()) return static_cast<int>(b[key].as_int(def));
    return def;
}

double read_double_any(const Json& a, const Json& b, const char* key, double def) {
    if (a.is_object() && a.contains(key) && a[key].is_number()) return a[key].as_double(def);
    if (b.is_object() && b.contains(key) && b[key].is_number()) return b[key].as_double(def);
    return def;
}

bool read_bool_any(const Json& a, const Json& b, const char* key, bool def) {
    if (a.is_object() && a.contains(key) && a[key].is_bool()) return a[key].as_bool(def);
    if (b.is_object() && b.contains(key) && b[key].is_bool()) return b[key].as_bool(def);
    return def;
}

void reject_unsupported_rope_obj(const Json& obj, const std::string& arch, const std::string& key_name) {
    if (obj.is_null()) return;
    if (!obj.is_object()) {
        throw std::runtime_error(arch + ": unsupported non-object '" + key_name + "'");
    }
    auto check_sub = [&](const Json& sub, const std::string& sub_key) {
        if (!sub.is_object()) return;
        for (const char* tk : {"rope_type", "type"}) {
            if (sub.contains(tk) && sub[tk].is_string()) {
                const std::string rt = sub[tk].as_string();
                if (!rt.empty() && rt != "default") {
                    throw std::runtime_error(
                        arch + ": unsupported '" + sub_key + "." + tk + "' = '" + rt +
                        "' (RoPE scaling is not implemented)");
                }
            }
        }
        if (sub.contains("factor") && sub["factor"].is_number()) {
            const double f = sub["factor"].as_double(1.0);
            if (std::fabs(f - 1.0) > 1e-6) {
                throw std::runtime_error(
                    arch + ": unsupported '" + sub_key + ".factor' = " + std::to_string(f) +
                    " (RoPE scaling is not implemented)");
            }
        }
        for (const char* extra : {"low_freq_factor", "high_freq_factor", "original_max_position_embeddings",
                                  "beta_fast", "beta_slow", "short_factor", "long_factor", "attention_factor"}) {
            if (sub.contains(extra) && !sub[extra].is_null()) {
                throw std::runtime_error(
                    arch + ": unsupported '" + sub_key + "." + extra + "' (RoPE scaling is not implemented)");
            }
        }
    };
    check_sub(obj, key_name);
    for (const char* nested : {"full_attention", "sliding_attention"}) {
        if (obj.contains(nested) && obj[nested].is_object()) {
            check_sub(obj[nested], key_name + "." + nested);
        }
    }
}

void check_quantization_obj(const Json& q, const std::string& arch, const std::string& key_name) {
    if (q.is_null()) return;
    if (!q.is_object()) {
        throw std::runtime_error(arch + ": invalid '" + key_name + "' (expected object)");
    }
    if (arch == "inkling2") return; // Inkling2 uses NVFP4 quantization_config
    if (q.contains("quant_method") && q["quant_method"].is_string()) {
        const std::string qm = q["quant_method"].as_string();
        if (!qm.empty() && qm != "mlx" && qm != "affine" && qm != "none" && qm != "fp8" && qm != "mxfp4") {
            throw std::runtime_error(arch + ": unsupported '" + key_name + ".quant_method' = '" + qm + "'");
        }
    }
    if (q.contains("bits") && q["bits"].is_number()) {
        const int bits = static_cast<int>(q["bits"].as_int(0));
        if (bits != 4 && bits != 6 && bits != 8) {
            throw std::runtime_error(arch + ": unsupported '" + key_name + ".bits' = " + std::to_string(bits) +
                                     " (supported MLX bits: 4, 6, 8)");
        }
    }
    if (q.contains("group_size") && q["group_size"].is_number()) {
        const int gs = static_cast<int>(q["group_size"].as_int(0));
        if (gs != 32 && gs != 64 && gs != 128) {
            throw std::runtime_error(arch + ": unsupported '" + key_name + ".group_size' = " + std::to_string(gs) +
                                     " (supported group_size: 32, 64, 128)");
        }
    }
    if (q.contains("mode") && q["mode"].is_string()) {
        const std::string md = q["mode"].as_string();
        if (!md.empty() && md != "affine" && md != "mxfp4") {
            throw std::runtime_error(arch + ": unsupported '" + key_name + ".mode' = '" + md + "'");
        }
    }
}

const std::unordered_set<std::string>& allowed_keys_for_arch(const std::string& arch) {
    static const std::unordered_set<std::string> kCommon = {
        "architectures", "auto_map", "transformers_version", "torch_dtype", "dtype",
        "use_cache", "initializer_range", "attention_dropout", "pretraining_tp",
        "bos_token_id", "eos_token_id", "pad_token_id", "vocab_size", "model_type",
        "tie_word_embeddings", "quantization", "quantization_config", "generation_config",
        "do_sample", "temperature", "top_k", "top_p", "vision_config", "image_token_id",
        "image_token_index", "video_token_id", "vision_start_token_id", "vision_end_token_id",
        "mm_tokens_per_image", "language_model_only", "text_config", "_name_or_path",
        "model_version", "max_position_embeddings", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
        "rms_norm_eps", "norm_eps", "hidden_act", "hidden_activation", "rope_theta",
        "partial_rotary_factor", "rope_scaling", "rope_parameters", "attention_bias",
        "qkv_bias", "use_qkv_bias", "mlp_bias", "sliding_window", "use_sliding_window", "max_window_layers",
        "layer_types", "attn_logit_softcapping", "attention_logit_softcapping",
        "final_logit_softcapping", "query_pre_attn_scalar", "rope_local_base_freq",
        "sliding_window_pattern", "cache_implementation"
    };
    static const std::unordered_set<std::string> kLfm3 = [&]() {
        auto s = kCommon;
        for (const char* k : {"use_sandwich_norm", "conv_L_cache", "conv_bias", "block_dim",
                              "block_ff_dim", "block_multiple_of", "block_auto_adjust_ff_dim",
                              "block_ffn_dim_multiplier", "block_use_swiglu", "block_use_xavier_init",
                              "block_norm_eps", "full_attn_idxs"}) s.insert(k);
        return s;
    }();
    static const std::unordered_set<std::string> kQwen38 = [&]() {
        auto s = kCommon;
        for (const char* k : {"full_attention_interval", "linear_conv_kernel_dim",
                              "linear_key_head_dim", "linear_num_key_heads", "linear_num_value_heads",
                              "linear_value_head_dim", "mamba_ssm_dtype", "attn_output_gate",
                              "output_gate_type", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"}) s.insert(k);
        return s;
    }();
    static const std::unordered_set<std::string> kQwen4 = [&]() {
        auto s = kQwen38;
        for (const char* k : {"hc_count", "hc_lowrank", "num_experts", "num_experts_per_tok",
                              "moe_intermediate_size", "shared_expert_intermediate_size",
                              "router_aux_loss_coef", "output_router_logits",
                              "indexer_budget", "indexer_compress_ratio", "indexer_head_dim",
                              "indexer_kv_heads", "indexer_n_heads", "mtp",
                              "heads_per_ngram", "make_ngram_vocab_size_divisible_by",
                              "ngram_size", "ngram_vocab_size_base", "split_ngram_parts",
                              "ple_conv_kernel_size", "ple_embed_dim", "ple_layer_ids",
                              "seed"}) s.insert(k);
        return s;
    }();
    static const std::unordered_set<std::string> kInkling2 = [&]() {
        auto s = kCommon;
        for (const char* k : {"attn_res_normalize_values", "d_rel", "local_layer_ids",
                              "log_scaling_alpha", "log_scaling_n_floor", "loop_config",
                              "mlp_gate_softcap", "mlp_up_softcap", "model_max_length",
                              "n_layers_per_attn_res_block", "n_routed_experts", "n_shared_experts",
                              "num_experts_per_tok", "o_bias", "q_bias", "qk_l2_clip_threshold",
                              "rel_extent", "rel_l2_clip_threshold", "route_scale",
                              "sconv_kernel_size", "sliding_window_size", "swa_head_dim",
                              "swa_num_attention_heads", "swa_num_key_value_heads",
                              "unpadded_vocab_size", "use_gate_bias", "use_value_norm_no_gamma",
                              "mtp_config", "mtplx_inkling_precision"}) s.insert(k);
        return s;
    }();
    static const std::unordered_set<std::string> kQwen35Moe = [&]() {
        auto s = kQwen38;
        for (const char* k : {"num_experts", "num_experts_per_tok", "moe_intermediate_size",
                              "shared_expert_intermediate_size", "norm_topk_prob",
                              "router_aux_loss_coef", "output_router_logits", "decoder_sparse_step",
                              "mlp_only_layers"}) s.insert(k);
        return s;
    }();
    static const std::unordered_set<std::string> kStandardMoe = [&]() {
        auto s = kCommon;
        for (const char* k : {"num_experts", "num_local_experts", "num_experts_per_tok",
                              "moe_intermediate_size", "shared_expert_intermediate_size",
                              "norm_topk_prob", "router_aux_loss_coef", "output_router_logits",
                              "decoder_sparse_step", "mlp_only_layers", "router_jitter_noise"}) s.insert(k);
        return s;
    }();
    if (arch == "lfm3") return kLfm3;
    if (arch == "qwen38") return kQwen38;
    if (arch == "qwen3_5_moe") return kQwen35Moe;
    if (arch == "qwen3_moe" || arch == "qwen2_moe" || arch == "mixtral") return kStandardMoe;
    if (arch == "qwen4") return kQwen4;
    if (arch == "inkling2") return kInkling2;
    return kCommon;
}

} // namespace

void validate_hf_config_strict(const Json& cfg) {
    if (!cfg.is_object()) {
        throw std::runtime_error("config.json: top-level JSON must be an object");
    }
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;

    std::string raw_mtype;
    if (tc.contains("model_type") && tc["model_type"].is_string()) {
        raw_mtype = tc["model_type"].as_string();
    } else if (cfg.contains("model_type") && cfg["model_type"].is_string()) {
        raw_mtype = cfg["model_type"].as_string();
    }
    const std::string arch = normalize_arch_name(raw_mtype);
    const bool known_arch = is_block_plan_arch(arch) || arch == "qwen4" || arch == "inkling2";
    if (!known_arch) {
        throw std::runtime_error("config.json: unsupported model_type '" + raw_mtype + "'");
    }

    const auto& allowed = allowed_keys_for_arch(arch);
    auto check_keys = [&](const Json& obj, const std::string& scope) {
        if (!obj.is_object()) return;
        for (const auto& [key, val] : obj.as_object()) {
            if (allowed.find(key) == allowed.end()) {
                throw std::runtime_error(
                    arch + ": unrecognized/unsupported config key '" + scope + key + "'");
            }
        }
    };
    check_keys(cfg, "");
    if (&tc != &cfg) check_keys(tc, "text_config.");

    // Check RoPE scaling & rope_parameters on both top-level and text_config.
    for (const auto& [obj, pfx] : std::vector<std::pair<const Json*, std::string>>{{&cfg, ""}, {&tc, (&tc != &cfg) ? "text_config." : ""}}) {
        if (obj->contains("rope_scaling")) {
            reject_unsupported_rope_obj((*obj)["rope_scaling"], arch, pfx + "rope_scaling");
        }
        if (obj->contains("rope_parameters")) {
            reject_unsupported_rope_obj((*obj)["rope_parameters"], arch, pfx + "rope_parameters");
        }
        for (const char* sc_key : {"attn_logit_softcapping", "attention_logit_softcapping"}) {
            if (obj->contains(sc_key) && (*obj)[sc_key].is_number()) {
                const double v = (*obj)[sc_key].as_double(0.0);
                if (v > 0.0) {
                    throw std::runtime_error(
                        arch + ": unsupported '" + pfx + sc_key + "' = " + std::to_string(v) +
                        " (attention logit softcapping is not implemented)");
                }
            }
        }
        if (obj->contains("mlp_bias") && (*obj)["mlp_bias"].is_bool() && (*obj)["mlp_bias"].as_bool(false)) {
            throw std::runtime_error(arch + ": unsupported '" + pfx + "mlp_bias' = true");
        }
        if (obj->contains("quantization")) {
            check_quantization_obj((*obj)["quantization"], arch, pfx + "quantization");
        }
        if (obj->contains("quantization_config")) {
            check_quantization_obj((*obj)["quantization_config"], arch, pfx + "quantization_config");
        }
    }

    if (is_block_plan_arch(arch)) {
        const bool is_gemma = (arch == "gemma2" || arch == "gemma3");
        for (const char* act_key : {"hidden_act", "hidden_activation"}) {
            const Json* av = nullptr;
            if (tc.contains(act_key) && tc[act_key].is_string()) av = &tc[act_key];
            else if (cfg.contains(act_key) && cfg[act_key].is_string()) av = &cfg[act_key];
            if (av) {
                const std::string act = av->as_string();
                const bool ok = is_gemma
                    ? (act == "gelu_pytorch_tanh" || act == "gelu" || act == "gelu_tanh")
                    : (act == "silu");
                if (!ok) {
                    throw std::runtime_error(arch + ": unsupported '" + act_key + "' = '" + act + "'");
                }
            }
        }
        if (read_bool_any(tc, cfg, "use_sliding_window", false)) {
            const int sw = read_int_any(tc, cfg, "sliding_window", 0);
            if (sw <= 0) {
                throw std::runtime_error(arch + ": 'use_sliding_window' = true requires positive 'sliding_window'");
            }
            const int mwl = read_int_any(tc, cfg, "max_window_layers", 0);
            const int nl = read_int_any(tc, cfg, "num_hidden_layers", 0);
            if (mwl > 0 && nl > 0 && mwl < nl) {
                throw std::runtime_error(
                    arch + ": unsupported partial 'max_window_layers' (" + std::to_string(mwl) +
                    " < num_hidden_layers " + std::to_string(nl) + ")");
            }
        }
    }
}

bool is_block_plan_arch(const std::string& normalized_arch) noexcept {
    return normalized_arch == "lfm3" ||
           normalized_arch == "llama" ||
           normalized_arch == "mistral" ||
           normalized_arch == "mixtral" ||
           normalized_arch == "qwen2" ||
           normalized_arch == "qwen2_moe" ||
           normalized_arch == "qwen3" ||
           normalized_arch == "qwen3_moe" ||
           normalized_arch == "qwen38" ||
           normalized_arch == "qwen3_5_moe" ||
           normalized_arch == "gemma2" ||
           normalized_arch == "gemma3";
}

void validate_block_plan(const BlockPlan& p) {
    if (!is_block_plan_arch(p.arch)) {
        throw std::runtime_error("BlockPlan: unsupported architecture '" + p.arch + "'");
    }
    if (p.hidden_size <= 0 || (p.hidden_size % 64) != 0) {
        throw std::runtime_error("BlockPlan: hidden_size must be a positive multiple of 64 (got " +
                                 std::to_string(p.hidden_size) + ")");
    }
    if (p.num_layers <= 0 || static_cast<int>(p.layers.size()) != p.num_layers) {
        throw std::runtime_error("BlockPlan: layers.size() mismatch with num_layers");
    }
    if (p.intermediate_size < 0 || (p.intermediate_size > 0 && (p.intermediate_size % 64) != 0)) {
        throw std::runtime_error("BlockPlan: intermediate_size must be 0 or a positive multiple of 64 (got " +
                                 std::to_string(p.intermediate_size) + ")");
    }
    if (p.vocab_size <= 0) {
        throw std::runtime_error("BlockPlan: invalid vocab_size");
    }
    if (p.num_attn_layers() > 0) {
        if (p.num_heads <= 0 || p.num_kv_heads <= 0 || (p.num_heads % p.num_kv_heads) != 0) {
            throw std::runtime_error("BlockPlan: invalid num_heads / num_kv_heads");
        }
        if (p.head_dim != 64 && p.head_dim != 128 && p.head_dim != 256) {
            throw std::runtime_error("BlockPlan: head_dim must be 64, 128, or 256 (got " +
                                     std::to_string(p.head_dim) + ")");
        }
    }
    bool any_out_gate = false;
    for (int i = 0; i < p.num_layers; ++i) {
        const auto& l = p.layers[static_cast<size_t>(i)];
        if (l.intermediate_size < 0) {
            throw std::runtime_error("BlockPlan: negative intermediate_size at layer " + std::to_string(i));
        }
        if (l.mlp != MlpKind::MOE_SWIGLU) {
            const int eff_inter = (l.intermediate_size > 0) ? l.intermediate_size : p.intermediate_size;
            if (eff_inter <= 0 || (eff_inter % 64) != 0) {
                throw std::runtime_error("BlockPlan: dense intermediate_size must be a positive multiple of 64 at layer " +
                                         std::to_string(i) + " (got " + std::to_string(eff_inter) + ")");
            }
        }
        if (l.mixer == SeqMixerKind::FULL_ATTENTION || l.mixer == SeqMixerKind::SLIDING_ATTENTION) {
            if (!std::isfinite(l.rope_theta) || l.rope_theta <= 0.0) {
                throw std::runtime_error("BlockPlan: rope_theta must be positive and finite at layer " +
                                         std::to_string(i));
            }
            if (l.mixer == SeqMixerKind::SLIDING_ATTENTION && l.sliding_window <= 0) {
                throw std::runtime_error("BlockPlan: sliding_window must be positive at layer " +
                                         std::to_string(i));
            }
            if (l.has_attn_output_gate) any_out_gate = true;
        } else if (l.mixer == SeqMixerKind::SHORT_CONV) {
            if (l.conv_kernel_size < 2 || l.conv_kernel_size > 16) {
                throw std::runtime_error("BlockPlan: conv_kernel_size out of range [2..16] at layer " +
                                         std::to_string(i));
            }
        } else if (l.mixer == SeqMixerKind::GATED_DELTA_NET) {
            if (l.gdn_num_k_heads <= 0 || l.gdn_num_v_heads <= 0 ||
                (l.gdn_num_v_heads % l.gdn_num_k_heads) != 0 ||
                l.gdn_head_k_dim != 128 ||
                (l.gdn_head_v_dim <= 0 || l.gdn_head_v_dim > 128 || (l.gdn_head_v_dim % 32) != 0) ||
                l.gdn_conv_kernel != 4) {
                throw std::runtime_error("BlockPlan: unsupported GDN dimensions at layer " + std::to_string(i));
            }
        }
        if (l.mlp == MlpKind::MOE_SWIGLU) {
            if (l.moe_num_experts <= 0 || l.moe_num_experts > 1024 ||
                l.moe_top_k <= 0 || l.moe_top_k > l.moe_num_experts || l.moe_top_k > 32 ||
                l.moe_intermediate_size <= 0 || (l.moe_intermediate_size % 32) != 0) {
                throw std::runtime_error("BlockPlan: invalid MoE dimensions at layer " + std::to_string(i));
            }
            if (l.moe_has_shared_expert &&
                (l.moe_shared_intermediate_size <= 0 || (l.moe_shared_intermediate_size % 32) != 0)) {
                throw std::runtime_error("BlockPlan: invalid MoE shared expert size at layer " + std::to_string(i));
            }
        }
    }
    if (p.has_vision && !any_out_gate) {
        throw std::runtime_error("BlockPlan: has_vision=true requires at least one attention layer with has_attn_output_gate=true");
    }
}

BlockPlan build_block_plan_from_hf(const Json& cfg,
                                   const std::string& model_dir,
                                   const std::string& detected_model_pfx,
                                   const std::string& detected_lm_pfx,
                                   bool has_separate_lm_head) {
    validate_hf_config_strict(cfg);
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;

    std::string raw_mtype;
    if (tc.contains("model_type") && tc["model_type"].is_string()) {
        raw_mtype = tc["model_type"].as_string();
    } else if (cfg.contains("model_type") && cfg["model_type"].is_string()) {
        raw_mtype = cfg["model_type"].as_string();
    }
    const std::string arch = normalize_arch_name(raw_mtype);
    if (!is_block_plan_arch(arch)) {
        throw std::runtime_error("build_block_plan_from_hf: unsupported model_type '" + raw_mtype + "'");
    }

    BlockPlan plan;
    plan.arch = arch;
    plan.source_format = ModelFormat::SAFETENSORS_DIR;

    const std::string mpfx = detected_model_pfx.empty() ? "model." : detected_model_pfx;
    const std::string lpfx = detected_lm_pfx;

    plan.hidden_size       = read_int_any(tc, cfg, "hidden_size", 2048);
    plan.intermediate_size = read_int_any(tc, cfg, "intermediate_size", 0);
    plan.num_layers        = read_int_any(tc, cfg, "num_hidden_layers", 0);
    plan.vocab_size        = read_int_any(tc, cfg, "vocab_size", 0);
    plan.num_heads         = read_int_any(tc, cfg, "num_attention_heads", 0);
    plan.num_kv_heads      = read_int_any(tc, cfg, "num_key_value_heads", plan.num_heads);
    plan.head_dim          = read_int_any(tc, cfg, "head_dim",
                                          plan.num_heads > 0 ? (plan.hidden_size / plan.num_heads) : 128);
    if (plan.num_layers < 0) {
        throw std::runtime_error(arch + ": invalid num_hidden_layers (" + std::to_string(plan.num_layers) + ")");
    }

    const double default_eps =
        (arch == "qwen2" || arch == "qwen2_moe" || arch == "qwen3" ||
         arch == "qwen3_moe" || arch == "qwen38" || arch == "qwen3_5_moe" ||
         arch == "gemma2" || arch == "gemma3") ? 1e-6 : 1e-5;
    const double eps_val = read_double_any(tc, cfg, "norm_eps",
                                           read_double_any(tc, cfg, "rms_norm_eps", default_eps));
    plan.norm_eps = static_cast<float>(eps_val);

    const bool default_tie = (arch == "lfm3" || arch == "gemma2" || arch == "gemma3");
    plan.tie_word_embeddings = read_bool_any(tc, cfg, "tie_word_embeddings", default_tie);
    plan.default_max_context = std::clamp(read_int_any(tc, cfg, "max_position_embeddings", 32768), 1, 131072);
    plan.default_kv_bits     = (arch == "lfm3") ? 16 : 8;

    plan.embed_tokens = mpfx + "embed_tokens";
    plan.lm_head      = (!plan.tie_word_embeddings && has_separate_lm_head) ? (lpfx + "lm_head") : "";

    collect_eos_from_json(tc, plan.eos_token_ids, plan.vocab_size);
    collect_eos_from_json(cfg, plan.eos_token_ids, plan.vocab_size);
    if (!model_dir.empty()) {
        const std::string gc = read_optional_file(model_dir + "/generation_config.json");
        if (!gc.empty()) {
            try {
                collect_eos_from_json(parse_json(gc), plan.eos_token_ids, plan.vocab_size);
            } catch (...) {}
        }
    }

    // Architecture-specific global conventions & per-layer plans
    if (arch == "lfm3") {
        plan.norm_kind  = NormKind::RMS_DIRECT;
        plan.rope_kind  = RopeKind::ZERO_TAIL_PARTIAL;
        plan.final_norm = mpfx + "embedding_norm.weight";

        const bool use_sandwich = read_bool_any(tc, cfg, "use_sandwich_norm", true);
        const int conv_L        = read_int_any(tc, cfg, "conv_L_cache", 7);
        const bool conv_bias    = read_bool_any(tc, cfg, "conv_bias", false);
        const int sw            = read_int_any(tc, cfg, "sliding_window", 256);

        double full_theta = read_double_any(tc, cfg, "rope_theta", 1000000.0);
        double full_prf   = 0.5;
        double sl_theta   = 10000.0;
        double sl_prf     = 1.0;
        const Json* rp_ptr = (tc.contains("rope_parameters") && tc["rope_parameters"].is_object())
            ? &tc["rope_parameters"]
            : ((cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object()) ? &cfg["rope_parameters"] : nullptr);
        if (rp_ptr != nullptr) {
            const Json& rp = *rp_ptr;
            if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
                const Json& fp = rp["full_attention"];
                if (fp.contains("rope_theta") && fp["rope_theta"].is_number()) {
                    full_theta = fp["rope_theta"].as_double(full_theta);
                }
                if (fp.contains("partial_rotary_factor") && fp["partial_rotary_factor"].is_number()) {
                    full_prf = fp["partial_rotary_factor"].as_double(full_prf);
                }
            }
            if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
                const Json& sp = rp["sliding_attention"];
                if (sp.contains("rope_theta") && sp["rope_theta"].is_number()) {
                    sl_theta = sp["rope_theta"].as_double(sl_theta);
                }
                if (sp.contains("partial_rotary_factor") && sp["partial_rotary_factor"].is_number()) {
                    sl_prf = sp["partial_rotary_factor"].as_double(sl_prf);
                }
            }
        }
        const int half_hd = std::max(0, plan.head_dim / 2);
        const int full_rot_dim = static_cast<int>(std::lround(full_prf * static_cast<double>(plan.head_dim)));
        const uint32_t full_angles = static_cast<uint32_t>(std::clamp(full_rot_dim / 2, 0, half_hd));
        const int sl_rot_dim = static_cast<int>(std::lround(sl_prf * static_cast<double>(plan.head_dim)));
        const uint32_t sl_angles = static_cast<uint32_t>(std::clamp(sl_rot_dim / 2, 0, half_hd));

        const Json* lt_ptr = (tc.contains("layer_types") && tc["layer_types"].is_array())
            ? &tc["layer_types"]
            : ((cfg.contains("layer_types") && cfg["layer_types"].is_array()) ? &cfg["layer_types"] : nullptr);
        if (lt_ptr == nullptr || static_cast<int>(lt_ptr->as_array().size()) != plan.num_layers) {
            throw std::runtime_error("lfm3: config.json missing layer_types array matching num_hidden_layers");
        }
        const auto& ltypes = lt_ptr->as_array();
        plan.layers.resize(static_cast<size_t>(plan.num_layers));
        for (int i = 0; i < plan.num_layers; ++i) {
            LayerPlan& lp = plan.layers[static_cast<size_t>(i)];
            const std::string p = mpfx + "layers." + std::to_string(i) + ".";
            if (!ltypes[static_cast<size_t>(i)].is_string()) {
                throw std::runtime_error("lfm3: non-string layer_types[" + std::to_string(i) + "]");
            }
            const std::string lt = ltypes[static_cast<size_t>(i)].as_string();

            lp.mlp      = MlpKind::SWIGLU;
            lp.residual = use_sandwich ? ResidualStyle::SANDWICH_NORM : ResidualStyle::PRE_NORM;
            lp.weights.pre_mixer_norm = p + "operator_norm.weight";
            lp.weights.pre_mlp_norm   = p + "ffn_norm.weight";
            if (use_sandwich) {
                lp.weights.post_mixer_norm = p + "post_operator_norm.weight";
                lp.weights.post_mlp_norm   = p + "post_ffn_norm.weight";
            }
            lp.weights.mlp_gate = p + "feed_forward.w1";
            lp.weights.mlp_up   = p + "feed_forward.w3";
            lp.weights.mlp_down = p + "feed_forward.w2";

            if (lt == "conv") {
                lp.mixer            = SeqMixerKind::SHORT_CONV;
                lp.conv_kernel_size = conv_L;
                lp.conv_has_bias    = conv_bias;
                lp.weights.conv_in_proj  = p + "conv.in_proj";
                lp.weights.conv_out_proj = p + "conv.out_proj";
                lp.weights.conv_weight   = p + "conv.conv.weight";
                if (conv_bias) lp.weights.conv_bias = p + "conv.conv.bias";
            } else if (lt == "full_attention" || lt == "sliding_attention") {
                const bool is_sl = (lt == "sliding_attention");
                lp.mixer                = is_sl ? SeqMixerKind::SLIDING_ATTENTION : SeqMixerKind::FULL_ATTENTION;
                lp.sliding_window       = is_sl ? sw : 0;
                lp.rope_theta           = is_sl ? sl_theta : full_theta;
                lp.rope_angles          = is_sl ? sl_angles : full_angles;
                lp.has_qk_norm          = true;
                lp.has_attn_scalar_gate = true;
                lp.weights.q_proj         = p + "self_attn.q_proj";
                lp.weights.k_proj         = p + "self_attn.k_proj";
                lp.weights.v_proj         = p + "self_attn.v_proj";
                lp.weights.o_proj         = p + "self_attn.o_proj";
                lp.weights.attn_gate_proj = p + "self_attn.gate_proj";
                lp.weights.q_norm         = p + "self_attn.q_norm.weight";
                lp.weights.k_norm         = p + "self_attn.k_norm.weight";
            } else {
                throw std::runtime_error("lfm3: unknown layer_types[" + std::to_string(i) + "] = " + lt);
            }
        }
    } else if (arch == "qwen38" || arch == "qwen3_5_moe") {
        // Declarative Qwen3.5 / Qwen3.8 dense & MoE recipe (GDN + Full Attention w/ output gate + MRoPE + Vision).
        // Matches Qwen38Model + MLX Qwen3.5/3.8 checkpoints (RMS_DIRECT weights).
        const bool is_moe = (arch == "qwen3_5_moe");
        plan.norm_kind  = NormKind::RMS_DIRECT;
        plan.final_norm = mpfx + "norm.weight";
        plan.default_kv_bits = 8;

        double rope_theta = read_double_any(tc, cfg, "rope_theta", 10000000.0);
        double prf        = read_double_any(tc, cfg, "partial_rotary_factor", 0.25);
        const Json* rp_ptr = (tc.contains("rope_parameters") && tc["rope_parameters"].is_object())
            ? &tc["rope_parameters"]
            : ((cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object()) ? &cfg["rope_parameters"] : nullptr);
        if (rp_ptr != nullptr) {
            const Json& rp = *rp_ptr;
            if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) {
                rope_theta = rp["rope_theta"].as_double(rope_theta);
            }
            if (rp.contains("partial_rotary_factor") && rp["partial_rotary_factor"].is_number()) {
                prf = rp["partial_rotary_factor"].as_double(prf);
            }
            plan.mrope_interleaved = read_bool_any(rp, tc, "mrope_interleaved", true);
            if (rp.contains("mrope_section") && rp["mrope_section"].is_array()) {
                const auto& ms = rp["mrope_section"].as_array();
                for (size_t s = 0; s < std::min<size_t>(3u, ms.size()); ++s) {
                    if (ms[s].is_number()) {
                        plan.mrope_section[s] = static_cast<int>(ms[s].as_int(0));
                    }
                }
            }
        }
        const int rot_dim = static_cast<int>(std::lround(prf * static_cast<double>(plan.head_dim)));
        const uint32_t rot_angles = (plan.head_dim >= 2)
            ? static_cast<uint32_t>(std::clamp(rot_dim / 2, 1, plan.head_dim / 2))
            : 0u;
        plan.rope_kind = (plan.head_dim >= 2 && rot_angles < static_cast<uint32_t>(plan.head_dim / 2))
            ? RopeKind::NEOX_PARTIAL
            : RopeKind::NEOX_FULL;

        if (cfg.contains("vision_config") && cfg["vision_config"].is_object()) {
            plan.has_vision = true;
            plan.image_token_id = read_int_any(cfg, tc, "image_token_id", 248056);
        }

        const int full_interval   = std::max(1, read_int_any(tc, cfg, "full_attention_interval", 4));
        const int gdn_hk          = read_int_any(tc, cfg, "linear_num_key_heads", 16);
        const int gdn_hv          = read_int_any(tc, cfg, "linear_num_value_heads", 48);
        const int gdn_dk          = read_int_any(tc, cfg, "linear_key_head_dim", 128);
        const int gdn_dv          = read_int_any(tc, cfg, "linear_value_head_dim", 128);
        const int gdn_conv_k      = read_int_any(tc, cfg, "linear_conv_kernel_dim", 4);
        const bool attn_out_gate  = read_bool_any(tc, cfg, "attn_output_gate", true);
        std::string gate_type_str = "swish";
        if (tc.contains("output_gate_type") && tc["output_gate_type"].is_string()) {
            gate_type_str = tc["output_gate_type"].as_string();
        } else if (cfg.contains("output_gate_type") && cfg["output_gate_type"].is_string()) {
            gate_type_str = cfg["output_gate_type"].as_string();
        }
        const bool gdn_sig = (gate_type_str == "sigmoid");

        const int moe_E  = is_moe ? read_int_any(tc, cfg, "num_experts", 0) : 0;
        const int moe_K  = is_moe ? read_int_any(tc, cfg, "num_experts_per_tok", 8) : 0;
        const int moe_I  = is_moe ? read_int_any(tc, cfg, "moe_intermediate_size", 0) : 0;
        const int moe_SI = is_moe ? read_int_any(tc, cfg, "shared_expert_intermediate_size", 0) : 0;
        const bool moe_norm_p = read_bool_any(tc, cfg, "norm_topk_prob", true);
        const int sparse_step = std::max(1, read_int_any(tc, cfg, "decoder_sparse_step", 1));
        std::unordered_set<int> mlp_only;
        const Json* mlp_only_ptr = (tc.contains("mlp_only_layers") && tc["mlp_only_layers"].is_array())
            ? &tc["mlp_only_layers"]
            : ((cfg.contains("mlp_only_layers") && cfg["mlp_only_layers"].is_array()) ? &cfg["mlp_only_layers"] : nullptr);
        if (mlp_only_ptr != nullptr) {
            for (const auto& item : mlp_only_ptr->as_array()) {
                if (item.is_int()) mlp_only.insert(static_cast<int>(item.as_int()));
            }
        }

        const Json* lt_ptr = nullptr;
        if (tc.contains("layer_types") && !tc["layer_types"].is_null()) {
            lt_ptr = &tc["layer_types"];
        } else if (cfg.contains("layer_types") && !cfg["layer_types"].is_null()) {
            lt_ptr = &cfg["layer_types"];
        }
        if (lt_ptr != nullptr) {
            if (!lt_ptr->is_array() || static_cast<int>(lt_ptr->as_array().size()) != plan.num_layers) {
                throw std::runtime_error(arch + ": layer_types must be an array matching num_hidden_layers");
            }
        }

        plan.layers.resize(static_cast<size_t>(plan.num_layers));
        for (int i = 0; i < plan.num_layers; ++i) {
            LayerPlan& lp = plan.layers[static_cast<size_t>(i)];
            const std::string p = mpfx + "layers." + std::to_string(i) + ".";

            bool is_linear = (((i + 1) % full_interval) != 0);
            if (lt_ptr != nullptr) {
                const Json& item = lt_ptr->as_array()[static_cast<size_t>(i)];
                if (!item.is_string()) {
                    throw std::runtime_error(arch + ": non-string layer_types[" + std::to_string(i) + "]");
                }
                const std::string lt = item.as_string();
                if (lt == "linear_attention") {
                    is_linear = true;
                } else if (lt == "full_attention") {
                    is_linear = false;
                } else {
                    throw std::runtime_error(arch + ": unsupported layer_types[" + std::to_string(i) + "] = '" + lt + "'");
                }
            }

            lp.residual = ResidualStyle::PRE_NORM;
            lp.weights.pre_mixer_norm = p + "input_layernorm.weight";
            lp.weights.pre_mlp_norm   = p + "post_attention_layernorm.weight";

            if (is_linear) {
                lp.mixer            = SeqMixerKind::GATED_DELTA_NET;
                lp.gdn_num_k_heads  = gdn_hk;
                lp.gdn_num_v_heads  = gdn_hv;
                lp.gdn_head_k_dim   = gdn_dk;
                lp.gdn_head_v_dim   = gdn_dv;
                lp.gdn_conv_kernel  = gdn_conv_k;
                lp.gdn_gate_sigmoid = gdn_sig;

                lp.weights.gdn_in_qkv   = p + "linear_attn.in_proj_qkv";
                lp.weights.gdn_in_z     = p + "linear_attn.in_proj_z";
                lp.weights.gdn_in_a     = p + "linear_attn.in_proj_a";
                lp.weights.gdn_in_b     = p + "linear_attn.in_proj_b";
                lp.weights.gdn_out_proj = p + "linear_attn.out_proj";
                lp.weights.gdn_conv1d_w = p + "linear_attn.conv1d.weight";
                lp.weights.gdn_a_log    = p + "linear_attn.A_log";
                lp.weights.gdn_dt_bias  = p + "linear_attn.dt_bias";
                lp.weights.gdn_norm     = p + "linear_attn.norm.weight";
            } else {
                lp.mixer                = SeqMixerKind::FULL_ATTENTION;
                lp.has_qk_norm          = true;
                lp.has_attn_output_gate = attn_out_gate;
                lp.rope_theta           = rope_theta;
                lp.rope_angles          = rot_angles;

                lp.weights.q_proj = p + "self_attn.q_proj";
                lp.weights.k_proj = p + "self_attn.k_proj";
                lp.weights.v_proj = p + "self_attn.v_proj";
                lp.weights.o_proj = p + "self_attn.o_proj";
                lp.weights.q_norm = p + "self_attn.q_norm.weight";
                lp.weights.k_norm = p + "self_attn.k_norm.weight";
            }

            const bool layer_is_moe = is_moe && moe_E > 0 && ((i + 1) % sparse_step == 0) &&
                                      (mlp_only.find(i) == mlp_only.end());
            if (layer_is_moe) {
                lp.mlp                          = MlpKind::MOE_SWIGLU;
                lp.moe_num_experts              = moe_E;
                lp.moe_top_k                    = moe_K;
                lp.moe_intermediate_size        = moe_I;
                lp.moe_norm_topk_prob           = moe_norm_p;
                lp.moe_router_kind              = 0u;
                lp.moe_has_shared_expert        = (moe_SI > 0);
                lp.moe_shared_intermediate_size = moe_SI;
                lp.moe_has_shared_gate          = (moe_SI > 0);
                lp.moe_stacked_experts          = false;

                lp.weights.moe_router      = p + "mlp.gate";
                lp.weights.moe_expert_gate = p + "mlp.experts.{e}.gate_proj";
                lp.weights.moe_expert_up   = p + "mlp.experts.{e}.up_proj";
                lp.weights.moe_expert_down = p + "mlp.experts.{e}.down_proj";
                if (moe_SI > 0) {
                    lp.weights.moe_shared_gate   = p + "mlp.shared_expert.gate_proj";
                    lp.weights.moe_shared_up     = p + "mlp.shared_expert.up_proj";
                    lp.weights.moe_shared_down   = p + "mlp.shared_expert.down_proj";
                    lp.weights.moe_shared_router = p + "mlp.shared_expert_gate";
                }
            } else {
                lp.mlp = MlpKind::SWIGLU;
                lp.weights.mlp_gate = p + "mlp.gate_proj";
                lp.weights.mlp_up   = p + "mlp.up_proj";
                lp.weights.mlp_down = p + "mlp.down_proj";
            }
        }
    } else {
        // Standard HuggingFace Transformer family: llama, mistral, mixtral, qwen2, qwen2_moe, qwen3, qwen3_moe, gemma2, gemma3
        const bool is_gemma     = (arch == "gemma2" || arch == "gemma3");
        const bool is_gemma2    = (arch == "gemma2");
        const bool is_gemma3    = (arch == "gemma3");
        const bool is_qwen2     = (arch == "qwen2" || arch == "qwen2_moe");
        const bool is_qwen3     = (arch == "qwen3" || arch == "qwen3_moe");
        const bool is_mixtral   = (arch == "mixtral");
        const bool is_std_moe   = (arch == "qwen3_moe" || arch == "qwen2_moe" || is_mixtral);

        plan.norm_kind  = is_gemma ? NormKind::RMS_PLUS_ONE : NormKind::RMS_DIRECT;
        plan.final_norm = mpfx + "norm.weight";
        plan.embed_scale = is_gemma ? std::sqrt(static_cast<float>(plan.hidden_size)) : 1.0f;

        if (is_gemma) {
            const double q_scalar = read_double_any(tc, cfg, "query_pre_attn_scalar", static_cast<double>(plan.head_dim));
            if (q_scalar > 0.0) {
                plan.attn_scale_override = static_cast<float>(1.0 / std::sqrt(q_scalar));
            }
            plan.final_logit_softcap = static_cast<float>(read_double_any(tc, cfg, "final_logit_softcapping", 0.0));
        }

        double base_theta = read_double_any(tc, cfg, "rope_theta",
                                            (is_qwen2 || is_qwen3 || is_gemma3) ? 1000000.0 : 10000.0);
        double local_theta = read_double_any(tc, cfg, "rope_local_base_freq", 10000.0);
        double prf = read_double_any(tc, cfg, "partial_rotary_factor", 1.0);
        double sl_prf = prf;
        bool has_sl_theta = is_gemma3 ||
            (tc.contains("rope_local_base_freq") && tc["rope_local_base_freq"].is_number()) ||
            (cfg.contains("rope_local_base_freq") && cfg["rope_local_base_freq"].is_number());
        const Json* rp_ptr = (tc.contains("rope_parameters") && tc["rope_parameters"].is_object())
            ? &tc["rope_parameters"]
            : ((cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object()) ? &cfg["rope_parameters"] : nullptr);
        if (rp_ptr != nullptr) {
            const Json& rp = *rp_ptr;
            if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) {
                base_theta = rp["rope_theta"].as_double(base_theta);
            }
            if (rp.contains("partial_rotary_factor") && rp["partial_rotary_factor"].is_number()) {
                prf = rp["partial_rotary_factor"].as_double(prf);
                sl_prf = prf;
            }
            if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
                const Json& fp = rp["full_attention"];
                if (fp.contains("rope_theta") && fp["rope_theta"].is_number()) {
                    base_theta = fp["rope_theta"].as_double(base_theta);
                }
                if (fp.contains("partial_rotary_factor") && fp["partial_rotary_factor"].is_number()) {
                    prf = fp["partial_rotary_factor"].as_double(prf);
                }
            }
            if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
                const Json& sp = rp["sliding_attention"];
                if (sp.contains("rope_theta") && sp["rope_theta"].is_number()) {
                    local_theta = sp["rope_theta"].as_double(local_theta);
                    has_sl_theta = true;
                }
                if (sp.contains("partial_rotary_factor") && sp["partial_rotary_factor"].is_number()) {
                    sl_prf = sp["partial_rotary_factor"].as_double(sl_prf);
                }
            }
        }
        const int base_rot_dim = static_cast<int>(std::lround(prf * static_cast<double>(plan.head_dim)));
        const uint32_t base_angles = (plan.head_dim >= 2)
            ? static_cast<uint32_t>(std::clamp(base_rot_dim / 2, 1, plan.head_dim / 2))
            : 0u;
        const int sl_rot_dim = static_cast<int>(std::lround(sl_prf * static_cast<double>(plan.head_dim)));
        const uint32_t sl_angles = (plan.head_dim >= 2)
            ? static_cast<uint32_t>(std::clamp(sl_rot_dim / 2, 1, plan.head_dim / 2))
            : 0u;
        plan.rope_kind = (plan.head_dim >= 2 && std::min(base_angles, sl_angles) < static_cast<uint32_t>(plan.head_dim / 2))
            ? RopeKind::NEOX_PARTIAL
            : RopeKind::NEOX_FULL;

        const int sliding_win = read_int_any(tc, cfg, "sliding_window", 0);
        const bool use_sw = read_bool_any(tc, cfg, "use_sliding_window", (arch == "mistral" || is_mixtral));
        const int gemma3_pattern = read_int_any(tc, cfg, "sliding_window_pattern", 6);
        const bool attn_bias = read_bool_any(tc, cfg, "attention_bias", false);
        const bool qkv_bias = is_qwen2
            ? read_bool_any(tc, cfg, "use_qkv_bias",
                            read_bool_any(tc, cfg, "qkv_bias",
                                          read_bool_any(tc, cfg, "attention_bias", true)))
            : read_bool_any(tc, cfg, "use_qkv_bias",
                            read_bool_any(tc, cfg, "qkv_bias", attn_bias));
        const bool o_bias = (!is_qwen2 && attn_bias);
        const bool has_qk_norm = (is_qwen3 || is_gemma3);

        const int moe_E  = is_std_moe ? read_int_any(tc, cfg, is_mixtral ? "num_local_experts" : "num_experts",
                                                     read_int_any(tc, cfg, "num_experts", 0)) : 0;
        const int moe_K  = is_std_moe ? read_int_any(tc, cfg, "num_experts_per_tok", 2) : 0;
        const int moe_I  = is_std_moe ? read_int_any(tc, cfg, "moe_intermediate_size", plan.intermediate_size) : 0;
        const int moe_SI = is_std_moe ? read_int_any(tc, cfg, "shared_expert_intermediate_size", 0) : 0;
        const bool moe_norm_p = read_bool_any(tc, cfg, "norm_topk_prob", is_mixtral);
        const int sparse_step = std::max(1, read_int_any(tc, cfg, "decoder_sparse_step", 1));
        std::unordered_set<int> mlp_only;
        const Json* mlp_only_ptr = (tc.contains("mlp_only_layers") && tc["mlp_only_layers"].is_array())
            ? &tc["mlp_only_layers"]
            : ((cfg.contains("mlp_only_layers") && cfg["mlp_only_layers"].is_array()) ? &cfg["mlp_only_layers"] : nullptr);
        if (mlp_only_ptr != nullptr) {
            for (const auto& item : mlp_only_ptr->as_array()) {
                if (item.is_int()) mlp_only.insert(static_cast<int>(item.as_int()));
            }
        }

        const Json* lt_ptr = nullptr;
        if (tc.contains("layer_types") && !tc["layer_types"].is_null()) {
            lt_ptr = &tc["layer_types"];
        } else if (cfg.contains("layer_types") && !cfg["layer_types"].is_null()) {
            lt_ptr = &cfg["layer_types"];
        }
        if (lt_ptr != nullptr) {
            if (!lt_ptr->is_array() || static_cast<int>(lt_ptr->as_array().size()) != plan.num_layers) {
                throw std::runtime_error(arch + ": layer_types must be an array matching num_hidden_layers");
            }
        }

        plan.layers.resize(static_cast<size_t>(plan.num_layers));
        for (int i = 0; i < plan.num_layers; ++i) {
            LayerPlan& lp = plan.layers[static_cast<size_t>(i)];
            const std::string p = mpfx + "layers." + std::to_string(i) + ".";

            bool is_sliding = false;
            if (lt_ptr != nullptr) {
                const Json& item = lt_ptr->as_array()[static_cast<size_t>(i)];
                if (!item.is_string()) {
                    throw std::runtime_error(arch + ": non-string layer_types[" + std::to_string(i) + "]");
                }
                const std::string lt = item.as_string();
                if (lt == "sliding_attention") {
                    is_sliding = true;
                } else if (lt == "full_attention") {
                    is_sliding = false;
                } else {
                    throw std::runtime_error(arch + ": unsupported layer_types[" + std::to_string(i) + "] = '" + lt + "'");
                }
            } else if (is_gemma3 && sliding_win > 0) {
                is_sliding = (((i + 1) % std::max(1, gemma3_pattern)) != 0);
            } else if (is_gemma2 && sliding_win > 0) {
                is_sliding = ((i % 2) == 0);
            } else if ((arch == "mistral" || is_mixtral || is_qwen2) && use_sw && sliding_win > 0) {
                is_sliding = true;
            }

            lp.mixer          = (is_sliding && sliding_win > 0) ? SeqMixerKind::SLIDING_ATTENTION : SeqMixerKind::FULL_ATTENTION;
            lp.sliding_window = (is_sliding && sliding_win > 0) ? sliding_win : 0;
            lp.residual       = is_gemma ? ResidualStyle::SANDWICH_NORM : ResidualStyle::PRE_NORM;
            lp.has_qk_norm    = has_qk_norm;
            lp.has_qkv_bias   = qkv_bias;
            lp.has_o_bias     = o_bias;
            lp.rope_theta     = (is_sliding && has_sl_theta) ? local_theta : base_theta;
            lp.rope_angles    = is_sliding ? sl_angles : base_angles;

            lp.weights.pre_mixer_norm = p + "input_layernorm.weight";
            if (is_gemma) {
                lp.weights.post_mixer_norm = p + "post_attention_layernorm.weight";
                lp.weights.pre_mlp_norm    = p + "pre_feedforward_layernorm.weight";
                lp.weights.post_mlp_norm   = p + "post_feedforward_layernorm.weight";
            } else {
                lp.weights.pre_mlp_norm = p + "post_attention_layernorm.weight";
            }

            lp.weights.q_proj = p + "self_attn.q_proj";
            lp.weights.k_proj = p + "self_attn.k_proj";
            lp.weights.v_proj = p + "self_attn.v_proj";
            lp.weights.o_proj = p + "self_attn.o_proj";
            if (qkv_bias) {
                lp.weights.q_bias = p + "self_attn.q_proj.bias";
                lp.weights.k_bias = p + "self_attn.k_proj.bias";
                lp.weights.v_bias = p + "self_attn.v_proj.bias";
            }
            if (o_bias) {
                lp.weights.o_bias = p + "self_attn.o_proj.bias";
            }
            if (has_qk_norm) {
                lp.weights.q_norm = p + "self_attn.q_norm.weight";
                lp.weights.k_norm = p + "self_attn.k_norm.weight";
            }

            const bool layer_is_moe = is_std_moe && moe_E > 0 && ((i + 1) % sparse_step == 0) &&
                                      (mlp_only.find(i) == mlp_only.end());
            if (layer_is_moe) {
                lp.mlp                          = MlpKind::MOE_SWIGLU;
                lp.moe_num_experts              = moe_E;
                lp.moe_top_k                    = moe_K;
                lp.moe_intermediate_size        = moe_I;
                lp.moe_norm_topk_prob           = moe_norm_p;
                lp.moe_router_kind              = 0u;
                lp.moe_has_shared_expert        = (moe_SI > 0);
                lp.moe_shared_intermediate_size = moe_SI;
                lp.moe_has_shared_gate          = (moe_SI > 0);
                lp.moe_stacked_experts          = false;

                if (is_mixtral) {
                    lp.weights.moe_router      = p + "block_sparse_moe.gate";
                    lp.weights.moe_expert_gate = p + "block_sparse_moe.experts.{e}.w1";
                    lp.weights.moe_expert_up   = p + "block_sparse_moe.experts.{e}.w3";
                    lp.weights.moe_expert_down = p + "block_sparse_moe.experts.{e}.w2";
                } else {
                    lp.weights.moe_router      = p + "mlp.gate";
                    lp.weights.moe_expert_gate = p + "mlp.experts.{e}.gate_proj";
                    lp.weights.moe_expert_up   = p + "mlp.experts.{e}.up_proj";
                    lp.weights.moe_expert_down = p + "mlp.experts.{e}.down_proj";
                    if (moe_SI > 0) {
                        lp.weights.moe_shared_gate   = p + "mlp.shared_expert.gate_proj";
                        lp.weights.moe_shared_up     = p + "mlp.shared_expert.up_proj";
                        lp.weights.moe_shared_down   = p + "mlp.shared_expert.down_proj";
                        lp.weights.moe_shared_router = p + "mlp.shared_expert_gate";
                    }
                }
            } else {
                lp.mlp = is_gemma ? MlpKind::GEGLU : MlpKind::SWIGLU;
                lp.weights.mlp_gate = p + "mlp.gate_proj";
                lp.weights.mlp_up   = p + "mlp.up_proj";
                lp.weights.mlp_down = p + "mlp.down_proj";
            }
        }
    }

    validate_block_plan(plan);
    return plan;
}

BlockPlan build_block_plan_from_gguf(const GgufFile& gguf) {
    if (!gguf.valid()) {
        throw std::runtime_error("build_block_plan_from_gguf: invalid GgufFile");
    }
    const std::string raw_arch = gguf.arch();
    const std::string arch = normalize_arch_name(raw_arch);
    if (!is_block_plan_arch(arch)) {
        throw std::runtime_error("build_block_plan_from_gguf: unsupported GGUF architecture '" + raw_arch + "'");
    }
    if (arch == "lfm3" || arch == "qwen38" || arch == "qwen3_5_moe") {
        throw std::runtime_error(
            "build_block_plan_from_gguf: unsupported GGUF hybrid architecture '" + raw_arch +
            "' (normalized '" + arch + "'; hybrid GGUF layer schemas are not implemented)");
    }

    auto k = [&](const std::string& suffix) -> std::string {
        return raw_arch + "." + suffix;
    };

    const bool is_qwen_family = (arch == "qwen2" || arch == "qwen2_moe" || arch == "qwen3" || arch == "qwen3_moe");

    BlockPlan plan;
    plan.arch = arch;
    plan.source_format = (gguf.shards().size() > 1u) ? ModelFormat::GGUF_DIR : ModelFormat::GGUF_FILE;

    plan.num_layers        = static_cast<int>(gguf.get_i64(k("block_count"), 0));
    plan.hidden_size       = static_cast<int>(gguf.get_i64(k("embedding_length"), 0));
    plan.intermediate_size = static_cast<int>(gguf.get_i64(k("feed_forward_length"), 0));
    plan.num_heads         = static_cast<int>(gguf.get_i64(k("attention.head_count"), 0));
    plan.num_kv_heads      = static_cast<int>(gguf.get_i64(k("attention.head_count_kv"), plan.num_heads));
    plan.norm_eps          = static_cast<float>(gguf.get_f64(
        k("attention.layer_norm_rms_epsilon"),
        (is_qwen_family || arch == "gemma2" || arch == "gemma3") ? 1e-6 : 1e-5));
    plan.default_max_context = std::clamp(static_cast<int>(gguf.get_i64(k("context_length"), 32768)), 1, 131072);
    plan.default_kv_bits     = 8;

    const GgufTensorInfo& emb_t = gguf.get_tensor("token_embd.weight");
    plan.vocab_size = static_cast<int>(emb_t.out_dim());
    if (plan.hidden_size == 0) plan.hidden_size = static_cast<int>(emb_t.in_dim());
    plan.head_dim          = static_cast<int>(gguf.get_i64(
        k("attention.key_length"),
        plan.num_heads > 0 ? (plan.hidden_size / plan.num_heads) : 128));

    plan.embed_tokens = "token_embd.weight";
    plan.final_norm   = "output_norm.weight";
    const bool has_output_w = gguf.has_tensor("output.weight");
    plan.tie_word_embeddings = !has_output_w;
    plan.lm_head = has_output_w ? "output.weight" : "";

    if (gguf.has_kv("tokenizer.ggml.eos_token_id")) {
        push_unique_eos(plan.eos_token_ids, static_cast<int>(gguf.get_i64("tokenizer.ggml.eos_token_id", -1)), plan.vocab_size);
    }
    if (gguf.has_kv("tokenizer.ggml.eot_token_id")) {
        push_unique_eos(plan.eos_token_ids, static_cast<int>(gguf.get_i64("tokenizer.ggml.eot_token_id", -1)), plan.vocab_size);
    }

    const bool is_gemma  = (arch == "gemma2" || arch == "gemma3");
    const bool is_gemma2 = (arch == "gemma2");
    const bool is_gemma3 = (arch == "gemma3");

    // In llama.cpp GGUF conversion, Gemma's +1 norm offset is already baked into the stored tensor weights!
    plan.norm_kind   = NormKind::RMS_DIRECT;
    plan.embed_scale = is_gemma ? std::sqrt(static_cast<float>(plan.hidden_size)) : 1.0f;
    plan.final_logit_softcap = static_cast<float>(gguf.get_f64(k("final_logit_softcapping"), 0.0));

    // Strict GGUF refusal of unimplemented features (Defect #46):
    // 1. Attention logit softcapping (e.g. Gemma 2 uses 50.0).
    for (const std::string& sc_k : {k("attention.logit_softcapping"), k("attn_logit_softcapping")}) {
        if (gguf.has_kv(sc_k) && gguf.get_f64(sc_k, 0.0) > 0.0) {
            throw std::runtime_error(
                "build_block_plan_from_gguf: unsupported '" + sc_k + "' = " +
                std::to_string(gguf.get_f64(sc_k, 0.0)) + " (attention logit softcapping is not implemented)");
        }
    }
    // 2. RoPE scaling (Llama 3.1/3.2 llama3, Gemma 3 linear factor 8, YaRN, etc.).
    if (gguf.has_kv(k("rope.scaling.type"))) {
        const std::string st = gguf.get_string(k("rope.scaling.type"), "");
        const double sf = gguf.get_f64(k("rope.scaling.factor"), 1.0);
        if (!st.empty() && st != "none" && !(st == "linear" && std::fabs(sf - 1.0) <= 1e-6)) {
            throw std::runtime_error(
                "build_block_plan_from_gguf: unsupported '" + k("rope.scaling.type") + "' = '" + st +
                "' (RoPE scaling is not implemented)");
        }
    }
    if (gguf.has_kv(k("rope.scaling.factor"))) {
        const double sf = gguf.get_f64(k("rope.scaling.factor"), 1.0);
        if (std::fabs(sf - 1.0) > 1e-6) {
            throw std::runtime_error(
                "build_block_plan_from_gguf: unsupported '" + k("rope.scaling.factor") + "' = " +
                std::to_string(sf) + " (RoPE scaling is not implemented)");
        }
    }
    if (gguf.has_kv(k("rope.scaling.attn_factor"))) {
        const double af = gguf.get_f64(k("rope.scaling.attn_factor"), 1.0);
        if (std::fabs(af - 1.0) > 1e-6) {
            throw std::runtime_error(
                "build_block_plan_from_gguf: unsupported '" + k("rope.scaling.attn_factor") + "' = " +
                std::to_string(af));
        }
    }
    if (gguf.has_kv(k("rope.scaling.yarn_log_multiplier")) &&
        std::fabs(gguf.get_f64(k("rope.scaling.yarn_log_multiplier"), 0.0)) > 1e-6) {
        throw std::runtime_error(
            "build_block_plan_from_gguf: unsupported '" + k("rope.scaling.yarn_log_multiplier") + "'");
    }
    if (const GgufValue* ft = gguf.find_kv(k("rope.scaling.finetuned")); ft && ft->as_bool(false)) {
        throw std::runtime_error(
            "build_block_plan_from_gguf: unsupported '" + k("rope.scaling.finetuned") + "' = true");
    }
    // 3. Gemma 2 / Gemma 3 GGUF query pre-attention scalar (Defect #46: omitting gives 6.1% error on Gemma 2 27B).
    if (is_gemma) {
        double q_scalar = 0.0;
        if (gguf.has_kv(k("attention.query_pre_attn_scalar"))) {
            q_scalar = gguf.get_f64(k("attention.query_pre_attn_scalar"), 0.0);
        } else if (gguf.has_kv(k("query_pre_attn_scalar"))) {
            q_scalar = gguf.get_f64(k("query_pre_attn_scalar"), 0.0);
        }
        if (q_scalar > 0.0) {
            plan.attn_scale_override = static_cast<float>(1.0 / std::sqrt(q_scalar));
        } else if (is_gemma2 || (plan.num_heads * plan.head_dim != plan.hidden_size)) {
            throw std::runtime_error(
                "build_block_plan_from_gguf: missing '" + k("attention.query_pre_attn_scalar") +
                "' for " + arch + " GGUF (cannot infer exact attention query scale safely)");
        }
    }

    // Llama / Mistral / Mixtral GGUFs store Q/K in interleaved RoPE order (NORM); Qwen/Gemma/LFM use NeoX split-half!
    const bool is_interleaved = (arch == "llama" || arch == "mistral" || arch == "mixtral");
    const double base_theta = gguf.get_f64(k("rope.freq_base"),
                                           (is_qwen_family || is_gemma3) ? 1000000.0 : 10000.0);
    const double local_theta = gguf.get_f64(k("rope.freq_base_swa"), 10000.0);
    const int rope_dim = static_cast<int>(gguf.get_i64(k("rope.dimension_count"), plan.head_dim));
    const uint32_t rope_angles = (plan.head_dim >= 2)
        ? static_cast<uint32_t>(std::clamp(rope_dim / 2, 1, plan.head_dim / 2))
        : 0u;

    if (is_interleaved) {
        plan.rope_kind = RopeKind::INTERLEAVED_NORM;
    } else if (plan.head_dim >= 2 && rope_angles < static_cast<uint32_t>(plan.head_dim / 2)) {
        plan.rope_kind = RopeKind::NEOX_PARTIAL;
    } else {
        plan.rope_kind = RopeKind::NEOX_FULL;
    }

    const int sliding_win = static_cast<int>(gguf.get_i64(k("attention.sliding_window"), 0));
    const int gemma3_pattern = static_cast<int>(gguf.get_i64(k("attention.sliding_window_pattern"), 6));
    const int gguf_moe_E  = static_cast<int>(gguf.get_i64(k("expert_count"), 0));
    const int gguf_moe_K  = static_cast<int>(gguf.get_i64(k("expert_used_count"), 0));
    const int gguf_moe_I  = static_cast<int>(gguf.get_i64(k("expert_feed_forward_length"), plan.intermediate_size));
    const int gguf_moe_SI = static_cast<int>(gguf.get_i64(k("expert_shared_feed_forward_length"), 0));
    const int gguf_gating_func = static_cast<int>(gguf.get_i64(k("expert_gating_func"), 1)); // 1=softmax, 2=sigmoid
    const GgufValue* ewn_v = gguf.find_kv(k("expert_weights_norm"));
    const bool gguf_moe_norm = (ewn_v != nullptr) ? ewn_v->as_bool(arch == "mixtral") : (arch == "mixtral");
    if (gguf.has_kv(k("expert_weights_scale"))) {
        const double ews = gguf.get_f64(k("expert_weights_scale"), 1.0);
        if (std::fabs(ews - 1.0) > 1e-6) {
            throw std::runtime_error(
                "build_block_plan_from_gguf: unsupported '" + k("expert_weights_scale") + "' = " +
                std::to_string(ews) + " (non-unit expert weight scaling is not implemented)");
        }
    }

    if (plan.num_layers < 0) {
        throw std::runtime_error(
            "build_block_plan_from_gguf: invalid block_count (" + std::to_string(plan.num_layers) + ")");
    }
    plan.layers.resize(static_cast<size_t>(plan.num_layers));
    for (int i = 0; i < plan.num_layers; ++i) {
        LayerPlan& lp = plan.layers[static_cast<size_t>(i)];
        const std::string p = "blk." + std::to_string(i) + ".";

        bool is_sliding = false;
        if (is_gemma3 && sliding_win > 0) {
            is_sliding = (((i + 1) % std::max(1, gemma3_pattern)) != 0);
        } else if (is_gemma2 && sliding_win > 0) {
            is_sliding = ((i % 2) == 0);
        } else if ((arch == "mistral" || arch == "mixtral") && sliding_win > 0) {
            is_sliding = true;
        }

        const bool has_post_attn = gguf.has_tensor(p + "post_attention_norm.weight");
        const bool has_post_ffn  = gguf.has_tensor(p + "post_ffw_norm.weight") || gguf.has_tensor(p + "post_ffn_norm.weight");
        const bool is_sandwich   = has_post_attn && has_post_ffn;

        lp.mixer          = (is_sliding && sliding_win > 0) ? SeqMixerKind::SLIDING_ATTENTION : SeqMixerKind::FULL_ATTENTION;
        lp.sliding_window = (is_sliding && sliding_win > 0) ? sliding_win : 0;
        lp.residual       = is_sandwich ? ResidualStyle::SANDWICH_NORM : ResidualStyle::PRE_NORM;
        lp.rope_theta     = (is_gemma3 && is_sliding) ? local_theta : base_theta;
        lp.rope_angles    = rope_angles;

        lp.weights.pre_mixer_norm = p + "attn_norm.weight";
        lp.weights.pre_mlp_norm   = p + "ffn_norm.weight";
        if (is_sandwich) {
            lp.weights.post_mixer_norm = p + "post_attention_norm.weight";
            lp.weights.post_mlp_norm   = gguf.has_tensor(p + "post_ffw_norm.weight")
                ? (p + "post_ffw_norm.weight")
                : (p + "post_ffn_norm.weight");
        }

        lp.weights.q_proj = p + "attn_q.weight";
        lp.weights.k_proj = p + "attn_k.weight";
        lp.weights.v_proj = p + "attn_v.weight";
        lp.weights.o_proj = p + "attn_output.weight";

        if (gguf.has_tensor(p + "attn_q.bias") && gguf.has_tensor(p + "attn_k.bias") && gguf.has_tensor(p + "attn_v.bias")) {
            lp.has_qkv_bias = true;
            lp.weights.q_bias = p + "attn_q.bias";
            lp.weights.k_bias = p + "attn_k.bias";
            lp.weights.v_bias = p + "attn_v.bias";
        }
        if (gguf.has_tensor(p + "attn_output.bias")) {
            lp.has_o_bias = true;
            lp.weights.o_bias = p + "attn_output.bias";
        }
        if (gguf.has_tensor(p + "attn_q_norm.weight") && gguf.has_tensor(p + "attn_k_norm.weight")) {
            lp.has_qk_norm = true;
            lp.weights.q_norm = p + "attn_q_norm.weight";
            lp.weights.k_norm = p + "attn_k_norm.weight";
        }

        if (gguf_moe_E > 0 && gguf.has_tensor(p + "ffn_gate_exps.weight")) {
            lp.mlp                   = MlpKind::MOE_SWIGLU;
            lp.moe_num_experts       = gguf_moe_E;
            lp.moe_top_k             = (gguf_moe_K > 0) ? gguf_moe_K : 2;
            lp.moe_intermediate_size = gguf_moe_I;
            lp.moe_norm_topk_prob    = gguf_moe_norm;
            lp.moe_router_kind       = (gguf_gating_func == 2) ? 1u : 0u;
            lp.moe_stacked_experts   = true;

            lp.weights.moe_router      = p + "ffn_gate_inp.weight";
            lp.weights.moe_expert_gate = p + "ffn_gate_exps.weight";
            lp.weights.moe_expert_up   = p + "ffn_up_exps.weight";
            lp.weights.moe_expert_down = p + "ffn_down_exps.weight";
            if (gguf.has_tensor(p + "ffn_gate_shexp.weight")) {
                const std::string sh_gate_name = p + "ffn_gate_shexp.weight";
                int eff_sh_i = gguf_moe_SI;
                if (eff_sh_i <= 0) {
                    const uint32_t sh_out = gguf.get_tensor(sh_gate_name).out_dim();
                    eff_sh_i = (sh_out > 0u && sh_out <= static_cast<uint32_t>(std::numeric_limits<int>::max()))
                        ? static_cast<int>(sh_out)
                        : gguf_moe_I;
                }
                lp.moe_has_shared_expert        = true;
                lp.moe_shared_intermediate_size = eff_sh_i;
                lp.moe_has_shared_gate          = gguf.has_tensor(p + "ffn_gate_inp_shexp.weight");
                lp.weights.moe_shared_gate      = sh_gate_name;
                lp.weights.moe_shared_up        = p + "ffn_up_shexp.weight";
                lp.weights.moe_shared_down      = p + "ffn_down_shexp.weight";
                if (lp.moe_has_shared_gate) {
                    lp.weights.moe_shared_router = p + "ffn_gate_inp_shexp.weight";
                }
            }
        } else {
            lp.mlp = is_gemma ? MlpKind::GEGLU : MlpKind::SWIGLU;
            lp.weights.mlp_gate = p + "ffn_gate.weight";
            lp.weights.mlp_up   = p + "ffn_up.weight";
            lp.weights.mlp_down = p + "ffn_down.weight";
        }
    }

    validate_block_plan(plan);
    return plan;
}

} // namespace mi::blocks
