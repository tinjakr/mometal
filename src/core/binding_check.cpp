// Pure-C++20 header-only safetensors binding validator (Gate BIND).

#include "binding_check.hpp"
#include "../blocks/arch_specs.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace fs = std::filesystem;

namespace mi {

namespace {

constexpr uint64_t kMaxBindHeaderBytes = 100ull * 1024ull * 1024ull;

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("binding_check: failed to open '" + path + "'");
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

bool starts_with(const std::string& s, const char* pfx) {
    const size_t n = std::strlen(pfx);
    return s.size() >= n && s.compare(0, n, pfx) == 0;
}

bool is_ignored_subsystem_tensor(const std::string& name) {
    static const char* kIgnored[] = {
        "vision_tower.",
        "model.vision_tower.",
        "visual.",
        "model.visual.",
        "audio_tower.",
        "model.audio_tower.",
        "multi_modal_projector.",
        "mtp.",
        "model.mtp.",
        "language_model.mtp.",
    };
    for (const char* pfx : kIgnored) {
        if (starts_with(name, pfx)) return true;
    }
    return false;
}

bool is_float_scale_dt(const std::string& dt) {
    return dt == "BF16" || dt == "F16" || dt == "F32";
}

bool is_valid_fp8_scale_shape_2d(const std::vector<int64_t>& sh, int64_t N, int64_t K) {
    int64_t numel = 1;
    for (int64_t d : sh) {
        if (d <= 0) return false;
        if (numel > INT64_MAX / d) numel = INT64_MAX;
        else numel *= d;
    }
    if (numel == 1) return true; // scalar (), [1], [1, 1]
    if (sh.size() == 1u) return (N <= 0) || (sh[0] == N);
    if (sh.size() == 2u) {
        if (sh[1] == 1) return (N <= 0) || (sh[0] == N);
        return (N <= 0 || sh[0] <= N) && (K <= 0 || sh[1] <= K);
    }
    return false;
}

bool is_valid_fp8_scale_shape_3d(const std::vector<int64_t>& sh, int64_t E, int64_t N, int64_t K) {
    int64_t numel = 1;
    for (int64_t d : sh) {
        if (d <= 0) return false;
        if (numel > INT64_MAX / d) numel = INT64_MAX;
        else numel *= d;
    }
    if (numel == 1) return true; // scalar (), [1], [1, 1], [1, 1, 1]
    if (sh.size() == 1u) return (E <= 0) || (sh[0] == E);
    if (sh.size() == 2u) {
        if (E > 0 && sh[0] != E) return false;
        return (sh[1] == 1) || (N <= 0) || (sh[1] == N);
    }
    if (sh.size() == 3u) {
        if (E > 0 && sh[0] != E) return false;
        if (sh[1] == 1 && sh[2] == 1) return true;
        if (sh[2] == 1) return (N <= 0) || (sh[1] == N);
        return (N <= 0 || sh[1] <= N) && (K <= 0 || sh[2] <= K);
    }
    return false;
}

void parse_safetensors_header_only(const std::string& path,
                                   std::unordered_map<std::string, BindingTensorMeta>& out) {
    std::error_code fec;
    if (!fs::is_regular_file(path, fec) || fec) {
        throw std::runtime_error("binding_check: not a regular shard file '" + path + "'");
    }
    const uint64_t fsz = fs::file_size(path, fec);
    if (fec || fsz < sizeof(uint64_t)) {
        throw std::runtime_error("binding_check: invalid shard file size in '" + path + "'");
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("binding_check: failed to open shard '" + path + "'");
    uint64_t hlen = 0;
    ifs.read(reinterpret_cast<char*>(&hlen), sizeof(hlen));
    if (!ifs || hlen == 0u || hlen > kMaxBindHeaderBytes || hlen > fsz - sizeof(uint64_t)) {
        throw std::runtime_error("binding_check: invalid safetensors header length in '" + path + "'");
    }
    std::string hdr_str(static_cast<size_t>(hlen), '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(hlen));
    if (!ifs) throw std::runtime_error("binding_check: truncated safetensors header in '" + path + "'");

    const Json hdr = parse_json(hdr_str);
    if (!hdr.is_object()) throw std::runtime_error("binding_check: non-object safetensors header in '" + path + "'");
    for (const auto& [k, v] : hdr.as_object()) {
        if (k == "__metadata__" || !v.is_object()) continue;
        BindingTensorMeta m;
        if (v.contains("dtype") && v["dtype"].is_string()) m.dtype = v["dtype"].as_string();
        if (v.contains("shape") && v["shape"].is_array()) {
            for (const auto& d : v["shape"].as_array()) m.shape.push_back(d.as_int());
        }
        out[k] = std::move(m);
    }
}

int cfg_int(const Json& a, const Json& b, const char* k, int def) {
    if (a.is_object() && a.contains(k) && a[k].is_number()) return static_cast<int>(a[k].as_int(def));
    if (b.is_object() && b.contains(k) && b[k].is_number()) return static_cast<int>(b[k].as_int(def));
    return def;
}

std::string detect_prefix_in_map(const std::unordered_map<std::string, BindingTensorMeta>& tensors,
                                 const std::string& suffix,
                                 const std::vector<std::string>& candidates) {
    for (const auto& pfx : candidates) {
        if (tensors.find(pfx + suffix) != tensors.end()) return pfx;
    }
    return "";
}

struct Binder {
    const std::unordered_map<std::string, BindingTensorMeta>& tensors;
    bool check_shapes = true;
    std::unordered_set<std::string> bound;
    std::vector<std::string> missing;
    std::vector<std::string> mismatches;

    void require_exact(const std::string& name, const std::vector<int64_t>& shape = {},
                       const std::string& expect_dt = "") {
        bound.insert(name);
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            missing.push_back(name);
            return;
        }
        if (!check_shapes) return;
        const auto& m = it->second;
        if (!expect_dt.empty() && !m.dtype.empty() && m.dtype != expect_dt) {
            mismatches.push_back(name + ": dtype " + m.dtype + " != expected " + expect_dt);
        }
        if (!shape.empty() && !m.shape.empty() && m.shape != shape) {
            mismatches.push_back(name + ": shape mismatch");
        }
    }

    // Binds a 2D MLX quantized triplet (.weight/.scales/.biases), FP8 (.weight[+.weight_scale_inv|.weight_scale|.scale]),
    // OR dense 2D (.weight) matrix.
    void require_linear(const std::string& pfx, int64_t N, int64_t K, bool allow_dense = true) {
        const std::string kw = pfx + ".weight";
        const std::string ks = pfx + ".scales";
        const std::string kb = pfx + ".biases";
        const bool has_s = (tensors.find(ks) != tensors.end());
        const bool has_b = (tensors.find(kb) != tensors.end());
        if (has_s || has_b) {
            bound.insert(kw);
            bound.insert(ks);
            bound.insert(kb);
            auto iw = tensors.find(kw);
            auto is = tensors.find(ks);
            auto ib = tensors.find(kb);
            if (iw == tensors.end()) missing.push_back(kw);
            if (is == tensors.end()) missing.push_back(ks);
            if (ib == tensors.end()) missing.push_back(kb);
            if (!check_shapes || iw == tensors.end() || is == tensors.end() || ib == tensors.end()) return;
            if (iw->second.dtype != "U32") {
                mismatches.push_back(kw + ": expected U32 packed MLX quant, got " + iw->second.dtype);
            }
            if (!is_float_scale_dt(is->second.dtype)) {
                mismatches.push_back(ks + ": unsupported scale dtype " + is->second.dtype);
            }
            if (!is_float_scale_dt(ib->second.dtype)) {
                mismatches.push_back(kb + ": unsupported bias dtype " + ib->second.dtype);
            }
            if (N > 0 && K > 0) {
                bool ok_q4 = false, ok_q6 = false, ok_q8 = false;
                if (!iw->second.shape.empty()) {
                    ok_q4 = ((K % 8) == 0) && (iw->second.shape == std::vector<int64_t>{N, K / 8});
                    ok_q6 = (((K * 6) % 32) == 0) && (iw->second.shape == std::vector<int64_t>{N, (K * 6) / 32});
                    ok_q8 = ((K % 4) == 0) && (iw->second.shape == std::vector<int64_t>{N, K / 4});
                    if (!ok_q4 && !ok_q6 && !ok_q8) {
                        mismatches.push_back(kw + ": quantized weight shape mismatch");
                    }
                }
                auto valid_sb_shape = [&](const std::vector<int64_t>& sh) -> bool {
                    if (sh.size() != 2u || sh[0] != N || sh[1] <= 0) return false;
                    if (ok_q4) return ((K % 64) == 0) && (sh[1] == K / 64);
                    if (ok_q6 || ok_q8) {
                        if ((K % sh[1]) != 0) return false;
                        const int64_t gs = K / sh[1];
                        return gs >= 8 && (gs % 8) == 0 && (K % gs) == 0;
                    }
                    return ((K % 64) == 0) && (sh[1] == K / 64);
                };
                if (!is->second.shape.empty() && !valid_sb_shape(is->second.shape)) {
                    mismatches.push_back(ks + ": quantized scales shape mismatch");
                }
                if (!ib->second.shape.empty() &&
                    (!valid_sb_shape(ib->second.shape) || (!is->second.shape.empty() && ib->second.shape != is->second.shape))) {
                    mismatches.push_back(kb + ": quantized biases shape mismatch");
                }
            } else {
                if (!iw->second.shape.empty() && !is->second.shape.empty() &&
                    (iw->second.shape.size() != 2u || is->second.shape.size() != 2u ||
                     iw->second.shape[0] != is->second.shape[0])) {
                    mismatches.push_back(ks + ": quantized scales shape mismatch");
                }
                if (!is->second.shape.empty() && !ib->second.shape.empty() && ib->second.shape != is->second.shape) {
                    mismatches.push_back(kb + ": quantized biases shape mismatch");
                }
            }
            return;
        }
        // FP8 or dense weight fallback
        bound.insert(kw);
        auto iw = tensors.find(kw);
        if (iw == tensors.end()) {
            missing.push_back(kw);
            return;
        }
        std::string scale_key;
        for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale"}) {
            const std::string cand = pfx + suf;
            if (tensors.find(cand) != tensors.end()) {
                scale_key = cand;
                bound.insert(scale_key);
                break;
            }
        }
        const bool is_fp8 = (iw->second.dtype == "F8_E4M3");
        if (!allow_dense && !is_fp8 && !(!check_shapes && !scale_key.empty())) {
            mismatches.push_back(kw + ": missing .scales/.biases for required quantized linear");
            return;
        }
        if (!check_shapes) return;
        if (!is_float_scale_dt(iw->second.dtype) && !is_fp8) {
            mismatches.push_back(kw + ": unsupported dense dtype " + iw->second.dtype);
        }
        if (N > 0 && K > 0 && !iw->second.shape.empty() && iw->second.shape != std::vector<int64_t>{N, K}) {
            mismatches.push_back(kw + ": dense shape mismatch");
        }
        if (!scale_key.empty()) {
            const auto& sc = tensors.at(scale_key);
            if (!is_fp8) {
                mismatches.push_back(scale_key + ": FP8 scale present on non-FP8 weight " + kw);
            } else {
                if (!is_float_scale_dt(sc.dtype)) {
                    mismatches.push_back(scale_key + ": unsupported FP8 scale dtype " + sc.dtype);
                }
                if (!is_valid_fp8_scale_shape_2d(sc.shape, N, K)) {
                    mismatches.push_back(scale_key + ": unsupported FP8 scale shape");
                }
            }
        }
    }

    // Binds a 3D stacked MLX quantized triplet (.weight/.scales/.biases), 3D FP8, or dense 3D [E, N, K] expert tensor.
    void require_stacked_moe(const std::string& pfx, int64_t E, int64_t N, int64_t K) {
        const std::string kw = pfx + ".weight";
        const std::string ks = pfx + ".scales";
        const std::string kb = pfx + ".biases";
        const bool has_s = (tensors.find(ks) != tensors.end());
        const bool has_b = (tensors.find(kb) != tensors.end());
        if (has_s || has_b) {
            bound.insert(kw);
            bound.insert(ks);
            bound.insert(kb);
            auto iw = tensors.find(kw);
            auto is = tensors.find(ks);
            auto ib = tensors.find(kb);
            if (iw == tensors.end()) missing.push_back(kw);
            if (is == tensors.end()) missing.push_back(ks);
            if (ib == tensors.end()) missing.push_back(kb);
            if (!check_shapes || iw == tensors.end() || is == tensors.end() || ib == tensors.end()) return;
            if (iw->second.dtype != "U32") {
                mismatches.push_back(kw + ": expected U32 packed 3D MoE quant, got " + iw->second.dtype);
            }
            if (!is_float_scale_dt(is->second.dtype)) {
                mismatches.push_back(ks + ": unsupported 3D MoE scale dtype " + is->second.dtype);
            }
            if (!is_float_scale_dt(ib->second.dtype)) {
                mismatches.push_back(kb + ": unsupported 3D MoE bias dtype " + ib->second.dtype);
            }
            if (E > 0 && N > 0 && K > 0) {
                bool ok_q4 = false, ok_q6 = false, ok_q8 = false;
                if (!iw->second.shape.empty()) {
                    ok_q4 = ((K % 8) == 0) && (iw->second.shape == std::vector<int64_t>{E, N, K / 8});
                    ok_q6 = (((K * 6) % 32) == 0) && (iw->second.shape == std::vector<int64_t>{E, N, (K * 6) / 32});
                    ok_q8 = ((K % 4) == 0) && (iw->second.shape == std::vector<int64_t>{E, N, K / 4});
                    if (!ok_q4 && !ok_q6 && !ok_q8) {
                        mismatches.push_back(kw + ": 3D MoE weight shape mismatch");
                    }
                }
                auto valid_sb_shape = [&](const std::vector<int64_t>& sh) -> bool {
                    if (sh.size() != 3u || sh[0] != E || sh[1] != N || sh[2] <= 0) return false;
                    if (ok_q4) return ((K % 64) == 0) && (sh[2] == K / 64);
                    if (ok_q6 || ok_q8) {
                        if ((K % sh[2]) != 0) return false;
                        const int64_t gs = K / sh[2];
                        return gs >= 8 && (gs % 8) == 0 && (K % gs) == 0;
                    }
                    return ((K % 64) == 0) && (sh[2] == K / 64);
                };
                if (!is->second.shape.empty() && !valid_sb_shape(is->second.shape)) {
                    mismatches.push_back(ks + ": 3D MoE scales shape mismatch");
                }
                if (!ib->second.shape.empty() &&
                    (!valid_sb_shape(ib->second.shape) || (!is->second.shape.empty() && ib->second.shape != is->second.shape))) {
                    mismatches.push_back(kb + ": 3D MoE biases shape mismatch");
                }
            }
            return;
        }
        bound.insert(kw);
        auto iw = tensors.find(kw);
        if (iw == tensors.end()) {
            missing.push_back(kw);
            return;
        }
        std::string scale_key;
        for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale"}) {
            const std::string cand = pfx + suf;
            if (tensors.find(cand) != tensors.end()) {
                scale_key = cand;
                bound.insert(scale_key);
                break;
            }
        }
        if (!check_shapes) return;
        const bool is_fp8 = (iw->second.dtype == "F8_E4M3");
        if (!is_float_scale_dt(iw->second.dtype) && !is_fp8) {
            mismatches.push_back(kw + ": unsupported 3D MoE weight dtype " + iw->second.dtype);
        }
        if (E > 0 && N > 0 && K > 0 && !iw->second.shape.empty() &&
            iw->second.shape != std::vector<int64_t>{E, N, K}) {
            mismatches.push_back(kw + ": 3D MoE weight shape mismatch");
        }
        if (!scale_key.empty()) {
            const auto& sc = tensors.at(scale_key);
            if (!is_fp8) {
                mismatches.push_back(scale_key + ": FP8 scale present on non-FP8 3D MoE weight " + kw);
            } else {
                if (!is_float_scale_dt(sc.dtype)) {
                    mismatches.push_back(scale_key + ": unsupported 3D MoE FP8 scale dtype " + sc.dtype);
                }
                if (!is_valid_fp8_scale_shape_3d(sc.shape, E, N, K)) {
                    mismatches.push_back(scale_key + ": unsupported 3D MoE FP8 scale shape");
                }
            }
        }
    }

    // Binds a 3D stacked Q4_g64 expert tensor [E, N, K/8] + [E, N, K/64].
    void require_switch_q4(const std::string& pfx, int64_t E, int64_t N, int64_t K) {
        require_exact(pfx + ".weight", {E, N, K / 8}, "U32");
        require_exact(pfx + ".scales", {E, N, K / 64});
        require_exact(pfx + ".biases", {E, N, K / 64});
    }
};

void bind_block_plan(const Json& cfg, Binder& b) {
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;
    const std::string mtype = tc.contains("model_type") ? tc["model_type"].as_string() : cfg["model_type"].as_string();
    const std::string arch = normalize_arch_name(mtype);
    const char* probe_norm = (arch == "lfm3") ? "embedding_norm.weight" : "norm.weight";
    const std::string dp = detect_prefix_in_map(
        b.tensors, probe_norm, {"language_model.model.", "model.language_model.", "model."});
    const std::string mpfx = dp.empty() ? "model." : dp;
    std::string lpfx = detect_prefix_in_map(
        b.tensors, "lm_head.weight", {"language_model.", "model.language_model.", ""});
    const bool has_sep_lm = (b.tensors.find(lpfx + "lm_head.weight") != b.tensors.end());
    if (!has_sep_lm) {
        if (mpfx == "language_model.model.") lpfx = "language_model.";
        else if (mpfx == "model.language_model.") lpfx = "model.language_model.";
        else lpfx = "";
    }

    const blocks::BlockPlan plan = blocks::build_block_plan_from_hf(cfg, "", mpfx, lpfx, /*has_separate_lm_head=*/true);
    const int64_t D = plan.hidden_size;
    const int64_t V = plan.vocab_size;
    const int64_t QN = static_cast<int64_t>(plan.num_heads) * plan.head_dim;
    const int64_t KVN = static_cast<int64_t>(plan.num_kv_heads) * plan.head_dim;

    b.require_linear(plan.embed_tokens, V, D, true);
    b.require_exact(plan.final_norm, {D});
    if (!plan.tie_word_embeddings) {
        const std::string lm_pfx = !plan.lm_head.empty() ? plan.lm_head : (lpfx + "lm_head");
        b.require_linear(lm_pfx, V, D, true);
    } else if (has_sep_lm) {
        b.require_linear(lpfx + "lm_head", V, D, true);
    }

    auto replace_expert_idx = [](const std::string& tmpl, int64_t e) {
        const size_t pos = tmpl.find("{e}");
        if (pos == std::string::npos) return tmpl;
        return tmpl.substr(0u, pos) + std::to_string(e) + tmpl.substr(pos + 3u);
    };

    for (const auto& lp : plan.layers) {
        const int64_t I = (lp.intermediate_size > 0) ? lp.intermediate_size : plan.intermediate_size;
        b.require_exact(lp.weights.pre_mixer_norm, {D});
        if (!lp.weights.post_mixer_norm.empty()) b.require_exact(lp.weights.post_mixer_norm, {D});
        b.require_exact(lp.weights.pre_mlp_norm, {D});
        if (!lp.weights.post_mlp_norm.empty()) b.require_exact(lp.weights.post_mlp_norm, {D});

        if (lp.mixer == blocks::SeqMixerKind::SHORT_CONV) {
            b.require_linear(lp.weights.conv_in_proj, 3 * D, D, true);
            b.require_linear(lp.weights.conv_out_proj, D, D, true);
            b.require_exact(lp.weights.conv_weight);
            if (!lp.weights.conv_bias.empty()) b.require_exact(lp.weights.conv_bias, {D});
        } else if (lp.mixer == blocks::SeqMixerKind::GATED_DELTA_NET) {
            const int64_t Hk = lp.gdn_num_k_heads;
            const int64_t Hv = lp.gdn_num_v_heads;
            const int64_t Dk = lp.gdn_head_k_dim;
            const int64_t Dv = lp.gdn_head_v_dim;
            const int64_t conv_c = 2 * Hk * Dk + Hv * Dv;
            b.require_linear(lp.weights.gdn_in_qkv, conv_c, D, true);
            b.require_linear(lp.weights.gdn_in_z, Hv * Dv, D, true);
            b.require_linear(lp.weights.gdn_in_a, Hv, D, true);
            b.require_linear(lp.weights.gdn_in_b, Hv, D, true);
            b.require_linear(lp.weights.gdn_out_proj, D, Hv * Dv, true);
            b.require_exact(lp.weights.gdn_conv1d_w);
            b.require_exact(lp.weights.gdn_a_log, {Hv});
            b.require_exact(lp.weights.gdn_dt_bias, {Hv});
            b.require_exact(lp.weights.gdn_norm, {Dv});
        } else {
            const int64_t q_out = lp.has_attn_output_gate ? (2 * QN) : QN;
            b.require_linear(lp.weights.q_proj, q_out, D, true);
            b.require_linear(lp.weights.k_proj, KVN, D, true);
            b.require_linear(lp.weights.v_proj, KVN, D, true);
            b.require_linear(lp.weights.o_proj, D, QN, true);
            if (!lp.weights.attn_gate_proj.empty()) b.require_linear(lp.weights.attn_gate_proj, plan.num_heads, D, true);
            if (!lp.weights.q_bias.empty()) b.require_exact(lp.weights.q_bias, {QN});
            if (!lp.weights.k_bias.empty()) b.require_exact(lp.weights.k_bias, {KVN});
            if (!lp.weights.v_bias.empty()) b.require_exact(lp.weights.v_bias, {KVN});
            if (!lp.weights.o_bias.empty()) b.require_exact(lp.weights.o_bias, {D});
            if (!lp.weights.q_norm.empty()) b.require_exact(lp.weights.q_norm, {plan.head_dim});
            if (!lp.weights.k_norm.empty()) b.require_exact(lp.weights.k_norm, {plan.head_dim});
        }

        if (lp.mlp == blocks::MlpKind::MOE_SWIGLU) {
            const int64_t E = lp.moe_num_experts;
            const int64_t I_moe = lp.moe_intermediate_size;
            b.require_linear(lp.weights.moe_router, E, D, true);
            auto replace_sub = [](const std::string& s, const std::string& from, const std::string& to) {
                const size_t pos = s.find(from);
                if (pos == std::string::npos) return s;
                std::string out = s;
                out.replace(pos, from.size(), to);
                return out;
            };
            std::string st3d_gate = lp.weights.moe_expert_gate;
            std::string st3d_up   = lp.weights.moe_expert_up;
            std::string st3d_down = lp.weights.moe_expert_down;
            if (!lp.moe_stacked_experts && st3d_gate.find(".experts.{e}.") != std::string::npos) {
                st3d_gate = replace_sub(st3d_gate, ".experts.{e}.", ".switch_mlp.");
                st3d_up   = replace_sub(st3d_up,   ".experts.{e}.", ".switch_mlp.");
                st3d_down = replace_sub(st3d_down, ".experts.{e}.", ".switch_mlp.");
            }
            const bool has_stacked =
                (st3d_gate.find("{e}") == std::string::npos) &&
                (b.tensors.find(st3d_gate + ".weight") != b.tensors.end());
            if (lp.moe_stacked_experts || has_stacked) {
                b.require_stacked_moe(st3d_gate, E, I_moe, D);
                b.require_stacked_moe(st3d_up, E, I_moe, D);
                b.require_stacked_moe(st3d_down, E, D, I_moe);
            } else {
                for (int64_t e = 0; e < E; ++e) {
                    b.require_linear(replace_expert_idx(lp.weights.moe_expert_gate, e), I_moe, D, true);
                    b.require_linear(replace_expert_idx(lp.weights.moe_expert_up, e), I_moe, D, true);
                    b.require_linear(replace_expert_idx(lp.weights.moe_expert_down, e), D, I_moe, true);
                }
            }
            if (lp.moe_has_shared_expert && !lp.weights.moe_shared_gate.empty()) {
                const int64_t I_sh = lp.moe_shared_intermediate_size;
                b.require_linear(lp.weights.moe_shared_gate, I_sh, D, true);
                b.require_linear(lp.weights.moe_shared_up, I_sh, D, true);
                b.require_linear(lp.weights.moe_shared_down, D, I_sh, true);
                if (lp.moe_has_shared_gate && !lp.weights.moe_shared_router.empty()) {
                    b.require_linear(lp.weights.moe_shared_router, 1, D, true);
                }
            }
        } else {
            b.require_linear(lp.weights.mlp_gate, I, D, true);
            b.require_linear(lp.weights.mlp_up, I, D, true);
            b.require_linear(lp.weights.mlp_down, D, I, true);
        }
    }
}

void bind_qwen4(const Json& cfg, Binder& b) {
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;
    const std::string dp = detect_prefix_in_map(
        b.tensors, "embed_tokens.weight", {"language_model.model.", "model.language_model.", "model."});
    const std::string mpfx = dp.empty() ? "model." : dp;
    const std::string lpfx = detect_prefix_in_map(
        b.tensors, "lm_head.weight", {"language_model.", "model.language_model.", ""});

    const int64_t D = cfg_int(tc, cfg, "hidden_size", 0);
    const int64_t HC = cfg_int(tc, cfg, "hc_count", 4);
    const int64_t R = cfg_int(tc, cfg, "hc_lowrank", 64);
    const int64_t K_HC = HC * D;
    const int64_t E = cfg_int(tc, cfg, "num_experts", 0);
    const int64_t INTER = cfg_int(tc, cfg, "moe_intermediate_size", 0);
    const int64_t SI = cfg_int(tc, cfg, "shared_expert_intermediate_size", 0);
    const int64_t V = cfg_int(tc, cfg, "vocab_size", 0);
    const int64_t NL = cfg_int(tc, cfg, "num_hidden_layers", 0);
    const int64_t Hq = cfg_int(tc, cfg, "num_attention_heads", 0);
    const int64_t Hkv = cfg_int(tc, cfg, "num_key_value_heads", Hq);
    const int64_t Dh = cfg_int(tc, cfg, "head_dim", 128);
    const int64_t fa_int = cfg_int(tc, cfg, "full_attention_interval", 4);
    const int64_t Hk = cfg_int(tc, cfg, "linear_num_key_heads", 0);
    const int64_t Hv = cfg_int(tc, cfg, "linear_num_value_heads", 0);
    const int64_t Dk = cfg_int(tc, cfg, "linear_key_head_dim", 128);
    const int64_t Dv = cfg_int(tc, cfg, "linear_value_head_dim", 128);
    const int64_t conv_c = 2 * Hk * Dk + Hv * Dv;
    const int64_t IH = cfg_int(tc, cfg, "indexer_n_heads", 0);
    const int64_t ID = cfg_int(tc, cfg, "indexer_head_dim", 0);

    const bool tie_emb =
        (tc.contains("tie_word_embeddings") && tc["tie_word_embeddings"].as_bool(false)) ||
        (cfg.contains("tie_word_embeddings") && cfg["tie_word_embeddings"].as_bool(false));
    if (tie_emb) {
        b.mismatches.push_back("qwen4: tie_word_embeddings=true is not supported");
    }

    b.require_linear(mpfx + "embed_tokens", V, D, false);
    b.require_linear(lpfx + "lm_head", V, D, false);
    b.require_exact(mpfx + "hyper_connection_mixer.hc_norm.weight", {K_HC});
    b.require_linear(mpfx + "hyper_connection_mixer.input_mix_weight_down", R, K_HC, false);
    b.require_linear(mpfx + "hyper_connection_mixer.input_mix_weight_up", K_HC, R, false);

    std::vector<bool> is_attn(static_cast<size_t>(std::max<int64_t>(0, NL)), false);
    const Json* lt_ptr = nullptr;
    if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
        lt_ptr = &tc["layer_types"];
    } else if (cfg.contains("layer_types") && cfg["layer_types"].is_array()) {
        lt_ptr = &cfg["layer_types"];
    }
    if (lt_ptr && !lt_ptr->as_array().empty()) {
        const auto& lt = lt_ptr->as_array();
        if (static_cast<int64_t>(lt.size()) != NL) {
            b.mismatches.push_back("qwen4: layer_types length (" + std::to_string(lt.size()) +
                                   ") != num_hidden_layers (" + std::to_string(NL) + ")");
            return;
        }
        for (int i = 0; i < NL; ++i) {
            const std::string t = lt[static_cast<size_t>(i)].as_string();
            if (t == "full_attention" || t == "indexed_attention") {
                is_attn[static_cast<size_t>(i)] = true;
            } else if (t != "linear_attention") {
                b.mismatches.push_back("qwen4: unknown layer_types[" + std::to_string(i) + "] = '" + t + "'");
                return;
            }
        }
    } else {
        for (int i = 0; i < NL; ++i) {
            is_attn[static_cast<size_t>(i)] = (((i + 1) % std::max<int64_t>(1, fa_int)) == 0);
        }
    }

    std::unordered_set<int> ple_layers;
    if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
        for (const auto& lv : tc["ple_layer_ids"].as_array()) {
            const int lid = static_cast<int>(lv.as_int(0));
            if (lid > 0) ple_layers.insert(lid - 1);
        }
    }
    const int ngram_heads = std::max(0, (cfg_int(tc, cfg, "ngram_size", 3) - 1) *
                                         cfg_int(tc, cfg, "heads_per_ngram", 8));

    for (int i = 0; i < NL; ++i) {
        const std::string p = mpfx + "layers." + std::to_string(i) + ".";
        for (const char* sub : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
            b.require_exact(p + sub + "hc_norm.weight", {K_HC});
            const std::string bij = p + sub + "block_inject_weight";
            const bool has_separate_bij =
                (b.tensors.find(bij + ".weight") != b.tensors.end()) ||
                (b.tensors.find(bij + ".scales") != b.tensors.end()) ||
                (b.tensors.find(bij + ".biases") != b.tensors.end());
            if (has_separate_bij) {
                b.require_linear(p + sub + "input_mix_weight_down", R, K_HC, false);
                b.require_linear(bij, HC, K_HC, false);
            } else {
                b.require_linear(p + sub + "input_mix_weight_down", R + HC, K_HC, false);
            }
            b.require_linear(p + sub + "input_mix_weight_up", K_HC, R, false);
        }
        b.require_linear(p + "mlp.gate", E, D, true);
        b.require_switch_q4(p + "mlp.switch_mlp.gate_proj", E, INTER, D);
        b.require_switch_q4(p + "mlp.switch_mlp.up_proj", E, INTER, D);
        b.require_switch_q4(p + "mlp.switch_mlp.down_proj", E, D, INTER);
        b.require_linear(p + "mlp.shared_expert.gate_proj", SI, D, false);
        b.require_linear(p + "mlp.shared_expert.up_proj", SI, D, false);
        b.require_linear(p + "mlp.shared_expert.down_proj", D, SI, false);
        b.require_linear(p + "mlp.shared_expert_gate", 1, D, true);

        const bool is_fa = is_attn[static_cast<size_t>(i)];
        if (is_fa) {
            b.require_linear(p + "self_attn.q_proj", 2 * Hq * Dh, D, false);
            b.require_linear(p + "self_attn.k_proj", Hkv * Dh, D, false);
            b.require_linear(p + "self_attn.v_proj", Hkv * Dh, D, false);
            b.require_linear(p + "self_attn.o_proj", D, Hq * Dh, false);
            b.require_exact(p + "self_attn.q_norm.weight", {Dh});
            b.require_exact(p + "self_attn.k_norm.weight", {Dh});
            if (IH > 0 && ID > 0) {
                b.require_linear(p + "self_attn.indexer.index_qk_proj", (IH + 1) * ID, D, false);
                b.require_exact(p + "self_attn.indexer.q_layernorm.weight", {ID});
                b.require_exact(p + "self_attn.indexer.k_layernorm.weight", {ID});
            }
        } else {
            b.require_linear(p + "linear_attn.in_proj_qkv", conv_c, D, false);
            b.require_linear(p + "linear_attn.in_proj_z", Hv * Dv, D, false);
            b.require_linear(p + "linear_attn.in_proj_a", Hv, D, false);
            b.require_linear(p + "linear_attn.in_proj_b", Hv, D, false);
            b.require_linear(p + "linear_attn.out_proj", D, Hv * Dv, false);
            b.require_exact(p + "linear_attn.conv1d.weight");
            b.require_exact(p + "linear_attn.A_log", {Hv});
            b.require_exact(p + "linear_attn.dt_bias", {Hv});
            b.require_exact(p + "linear_attn.norm.weight", {Dv});
        }
        if (ple_layers.count(i)) {
            const std::string pp = p + "ple.";
            b.require_exact(pp + "conv1d.weight");
            b.require_exact(pp + "norm_conv.weight");
            b.require_exact(pp + "norm_key.weight");
            b.require_exact(pp + "norm_query.weight");
            b.require_linear(pp + "key_proj", 0, 0, false);
            b.require_linear(pp + "value_proj", 0, 0, false);
            const std::string sh_pfx = pp + "ple_embedding.ngram_embedding.shards.";
            const bool has_sharded_ngram =
                (b.tensors.find(sh_pfx + "0.weight") != b.tensors.end()) ||
                (b.tensors.find(sh_pfx + "0.scales") != b.tensors.end()) ||
                (b.tensors.find(sh_pfx + "0.biases") != b.tensors.end());
            if (has_sharded_ngram) {
                for (int s = 0; ; ++s) {
                    const std::string sp = sh_pfx + std::to_string(s);
                    const bool present =
                        (b.tensors.find(sp + ".weight") != b.tensors.end()) ||
                        (b.tensors.find(sp + ".scales") != b.tensors.end()) ||
                        (b.tensors.find(sp + ".biases") != b.tensors.end());
                    if (!present) break;
                    b.require_linear(sp, 0, 0, false);
                }
            } else {
                for (int h = 0; h < ngram_heads; ++h) {
                    b.require_linear(pp + "ple_embedding.ngram_embedding." + std::to_string(h), 0, 0, false);
                }
            }
        }
    }
}

void bind_inkling2(const Json& cfg, Binder& b) {
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;
    const int64_t NL = cfg_int(tc, cfg, "num_hidden_layers", 0);
    std::unordered_set<int> local_ids;
    if (tc.contains("local_layer_ids") && tc["local_layer_ids"].is_array()) {
        for (const auto& lv : tc["local_layer_ids"].as_array()) local_ids.insert(static_cast<int>(lv.as_int(-1)));
    }
    int core_start = -1, core_end = -1;
    if (tc.contains("loop_config") && tc["loop_config"].is_object()) {
        core_start = cfg_int(tc["loop_config"], tc, "core_start", -1);
        core_end = cfg_int(tc["loop_config"], tc, "core_end", -1);
    }

    const std::string mp = "model.llm.";
    b.require_exact(mp + "embed.weight");
    b.require_exact(mp + "embed_norm.weight");
    b.require_exact(mp + "norm.weight");
    b.require_exact(mp + "unembed.weight");
    b.require_exact(mp + "attn_res.output_query");
    for (int i = 0; i < NL - 1; ++i) b.require_exact(mp + "attn_res.attn_queries." + std::to_string(i));
    for (int i = 0; i < NL; ++i) b.require_exact(mp + "attn_res.mlp_queries." + std::to_string(i));
    if (core_start >= 0 && core_end > core_start) {
        b.require_exact(mp + "middle_cycle_cross_pass_queries");
        b.require_exact(mp + "middle_cycle_cross_pass_kv_queries");
    }

    for (int i = 0; i < NL; ++i) {
        const std::string p = mp + "layers." + std::to_string(i) + ".";
        const bool is_local = (local_ids.count(i) > 0);
        if (is_local) {
            b.require_exact(p + "attn_norm.weight");
            b.require_exact(p + "attn.k_sconv.weight");
            b.require_exact(p + "attn.v_sconv.weight");
        } else {
            b.require_exact(p + "q_input_norm.weight");
            b.require_exact(p + "k_input_norm.weight");
            b.require_exact(p + "v_input_norm.weight");
            b.require_exact(p + "attn.k_sconv.static_w");
            b.require_exact(p + "attn.k_sconv.weight_proj");
            b.require_exact(p + "attn.v_sconv.static_w");
            b.require_exact(p + "attn.v_sconv.weight_proj");
        }
        for (const char* k : {"attn.attn_sink_proj.weight", "attn.gate_attn.weight",
                              "attn.q_l2_clip.scale", "attn.rel_l2_clip.scale",
                              "attn.rel_logits_proj.proj", "attn.wk_dv.weight",
                              "attn.wo_ud.weight", "attn.wq_du.weight",
                              "attn.wr_du.weight", "attn.wv_dv.weight",
                              "attn_sconv.weight", "mlp_norm.weight", "mlp_sconv.weight",
                              "mlp.gate.weight", "mlp.gate.bias",
                              "mlp.experts.w13_weight", "mlp.experts.w13_weight_scale",
                              "mlp.experts.w2_weight", "mlp.experts.w2_weight_scale"}) {
            b.require_exact(p + k);
        }
        // NVFP4 expert layers carry paired amax + outer_scale_denominator; FP8 layers carry weight + scale only.
        for (const char* ep : {"mlp.experts.w13_weight", "mlp.experts.w2_weight"}) {
            const std::string amax = p + ep + "_amax";
            const std::string osd  = p + ep + "_outer_scale_denominator";
            if (b.tensors.count(amax) || b.tensors.count(osd)) {
                b.require_exact(amax);
                b.require_exact(osd);
            }
        }
        if (i >= core_start && i < core_end) {
            for (const char* c : {"attn", "k", "mlp", "v"}) {
                b.require_exact(p + "controllers." + c + ".down_weight");
                b.require_exact(p + "controllers." + c + ".forget_weight");
                b.require_exact(p + "controllers." + c + ".gain_weight");
            }
        }
    }
}

} // namespace

BindingReport check_safetensors_binding_from_map(
    const Json& cfg,
    const std::unordered_map<std::string, BindingTensorMeta>& tensors,
    bool check_shapes) {
    blocks::validate_hf_config_strict(cfg);
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;
    std::string raw_mtype;
    if (tc.contains("model_type") && tc["model_type"].is_string()) raw_mtype = tc["model_type"].as_string();
    else if (cfg.contains("model_type") && cfg["model_type"].is_string()) raw_mtype = cfg["model_type"].as_string();
    const std::string arch = normalize_arch_name(raw_mtype);

    Binder b{tensors, check_shapes, {}, {}, {}};
    if (blocks::is_block_plan_arch(arch)) {
        bind_block_plan(cfg, b);
    } else if (arch == "qwen4") {
        bind_qwen4(cfg, b);
    } else if (arch == "inkling2") {
        bind_inkling2(cfg, b);
    } else {
        throw std::runtime_error("binding_check: unsupported architecture '" + raw_mtype + "'");
    }

    BindingReport rep;
    rep.arch = arch;
    rep.expected_count = b.bound.size();
    rep.present_count = tensors.size();
    rep.missing = std::move(b.missing);
    rep.mismatches = std::move(b.mismatches);

    for (const auto& [name, meta] : tensors) {
        (void)meta;
        if (b.bound.count(name)) continue;
        if (is_ignored_subsystem_tensor(name)) {
            ++rep.ignored_count;
            continue;
        }
        rep.unbound.push_back(name);
    }
    std::sort(rep.missing.begin(), rep.missing.end());
    std::sort(rep.unbound.begin(), rep.unbound.end());
    std::sort(rep.mismatches.begin(), rep.mismatches.end());
    rep.ok = rep.missing.empty() && rep.unbound.empty() && rep.mismatches.empty();
    return rep;
}

BindingReport check_safetensors_binding(const std::string& model_dir) {
    const Json cfg = parse_json(read_file_str(model_dir + "/config.json"));
    std::unordered_map<std::string, BindingTensorMeta> tensors;
    bool have_shard_headers = false;

    const std::string idx_path = model_dir + "/model.safetensors.index.json";
    std::error_code ec;
    if (fs::is_regular_file(idx_path, ec) && !ec) {
        const Json idx = parse_json(read_file_str(idx_path));
        if (!idx.is_object() || !idx.contains("weight_map") || !idx["weight_map"].is_object()) {
            throw std::runtime_error("binding_check: invalid weight_map in '" + idx_path + "'");
        }
        fs::path base_canon = fs::weakly_canonical(fs::path(model_dir), ec);
        if (ec) {
            throw std::runtime_error("binding_check: cannot canonicalize model directory '" + model_dir + "'");
        }
        std::set<std::string> shards;
        for (const auto& [k, v] : idx["weight_map"].as_object()) {
            (void)k;
            if (!v.is_string()) continue;
            const std::string rel = v.as_string();
            fs::path rel_p(rel);
            if (rel.empty() || rel_p.is_absolute()) {
                throw std::runtime_error("binding_check: unsafe shard path '" + rel + "'");
            }
            for (const auto& part : rel_p) {
                if (part == "..") {
                    throw std::runtime_error("binding_check: unsafe shard path '" + rel + "'");
                }
            }
            fs::path cand = (base_canon / rel_p).lexically_normal();
            fs::path rel_check = cand.lexically_relative(base_canon);
            if (rel_check.empty() || rel_check == "." || *rel_check.begin() == ".." ||
                cand.filename().empty() || cand.filename() == ".") {
                throw std::runtime_error("binding_check: shard path escapes model directory '" + rel + "'");
            }
            std::error_code pec;
            fs::path parent_canon = fs::weakly_canonical(cand.parent_path(), pec);
            if (pec) {
                throw std::runtime_error("binding_check: cannot canonicalize shard parent directory '" + rel + "'");
            }
            fs::path parent_rel = parent_canon.lexically_relative(base_canon);
            if (parent_rel.empty() || *parent_rel.begin() == "..") {
                throw std::runtime_error("binding_check: shard parent directory escapes model directory '" + rel + "'");
            }
            shards.insert((parent_canon / cand.filename()).string());
        }
        bool all_shards_present = !shards.empty();
        for (const auto& full_p : shards) {
            if (!fs::is_regular_file(full_p, ec) || ec) {
                all_shards_present = false;
                break;
            }
        }
        if (all_shards_present) {
            for (const auto& full_p : shards) parse_safetensors_header_only(full_p, tensors);
            have_shard_headers = true;
        } else {
            // Header-only index.json mode (e.g. hosted CI with index.json fixtures and zero weight files).
            for (const auto& [k, v] : idx["weight_map"].as_object()) {
                (void)v;
                tensors[k] = BindingTensorMeta{};
            }
        }
    } else {
        std::set<std::string> files;
        for (const auto& ent : fs::directory_iterator(model_dir, ec)) {
            if (ec) break;
            std::error_code fec;
            if (ent.is_regular_file(fec) && !fec && ent.path().extension() == ".safetensors") {
                files.insert(ent.path().string());
            }
        }
        if (files.empty()) {
            throw std::runtime_error("binding_check: no safetensors files or index.json in '" + model_dir + "'");
        }
        for (const auto& fp : files) parse_safetensors_header_only(fp, tensors);
        have_shard_headers = true;
    }

    return check_safetensors_binding_from_map(cfg, tensors, /*check_shapes=*/have_shard_headers);
}

} // namespace mi
