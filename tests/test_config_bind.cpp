// Host-only test binary for Gates CONFIG-STRICT and BIND (Defects #34, #35, #36, #46).
// Pure C++20 linking ONLY mometal_host (zero ObjC++ / zero Metal / zero GPU).

#include "arch_specs.hpp"
#include "binding_check.hpp"
#include "exec/ir.hpp"
#include "gguf.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

namespace {

struct ResultLog {
    int passed = 0;
    int failed = 0;
    std::vector<std::string> errors;
    void check(bool cond, const std::string& msg) {
        if (cond) { ++passed; }
        else { ++failed; errors.push_back(msg); }
    }
};

struct TmpDir {
    std::string path;
    TmpDir() {
        std::string t = (fs::temp_directory_path() / "mometal_cfgbind_XXXXXX").string();
        if (char* p = ::mkdtemp(t.data())) path = p;
    }
    ~TmpDir() {
        if (!path.empty()) { std::error_code ec; fs::remove_all(path, ec); }
    }
};

std::string json_esc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else o.push_back(c);
    }
    return o;
}

template <typename T>
void push_le(std::vector<uint8_t>& b, T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

void push_gstr(std::vector<uint8_t>& b, const std::string& s) {
    push_le<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// Writes a minimal valid GGUF v3 file with custom KV pairs and a dummy token_embd.weight.
void write_min_gguf(const std::string& path, const std::string& arch,
                    const std::vector<std::pair<std::string, std::string>>& kvs_str,
                    const std::vector<std::pair<std::string, double>>& kvs_f32,
                    const std::vector<std::pair<std::string, uint32_t>>& kvs_u32,
                    int extra_nested_array_depth = 0) {
    std::vector<uint8_t> b;
    b.insert(b.end(), {'G', 'G', 'U', 'F'});
    push_le<uint32_t>(b, 3u); // version
    const uint64_t n_tensors = (extra_nested_array_depth > 0) ? 0u : 1u;
    const uint64_t n_kv = 1u + kvs_str.size() + kvs_f32.size() + kvs_u32.size() +
                          (extra_nested_array_depth > 0 ? 1u : 0u);
    push_le<uint64_t>(b, n_tensors);
    push_le<uint64_t>(b, n_kv);

    auto add_s = [&](const std::string& k, const std::string& v) {
        push_gstr(b, k);
        push_le<uint32_t>(b, static_cast<uint32_t>(GgufValType::STRING));
        push_gstr(b, v);
    };
    add_s("general.architecture", arch);
    for (const auto& [k, v] : kvs_str) add_s(k, v);
    for (const auto& [k, v] : kvs_f32) {
        push_gstr(b, k);
        push_le<uint32_t>(b, static_cast<uint32_t>(GgufValType::FLOAT32));
        push_le<float>(b, static_cast<float>(v));
    }
    for (const auto& [k, v] : kvs_u32) {
        push_gstr(b, k);
        push_le<uint32_t>(b, static_cast<uint32_t>(GgufValType::UINT32));
        push_le<uint32_t>(b, v);
    }
    if (extra_nested_array_depth > 0) {
        push_gstr(b, "evil.nested");
        push_le<uint32_t>(b, static_cast<uint32_t>(GgufValType::ARRAY));
        for (int d = 0; d < extra_nested_array_depth; ++d) {
            push_le<uint32_t>(b, static_cast<uint32_t>(GgufValType::ARRAY));
            push_le<uint64_t>(b, 1u);
        }
        push_le<uint32_t>(b, static_cast<uint32_t>(GgufValType::UINT32));
        push_le<uint64_t>(b, 1u);
        push_le<uint32_t>(b, 7u);
    }
    if (n_tensors == 1u) {
        push_gstr(b, "token_embd.weight");
        push_le<uint32_t>(b, 2u);
        push_le<uint64_t>(b, 256u); // in_dim (ne[0])
        push_le<uint64_t>(b, 128u); // out_dim (ne[1])
        push_le<uint32_t>(b, static_cast<uint32_t>(GgmlType::F32));
        push_le<uint64_t>(b, 0u);
        while ((b.size() & 31u) != 0u) b.push_back(0u);
        b.resize(b.size() + 256u * 128u * 4u, 0u);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

void run_config_strict(ResultLog& R, const std::string& models_dir) {
    auto expect_pass = [&](const std::string& label, const std::string& js) {
        try {
            blocks::validate_hf_config_strict(parse_json(js));
            R.check(true, label);
        } catch (const std::exception& ex) {
            R.check(false, label + ": unexpected throw: " + ex.what());
        }
    };
    auto expect_refuse = [&](const std::string& label, const std::string& js, const std::string& expect_key) {
        bool threw = false;
        std::string msg;
        try {
            blocks::validate_hf_config_strict(parse_json(js));
        } catch (const std::exception& ex) {
            threw = true;
            msg = ex.what();
        }
        R.check(threw && msg.find(expect_key) != std::string::npos,
                label + ": expected refusal naming '" + expect_key + "', got threw=" +
                (threw ? "1" : "0") + " msg='" + msg + "'");
    };

    // 1. Valid configs across supported families.
    expect_pass("valid_llama", R"({"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"hidden_act":"silu","rope_scaling":null})");
    expect_pass("valid_qwen3", R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"quantization":{"bits":4,"group_size":64,"mode":"affine"}})");
    expect_pass("valid_gemma3_no_scaling", R"({"model_type":"gemma3_text","hidden_size":256,"intermediate_size":512,"num_hidden_layers":6,"vocab_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"hidden_activation":"gelu_pytorch_tanh","sliding_window":512,"sliding_window_pattern":6})");
    expect_pass("valid_lfm3", R"({"model_type":"lfm3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"layer_types":["conv","full_attention"],"rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}})");

    // 2. Defect #46 & CONFIG-STRICT refusal fixtures (each must name the offending key).
    expect_refuse("refuse_llama31_rope_scaling",
                  R"({"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0}})",
                  "rope_scaling");
    expect_refuse("refuse_gemma3_linear_rope_scaling",
                  R"({"model_type":"gemma3_text","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"rope_scaling":{"rope_type":"linear","factor":8.0}})",
                  "rope_scaling");
    expect_refuse("refuse_yarn_rope_scaling",
                  R"({"model_type":"qwen2","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"rope_scaling":{"type":"yarn","factor":4.0}})",
                  "rope_scaling");
    expect_refuse("refuse_gemma2_attn_softcap",
                  R"({"model_type":"gemma2","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"attn_logit_softcapping":50.0})",
                  "attn_logit_softcapping");
    expect_refuse("refuse_unknown_key",
                  R"({"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"unimplemented_feature_x":true})",
                  "unimplemented_feature_x");
    expect_refuse("refuse_mlp_bias",
                  R"({"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"mlp_bias":true})",
                  "mlp_bias");
    expect_refuse("refuse_bad_hidden_act",
                  R"({"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"hidden_act":"relu"})",
                  "hidden_act");
    // Supported universal quantization configs (MLX Q4/Q6/Q8 with g32/g64/g128, FP8, MXFP4).
    expect_pass("valid_quant_q8_g64",
                R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization":{"bits":8,"group_size":64,"mode":"affine"}})");
    expect_pass("valid_quant_q6_g32",
                R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization":{"bits":6,"group_size":32,"mode":"affine"}})");
    expect_pass("valid_quant_q8_g128",
                R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization":{"bits":8,"group_size":128,"mode":"affine"}})");
    expect_pass("valid_quant_fp8",
                R"({"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization_config":{"quant_method":"fp8"}})");
    expect_pass("valid_quant_mxfp4",
                R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization":{"bits":4,"group_size":32,"mode":"mxfp4"}})");
    // Truly unsupported quantization configs must still refuse loudly.
    expect_refuse("refuse_quant_bits3",
                  R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization":{"bits":3,"group_size":64,"mode":"affine"}})",
                  "quantization.bits");
    expect_refuse("refuse_quant_gs256",
                  R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization":{"bits":4,"group_size":256,"mode":"affine"}})",
                  "quantization.group_size");
    expect_refuse("refuse_quant_method_awq",
                  R"({"model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"vocab_size":1024,"num_attention_heads":4,"quantization_config":{"quant_method":"awq"}})",
                  "quantization_config.quant_method");

    // 3. Defect #36 & #46 GGUF checks on synthetic GGUF headers in tmpdir.
    TmpDir tmp;
    {
        // Deeply nested GGUF array (depth 20 > 16) must refuse cleanly without stack overflow.
        const std::string p = tmp.path + "/deep_nested.gguf";
        write_min_gguf(p, "llama", {}, {}, {}, /*extra_nested_array_depth=*/20);
        bool refused = false;
        try { GgufFile g; g.open(p); }
        catch (const std::exception& ex) { refused = (std::string(ex.what()).find("depth") != std::string::npos); }
        R.check(refused, "gguf_nested_array_depth_limit");
    }
    {
        // Multi-GGUF directory with two unrelated GGUF files must refuse!
        const std::string md = tmp.path + "/multi_gguf";
        fs::create_directories(md);
        write_min_gguf(md + "/model_a.gguf", "llama", {}, {}, {});
        write_min_gguf(md + "/model_b.gguf", "llama", {}, {}, {});
        bool refused = false;
        try { (void)discover_gguf_shards(md); }
        catch (const std::exception& ex) { refused = (std::string(ex.what()).find("multiple") != std::string::npos); }
        R.check(refused, "gguf_multi_unrelated_dir_refused");
    }
    {
        // Incomplete split shard in directory must refuse!
        const std::string md = tmp.path + "/incomplete_split";
        fs::create_directories(md);
        write_min_gguf(md + "/m-00001-of-00002.gguf", "llama", {}, {}, {});
        bool refused = false;
        try { (void)discover_gguf_shards(md); }
        catch (const std::exception& ex) { refused = (std::string(ex.what()).find("incomplete") != std::string::npos); }
        R.check(refused, "gguf_incomplete_split_dir_refused");
    }
    auto check_gguf_plan_refuse = [&](const std::string& label, const std::string& arch,
                                      const std::vector<std::pair<std::string, std::string>>& ks,
                                      const std::vector<std::pair<std::string, double>>& kf,
                                      const std::vector<std::pair<std::string, uint32_t>>& ku,
                                      const std::string& expect_key) {
        const std::string p = tmp.path + "/" + label + ".gguf";
        std::vector<std::pair<std::string, uint32_t>> u = {
            {arch + ".block_count", 2u}, {arch + ".embedding_length", 256u},
            {arch + ".feed_forward_length", 512u}, {arch + ".attention.head_count", 4u},
            {arch + ".attention.head_count_kv", 2u}
        };
        u.insert(u.end(), ku.begin(), ku.end());
        write_min_gguf(p, arch, ks, kf, u);
        GgufFile g;
        g.open(p);
        bool refused = false;
        std::string msg;
        try { (void)blocks::build_block_plan_from_gguf(g); }
        catch (const std::exception& ex) { refused = true; msg = ex.what(); }
        R.check(refused && msg.find(expect_key) != std::string::npos,
                label + ": expected GGUF refusal naming '" + expect_key + "', got '" + msg + "'");
    };
    check_gguf_plan_refuse("gguf_refuse_rope_scaling", "llama",
                           {{"llama.rope.scaling.type", "yarn"}}, {{"llama.rope.scaling.factor", 8.0}}, {},
                           "rope.scaling");
    check_gguf_plan_refuse("gguf_refuse_gemma2_softcap", "gemma2",
                           {}, {{"gemma2.attention.logit_softcapping", 50.0}}, {},
                           "attention.logit_softcapping");
    check_gguf_plan_refuse("gguf_refuse_gemma2_missing_qscale", "gemma2",
                           {}, {}, {{"gemma2.attention.key_length", 128u}},
                           "attention.query_pre_attn_scalar");
    {
        // Gemma 3 GGUF WITH explicit query_pre_attn_scalar must succeed and set attn_scale_override!
        const std::string p = tmp.path + "/gguf_gemma3_ok.gguf";
        write_min_gguf(p, "gemma3", {}, {{"gemma3.attention.query_pre_attn_scalar", 168.0}}, {
            {"gemma3.block_count", 2u}, {"gemma3.embedding_length", 256u},
            {"gemma3.feed_forward_length", 512u}, {"gemma3.attention.head_count", 4u},
            {"gemma3.attention.head_count_kv", 2u}, {"gemma3.attention.key_length", 128u}
        });
        GgufFile g;
        g.open(p);
        const auto plan = blocks::build_block_plan_from_gguf(g);
        const float exp_scale = static_cast<float>(1.0 / std::sqrt(168.0));
        R.check(std::fabs(plan.attn_scale_override - exp_scale) < 1e-6f, "gguf_gemma3_explicit_qscale");
    }

    // 4. Real local model configs if available.
    if (!models_dir.empty()) {
        for (const char* m : {"lfm3-1.7b-mlx4", "Qwen4-35B-A3B-4bit", "Qwen3.8-27B-4bit", "inkling-2-mini"}) {
            const std::string cp = models_dir + "/" + m + "/config.json";
            std::error_code ec;
            if (!fs::is_regular_file(cp, ec) || ec) continue;
            std::ifstream ifs(cp);
            std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            expect_pass(std::string("real_config_") + m, txt);
        }
    }
}

void run_bind(ResultLog& R, const std::string& models_dir) {
    // 1. Synthetic Qwen3 with F16 scales/biases (header-only map) -> must bind cleanly with 0 missing / 0 unbound.
    const Json q3_cfg = parse_json(R"({
        "model_type":"qwen3","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,
        "vocab_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,
        "tie_word_embeddings":false,"quantization":{"bits":4,"group_size":64,"mode":"affine"}
    })");
    auto make_q3_tensors = [](const std::string& scale_dt) {
        std::unordered_map<std::string, BindingTensorMeta> t;
        auto add_q4 = [&](const std::string& p, int64_t N, int64_t K) {
            t[p + ".weight"] = {"U32", {N, K / 8}};
            t[p + ".scales"] = {scale_dt, {N, K / 64}};
            t[p + ".biases"] = {scale_dt, {N, K / 64}};
        };
        add_q4("model.embed_tokens", 512, 256);
        add_q4("lm_head", 512, 256);
        t["model.norm.weight"] = {"BF16", {256}};
        for (int i = 0; i < 2; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            t[p + "input_layernorm.weight"] = {"BF16", {256}};
            t[p + "post_attention_layernorm.weight"] = {"BF16", {256}};
            add_q4(p + "self_attn.q_proj", 256, 256);
            add_q4(p + "self_attn.k_proj", 128, 256);
            add_q4(p + "self_attn.v_proj", 128, 256);
            add_q4(p + "self_attn.o_proj", 256, 256);
            t[p + "self_attn.q_norm.weight"] = {"BF16", {64}};
            t[p + "self_attn.k_norm.weight"] = {"BF16", {64}};
            add_q4(p + "mlp.gate_proj", 512, 256);
            add_q4(p + "mlp.up_proj", 512, 256);
            add_q4(p + "mlp.down_proj", 256, 512);
        }
        return t;
    };
    {
        auto rep = check_safetensors_binding_from_map(q3_cfg, make_q3_tensors("F16"), true);
        R.check(rep.ok && rep.missing.empty() && rep.unbound.empty() && rep.mismatches.empty(),
                "bind_synth_qwen3_f16_scales");
    }
    // 2. Negative BIND fixtures: missing tensor, unbound extra tensor, shape mismatch, bad scale dtype.
    {
        auto t = make_q3_tensors("BF16");
        t.erase("model.layers.0.self_attn.q_proj.weight");
        auto rep = check_safetensors_binding_from_map(q3_cfg, t, true);
        R.check(!rep.ok && rep.missing.size() == 1u &&
                rep.missing[0] == "model.layers.0.self_attn.q_proj.weight",
                "bind_detect_missing_tensor");
    }
    {
        auto t = make_q3_tensors("BF16");
        t["model.layers.0.secret_adapter.weight"] = {"BF16", {256, 256}};
        auto rep = check_safetensors_binding_from_map(q3_cfg, t, true);
        R.check(!rep.ok && rep.unbound.size() == 1u &&
                rep.unbound[0] == "model.layers.0.secret_adapter.weight",
                "bind_detect_unbound_tensor");
    }
    {
        auto t = make_q3_tensors("BF16");
        t["model.layers.0.self_attn.q_proj.weight"].shape = {128, 32};
        auto rep = check_safetensors_binding_from_map(q3_cfg, t, true);
        R.check(!rep.ok && !rep.mismatches.empty(), "bind_detect_shape_mismatch");
    }
    {
        auto t = make_q3_tensors("I32");
        auto rep = check_safetensors_binding_from_map(q3_cfg, t, true);
        R.check(!rep.ok && !rep.mismatches.empty(), "bind_detect_bad_scale_dtype");
    }
    // 2b. Missing lm_head when tie_word_embeddings=false must be flagged as missing!
    {
        auto t = make_q3_tensors("BF16");
        t.erase("lm_head.weight");
        t.erase("lm_head.scales");
        t.erase("lm_head.biases");
        auto rep = check_safetensors_binding_from_map(q3_cfg, t, true);
        R.check(!rep.ok && std::find(rep.missing.begin(), rep.missing.end(), "lm_head.weight") != rep.missing.end(),
                "bind_detect_missing_untied_lm_head");
    }
    // 2c. Synthetic MoE (3D stacked switch_mlp AND 2D per-expert) binding checks.
    {
        const Json moe_cfg = parse_json(R"({
            "model_type":"qwen3_moe","hidden_size":256,"intermediate_size":512,"moe_intermediate_size":128,
            "num_experts":4,"num_experts_per_tok":2,"num_hidden_layers":1,"vocab_size":512,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,
            "tie_word_embeddings":false,"quantization":{"bits":4,"group_size":64,"mode":"affine"}
        })");
        auto make_moe_base = []() {
            std::unordered_map<std::string, BindingTensorMeta> t;
            auto add_q4 = [&](const std::string& p, int64_t N, int64_t K) {
                t[p + ".weight"] = {"U32", {N, K / 8}};
                t[p + ".scales"] = {"F16", {N, K / 64}};
                t[p + ".biases"] = {"F16", {N, K / 64}};
            };
            add_q4("model.embed_tokens", 512, 256);
            add_q4("lm_head", 512, 256);
            t["model.norm.weight"] = {"BF16", {256}};
            const std::string p = "model.layers.0.";
            t[p + "input_layernorm.weight"] = {"BF16", {256}};
            t[p + "post_attention_layernorm.weight"] = {"BF16", {256}};
            add_q4(p + "self_attn.q_proj", 256, 256);
            add_q4(p + "self_attn.k_proj", 128, 256);
            add_q4(p + "self_attn.v_proj", 128, 256);
            add_q4(p + "self_attn.o_proj", 256, 256);
            t[p + "self_attn.q_norm.weight"] = {"BF16", {64}};
            t[p + "self_attn.k_norm.weight"] = {"BF16", {64}};
            t[p + "mlp.gate.weight"] = {"BF16", {4, 256}};
            return t;
        };
        // 3D stacked switch_mlp layout
        {
            auto t = make_moe_base();
            auto add_sw = [&](const std::string& p, int64_t E, int64_t N, int64_t K) {
                t[p + ".weight"] = {"U32", {E, N, K / 8}};
                t[p + ".scales"] = {"F16", {E, N, K / 64}};
                t[p + ".biases"] = {"F16", {E, N, K / 64}};
            };
            add_sw("model.layers.0.mlp.switch_mlp.gate_proj", 4, 128, 256);
            add_sw("model.layers.0.mlp.switch_mlp.up_proj",   4, 128, 256);
            add_sw("model.layers.0.mlp.switch_mlp.down_proj", 4, 256, 128);
            auto rep = check_safetensors_binding_from_map(moe_cfg, t, true);
            R.check(rep.ok && rep.missing.empty() && rep.unbound.empty() && rep.mismatches.empty(),
                    "bind_synth_qwen3_moe_stacked_3d");
        }
        // 2D per-expert layout
        {
            auto t = make_moe_base();
            auto add_q4 = [&](const std::string& p, int64_t N, int64_t K) {
                t[p + ".weight"] = {"U32", {N, K / 8}};
                t[p + ".scales"] = {"F16", {N, K / 64}};
                t[p + ".biases"] = {"F16", {N, K / 64}};
            };
            for (int e = 0; e < 4; ++e) {
                const std::string ep = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
                add_q4(ep + "gate_proj", 128, 256);
                add_q4(ep + "up_proj",   128, 256);
                add_q4(ep + "down_proj", 256, 128);
            }
            auto rep = check_safetensors_binding_from_map(moe_cfg, t, true);
            R.check(rep.ok && rep.missing.empty() && rep.unbound.empty() && rep.mismatches.empty(),
                    "bind_synth_qwen3_moe_per_expert_2d");
        }
    }
    // 2d. Synthetic GDN (qwen38) + FP8 (.weight_scale / .scale) binding check.
    {
        const Json gdn_cfg = parse_json(R"({
            "model_type":"qwen3_5_text","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,
            "vocab_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,
            "full_attention_interval":2,"linear_num_key_heads":2,"linear_num_value_heads":4,
            "linear_key_head_dim":128,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,
            "tie_word_embeddings":false,"quantization_config":{"quant_method":"fp8"}
        })");
        std::unordered_map<std::string, BindingTensorMeta> t;
        auto add_fp8 = [&](const std::string& p, int64_t N, int64_t K, const char* sc_suf) {
            t[p + ".weight"] = {"F8_E4M3", {N, K}};
            t[p + sc_suf]    = {"F32", {(N + 127) / 128, (K + 127) / 128}};
        };
        t["model.embed_tokens.weight"] = {"BF16", {512, 256}};
        t["lm_head.weight"]            = {"BF16", {512, 256}};
        t["model.norm.weight"]         = {"BF16", {256}};
        // Layer 0: GDN
        t["model.layers.0.input_layernorm.weight"] = {"BF16", {256}};
        t["model.layers.0.post_attention_layernorm.weight"] = {"BF16", {256}};
        add_fp8("model.layers.0.linear_attn.in_proj_qkv", 2 * 2 * 128 + 4 * 64, 256, ".weight_scale");
        add_fp8("model.layers.0.linear_attn.in_proj_z",   4 * 64, 256, ".scale");
        t["model.layers.0.linear_attn.in_proj_a.weight"] = {"BF16", {4, 256}};
        t["model.layers.0.linear_attn.in_proj_b.weight"] = {"BF16", {4, 256}};
        add_fp8("model.layers.0.linear_attn.out_proj",    256, 4 * 64, ".weight_scale_inv");
        t["model.layers.0.linear_attn.conv1d.weight"] = {"BF16", {768, 1, 4}};
        t["model.layers.0.linear_attn.A_log"]         = {"F32", {4}};
        t["model.layers.0.linear_attn.dt_bias"]       = {"BF16", {4}};
        t["model.layers.0.linear_attn.norm.weight"]   = {"BF16", {64}};
        add_fp8("model.layers.0.mlp.gate_proj", 512, 256, ".weight_scale");
        add_fp8("model.layers.0.mlp.up_proj",   512, 256, ".scale");
        add_fp8("model.layers.0.mlp.down_proj", 256, 512, ".weight_scale_inv");
        // Layer 1: Full attention with attn_output_gate (2 * QN = 512)
        t["model.layers.1.input_layernorm.weight"] = {"BF16", {256}};
        t["model.layers.1.post_attention_layernorm.weight"] = {"BF16", {256}};
        add_fp8("model.layers.1.self_attn.q_proj", 512, 256, ".weight_scale");
        add_fp8("model.layers.1.self_attn.k_proj", 128, 256, ".weight_scale");
        add_fp8("model.layers.1.self_attn.v_proj", 128, 256, ".scale");
        add_fp8("model.layers.1.self_attn.o_proj", 256, 256, ".weight_scale_inv");
        t["model.layers.1.self_attn.q_norm.weight"] = {"BF16", {64}};
        t["model.layers.1.self_attn.k_norm.weight"] = {"BF16", {64}};
        add_fp8("model.layers.1.mlp.gate_proj", 512, 256, ".weight_scale");
        add_fp8("model.layers.1.mlp.up_proj",   512, 256, ".weight_scale");
        add_fp8("model.layers.1.mlp.down_proj", 256, 512, ".weight_scale");
        auto rep = check_safetensors_binding_from_map(gdn_cfg, t, true);
        R.check(rep.ok && rep.missing.empty() && rep.unbound.empty() && rep.mismatches.empty(),
                "bind_synth_qwen38_gdn_and_fp8_scales");
    }
    // 2e. ShapeOnlyCheckpoint::from_dir index-only fallback (no .safetensors shards on disk).
    {
        TmpDir idx_tmp;
        {
            std::ofstream cf(idx_tmp.path + "/config.json");
            cf << R"({"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"vocab_size":512,"num_attention_heads":4})";
        }
        {
            std::ofstream idx(idx_tmp.path + "/model.safetensors.index.json");
            idx << R"({"weight_map":{"model.embed_tokens.weight":"model-00001.safetensors","model.norm.weight":"model-00001.safetensors"}})";
        }
        const auto ckpt = mi::exec::ShapeOnlyCheckpoint::from_dir(idx_tmp.path);
        R.check(ckpt.model_type == "llama" &&
                ckpt.tensors.count("model.embed_tokens.weight") == 1u &&
                ckpt.tensors.count("model.norm.weight") == 1u,
                "shape_only_ckpt_index_fallback");
    }

    // 3. Real local checkpoints (header-only: reads ONLY config.json + shard JSON headers, zero weight payload).
    if (!models_dir.empty()) {
        for (const char* m : {"lfm3-1.7b-mlx4", "Qwen4-35B-A3B-4bit", "Qwen3.8-27B-4bit", "inkling-2-mini"}) {
            const std::string mp = models_dir + "/" + m;
            std::error_code ec;
            if (!fs::is_regular_file(mp + "/config.json", ec) || ec) continue;
            try {
                const auto rep = check_safetensors_binding(mp);
                std::string detail;
                if (!rep.missing.empty()) detail += " missing=" + std::to_string(rep.missing.size()) + "(" + rep.missing[0] + ")";
                if (!rep.unbound.empty()) detail += " unbound=" + std::to_string(rep.unbound.size()) + "(" + rep.unbound[0] + ")";
                if (!rep.mismatches.empty()) detail += " mismatches=" + std::to_string(rep.mismatches.size()) + "(" + rep.mismatches[0] + ")";
                R.check(rep.ok, std::string("bind_real_") + m + detail);
            } catch (const std::exception& ex) {
                R.check(false, std::string("bind_real_") + m + ": exception: " + ex.what());
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string suite = "all";
    std::string models_dir;
    bool json_out = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--suite" && i + 1 < argc) suite = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if (a == "--json") json_out = true;
    }

    ResultLog R;
    if (suite == "config-strict" || suite == "all") run_config_strict(R, models_dir);
    if (suite == "bind" || suite == "all") run_bind(R, models_dir);

    if (json_out) {
        std::printf("{\"suite\":\"%s\",\"ok\":%s,\"violations\":%d,\"checks_passed\":%d,\"checks_failed\":%d,\"errors\":[",
                    json_esc(suite).c_str(), R.failed == 0 ? "true" : "false", R.failed, R.passed, R.failed);
        for (size_t i = 0; i < R.errors.size(); ++i) {
            if (i) std::printf(",");
            std::printf("\"%s\"", json_esc(R.errors[i]).c_str());
        }
        std::printf("]}\n");
    } else {
        std::printf("[test_config_bind] suite=%s passed=%d failed=%d\n", suite.c_str(), R.passed, R.failed);
        for (const auto& e : R.errors) std::fprintf(stderr, "  [FAIL] %s\n", e.c_str());
    }
    return (R.failed == 0) ? 0 : 1;
}
