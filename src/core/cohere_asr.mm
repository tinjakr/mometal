// ============================================================================
// cohere_asr.mm — Native Metal + Accelerate CohereAsrV2 STT Engine
//   Supports CohereLabs/cohere-transcribe-2.0-nano (450M) and
//   CohereLabs/cohere-transcribe-2.0 (2.0B) in MLX Q8/Q4 and HF BF16/F16/F32.
// ============================================================================
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cohere_asr.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mi {

namespace {

// Must match shaders/cohere_asr.metal constant structs byte-for-byte.
struct CohereConv2dS2Params {
    uint32_t T_in;
    uint32_t F_in;
    uint32_t C_in;
    uint32_t T_out;
    uint32_t F_out;
    uint32_t C_out;
    uint32_t valid_out;
    uint32_t is_depthwise;
    uint32_t apply_silu;
    uint32_t w_dtype;
};

struct CohereConv2dPwParams {
    uint32_t T;
    uint32_t F;
    uint32_t C_in;
    uint32_t C_out;
    uint32_t valid_len;
    uint32_t apply_silu;
    uint32_t w_dtype;
};

struct CohereFlattenParams {
    uint32_t T;
    uint32_t F;
    uint32_t C;
};

struct CohereLinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t quant_kind;
    uint32_t group_size;
    uint32_t scale_dtype;
    uint32_t has_bias;
    uint32_t bias_dtype;
    float    res_scale;
};

struct CohereRmsNormParams {
    uint32_t T;
    uint32_t D;
    uint32_t w_dtype;
    float    eps;
};

struct CohereQkRopeParams {
    uint32_t T;
    uint32_t H;
    uint32_t D;
    uint32_t w_dtype;
    uint32_t apply_rope;
    uint32_t pos_offset;
    uint32_t dst_row_offset;
    float    eps;
    float    rope_theta;
};

struct CohereSdpaParams {
    uint32_t T_q;
    uint32_t valid_q;
    uint32_t valid_k;
    uint32_t H_q;
    uint32_t H_kv;
    uint32_t D;
    uint32_t is_causal;
    uint32_t pos_offset;
    float    scale;
};

struct CohereConvGluParams {
    uint32_t T;
    uint32_t H;
    uint32_t valid_len;
};

struct CohereDwConv1dParams {
    uint32_t T;
    uint32_t H;
    uint32_t K;
    uint32_t w_dtype;
};

struct CohereEmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t quant_kind;
    uint32_t group_size;
    uint32_t scale_dtype;
};

inline uint32_t scalar_dtype_code(DType d) {
    if (d == DType::BF16) return 0u;
    if (d == DType::F16)  return 1u;
    if (d == DType::F32)  return 2u;
    throw std::runtime_error("CohereAsrV2: unsupported scalar tensor dtype");
}

inline float host_read_scalar(const TensorView& tv, size_t idx) {
    if (!tv.host_ptr) {
        throw std::runtime_error("CohereAsrV2: tensor missing host pointer");
    }
    if (tv.dtype == DType::F32) {
        float v = 0.0f;
        std::memcpy(&v, tv.host_ptr + idx * 4u, 4u);
        return v;
    }
    if (tv.dtype == DType::BF16) {
        uint16_t u16 = 0;
        std::memcpy(&u16, tv.host_ptr + idx * 2u, 2u);
        uint32_t u32 = static_cast<uint32_t>(u16) << 16u;
        float v = 0.0f;
        std::memcpy(&v, &u32, 4u);
        return v;
    }
    if (tv.dtype == DType::F16) {
        uint16_t h = 0;
        std::memcpy(&h, tv.host_ptr + idx * 2u, 2u);
        const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
        uint32_t exp = (h >> 10u) & 0x1Fu;
        uint32_t frac = h & 0x03FFu;
        uint32_t u32 = 0;
        if (exp == 0u) {
            if (frac == 0u) {
                u32 = sign;
            } else {
                exp = 127u - 14u;
                while ((frac & 0x0400u) == 0u) {
                    frac <<= 1u;
                    --exp;
                }
                frac &= 0x03FFu;
                u32 = sign | (exp << 23u) | (frac << 13u);
            }
        } else if (exp == 31u) {
            u32 = sign | 0x7F800000u | (frac << 13u);
        } else {
            u32 = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
        }
        float v = 0.0f;
        std::memcpy(&v, &u32, 4u);
        return v;
    }
    throw std::runtime_error("CohereAsrV2: unsupported host_read_scalar dtype");
}

inline std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

// Converts canonical MLX key ("model.encoder.*" / "model.decoder.*") to its official HF alias.
std::string to_hf_key_alias(const std::string& mlx_key) {
    if (mlx_key.rfind("model.encoder.", 0) == 0) {
        std::string k = mlx_key.substr(6); // strip "model."
        k = replace_all(k, "encoder.subsampler.layers.", "encoder.pre_encode.conv.");
        k = replace_all(k, "encoder.subsampler.linear.", "encoder.pre_encode.out.");
        k = replace_all(k, "encoder.out_norm.", "encoder.final_norm.");
        k = replace_all(k, ".self_attn.q_proj.", ".self_attn.linear_q.");
        k = replace_all(k, ".self_attn.k_proj.", ".self_attn.linear_k.");
        k = replace_all(k, ".self_attn.v_proj.", ".self_attn.linear_v.");
        k = replace_all(k, ".self_attn.o_proj.", ".self_attn.linear_out.");
        k = replace_all(k, ".conv.norm.", ".conv.batch_norm.");
        return k;
    }
    if (mlx_key.rfind("model.decoder.", 0) == 0) {
        std::string k = "transf_decoder._decoder." + mlx_key.substr(14);
        k = replace_all(k, ".embed_tokens.", ".embedding.token_embedding.");
        k = replace_all(k, ".proj.", ".encoder_bridge.");
        k = replace_all(k, ".norm.", ".final_norm.");
        k = replace_all(k, ".input_layernorm.", ".self_norm.");
        k = replace_all(k, ".self_attn.", ".self_attention.");
        k = replace_all(k, ".post_attention_layernorm.", ".cross_norm.");
        k = replace_all(k, ".encoder_attn.", ".cross_attention.");
        k = replace_all(k, ".final_layernorm.", ".ffn_norm.");
        k = replace_all(k, ".mlp.", ".ffn.");
        return k;
    }
    return mlx_key;
}

struct LinearWeight {
    TensorView w;
    TensorView s;
    TensorView b;
    TensorView bias;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint32_t quant_kind = 0;
    uint32_t group_size = 64;
    uint32_t scale_dtype = 0;
    uint32_t has_bias = 0;
    uint32_t bias_dtype = 0;
};

struct Conv2dWeight {
    TensorView w;
    TensorView bias;
    uint32_t w_dtype = 0;
};

struct EncoderLayerWeights {
    TensorView norm_ff1;
    LinearWeight ff1_gate;
    LinearWeight ff1_up;
    LinearWeight ff1_down;

    TensorView norm_self_att;
    LinearWeight q_proj;
    LinearWeight k_proj;
    LinearWeight v_proj;
    LinearWeight o_proj;
    TensorView q_norm;
    TensorView k_norm;

    TensorView norm_conv;
    LinearWeight conv_pw1;
    TensorView conv_dw_w;
    TensorView conv_dw_b;
    uint32_t conv_dw_dtype = 0;
    id<MTLBuffer> bn_scale = nil;
    id<MTLBuffer> bn_shift = nil;
    LinearWeight conv_pw2;

    TensorView norm_ff2;
    LinearWeight ff2_gate;
    LinearWeight ff2_up;
    LinearWeight ff2_down;
};

struct DecoderLayerWeights {
    TensorView input_layernorm;
    LinearWeight self_q;
    LinearWeight self_k;
    LinearWeight self_v;
    LinearWeight self_o;
    TensorView self_q_norm;
    TensorView self_k_norm;

    TensorView post_attention_layernorm;
    LinearWeight cross_q;
    LinearWeight cross_k;
    LinearWeight cross_v;
    LinearWeight cross_o;
    TensorView cross_q_norm;
    TensorView cross_k_norm;

    TensorView final_layernorm;
    LinearWeight mlp_gate;
    LinearWeight mlp_up;
    LinearWeight mlp_down;
};

struct CohereAudioConfig {
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    int n_mels = 128;
    float preemph = 0.97f;
    float dither = 1e-5f;
    float log_zero_guard = 5.960464477539063e-8f; // 2^-24
    int max_audio_clip_s = 35;
    int overlap_chunk_s = 5;
};

struct CohereModelConfig {
    // Encoder
    int enc_hidden = 768;
    int enc_layers = 24;
    int enc_heads = 8;
    int enc_head_dim = 96;
    int enc_inter = 2304;
    int enc_conv_kernel = 9;
    int sub_factor = 8;
    int sub_channels = 256;
    int sub_stride = 2;
    int num_mel_bins = 128;
    float enc_rms_eps = 2.44140625e-10f;
    float enc_rope_theta = 10000.0f;
    float enc_ff_scale = 0.5f;

    // Decoder
    int dec_hidden = 1024;
    int dec_layers = 4;
    int dec_heads = 8;
    int dec_kv_heads = 4;
    int dec_cross_kv_heads = 8;
    int dec_head_dim = 128;
    int dec_inter = 3072;
    int dec_max_pos = 4096;
    float dec_rms_eps = 2.44140625e-10f;
    float dec_rope_theta = 10000.0f;

    // Global
    int vocab_size = 16384;
    int eos_token_id = 3;
    int decoder_start_token_id = 13764;
    bool tie_word_embeddings = true;
    int default_group_size = 64;
};

// Slaney Hz <-> Mel conversion matching librosa / mlx_audio.dsp.mel_filters(norm="slaney", mel_scale="slaney").
double slaney_hz_to_mel(double hz) {
    constexpr double f_min = 0.0;
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = (min_log_hz - f_min) / f_sp; // 15.0
    const double logstep = std::log(6.4) / 27.0;
    if (hz >= min_log_hz) {
        return min_log_mel + std::log(hz / min_log_hz) / logstep;
    }
    return (hz - f_min) / f_sp;
}

double slaney_mel_to_hz(double mel) {
    constexpr double f_min = 0.0;
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = (min_log_hz - f_min) / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hz * std::exp(logstep * (mel - min_log_mel));
    }
    return f_min + f_sp * mel;
}

bool is_cjk_text(const std::string& s) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        if ((p[i] & 0x80u) == 0u) {
            cp = p[i];
            i += 1;
        } else if ((p[i] & 0xE0u) == 0xC0u && i + 1 < n) {
            cp = ((p[i] & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
            i += 2;
        } else if ((p[i] & 0xF0u) == 0xE0u && i + 2 < n) {
            cp = ((p[i] & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu);
            i += 3;
        } else if ((p[i] & 0xF8u) == 0xF0u && i + 3 < n) {
            cp = ((p[i] & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) |
                 ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
            i += 4;
        } else {
            i += 1;
            continue;
        }
        if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
            (cp >= 0x3400u && cp <= 0x4DBFu)) {
            return true;
        }
    }
    return false;
}

std::string trim_string(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

int parse_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

class CohereAsrV2Engine final : public SttEngine {
public:
    CohereAsrV2Engine(MetalContext& ctx, const std::string& model_dir)
        : ctx_(ctx), model_dir_(model_dir), arch_("cohere_asr_v2") {
        const auto t0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            namespace fs = std::filesystem;
            model_id_ = derive_model_id(model_dir);

            load_configs(model_dir);
            load_tokenizer(model_dir);
            load_weights(model_dir);
            init_frontend();
            init_pipelines();
        }
        load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    ~CohereAsrV2Engine() override {
        if (fft_setup_) {
            vDSP_destroy_fftsetup(fft_setup_);
            fft_setup_ = nullptr;
        }
    }

    const std::string& model_id() const override { return model_id_; }
    const std::string& arch() const override { return arch_; }
    double load_time_ms() const override { return load_ms_; }
    size_t weight_bytes() const override { return store_.total_mapped_bytes(); }

    SttResult transcribe_wav_bytes(const uint8_t* data, size_t len,
                                   const std::string& language,
                                   const std::string& transcript_mode,
                                   int max_tokens) override {
        SttRequest req;
        req.language = language;
        req.transcript_mode = transcript_mode;
        req.max_tokens = max_tokens;
        std::string err;
        if (!decode_wav_to_16k_mono(data, len, req.pcm_16k, err)) {
            throw std::runtime_error("WAV decode failed: " + err);
        }
        return transcribe(req);
    }

    SttResult transcribe(const SttRequest& req) override {
        std::lock_guard<std::mutex> lock(run_mtx_);
        const auto t_start = std::chrono::steady_clock::now();

        SttResult res;
        res.model_id = model_id_;
        res.language = normalize_language(req.language);
        const std::string mode = (req.transcript_mode == "verbatim") ? "verbatim" : "clean";
        res.audio_seconds = static_cast<double>(req.pcm_16k.size()) / static_cast<double>(audio_cfg_.sample_rate);

        if (static_cast<int>(req.pcm_16k.size()) < audio_cfg_.hop_length) {
            res.total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            return res;
        }

        const std::vector<int> prompt = build_prompt_tokens(res.language, mode);
        const int max_tok_req = (req.max_tokens > 0) ? req.max_tokens : 512;
        const int budget = std::min(max_tok_req, std::max(1, cfg_.dec_max_pos - static_cast<int>(prompt.size())));

        const size_t chunk_size = static_cast<size_t>(audio_cfg_.max_audio_clip_s) * static_cast<size_t>(audio_cfg_.sample_rate);
        const size_t search_size = static_cast<size_t>(audio_cfg_.overlap_chunk_s) * static_cast<size_t>(audio_cfg_.sample_rate);
        constexpr size_t kEnergyWin = 1600u;

        std::vector<std::string> chunk_texts;
        size_t pos = 0;
        const size_t total_samples = req.pcm_16k.size();

        @autoreleasepool {
            while (pos < total_samples) {
                size_t end = std::min(pos + chunk_size, total_samples);
                if (end < total_samples && end > search_size + kEnergyWin) {
                    const size_t search_start = end - search_size;
                    size_t best_end = end;
                    double best_energy = std::numeric_limits<double>::infinity();
                    for (size_t cand = search_start; cand + kEnergyWin < end; cand += kEnergyWin) {
                        double e = 0.0;
                        for (size_t k = 0; k < kEnergyWin; ++k) {
                            const double v = static_cast<double>(req.pcm_16k[cand + k]);
                            e += v * v;
                        }
                        if (e < best_energy) {
                            best_energy = e;
                            best_end = cand;
                        }
                    }
                    if (best_end > pos + static_cast<size_t>(audio_cfg_.hop_length)) {
                        end = best_end;
                    }
                }

                const size_t chunk_len = end - pos;
                if (static_cast<int>(chunk_len) < audio_cfg_.hop_length) {
                    break;
                }

                double fe_ms = 0.0;
                double enc_ms = 0.0;
                double dec_ms = 0.0;
                int chunk_toks = 0;
                std::string text = transcribe_chunk(
                    req.pcm_16k.data() + pos, chunk_len, prompt, budget, fe_ms, enc_ms, dec_ms, chunk_toks);

                res.frontend_ms += fe_ms;
                res.encode_ms += enc_ms;
                res.decode_ms += dec_ms;
                res.tokens += chunk_toks;
                if (!text.empty()) {
                    chunk_texts.push_back(std::move(text));
                }
                pos = end;
            }
        }

        // Join chunk transcripts (no space for Japanese / Chinese, single space otherwise).
        std::string joined_raw;
        for (const auto& ct : chunk_texts) joined_raw += ct;
        const bool no_space = (res.language == "ja" || res.language == "zh" ||
                               (res.language == "auto" && is_cjk_text(joined_raw)));
        const char* sep = no_space ? "" : " ";
        for (size_t i = 0; i < chunk_texts.size(); ++i) {
            if (i > 0) res.text += sep;
            res.text += chunk_texts[i];
        }

        res.total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        return res;
    }

private:
    static std::string derive_model_id(const std::string& model_dir) {
        namespace fs = std::filesystem;
        std::string cleaned = model_dir;
        while (cleaned.size() > 1 && cleaned.back() == '/') cleaned.pop_back();
        fs::path p(cleaned);
        std::error_code ec;
        fs::path canon = fs::weakly_canonical(p, ec);
        if (!ec && !canon.empty()) p = std::move(canon);
        if (p.has_parent_path() && p.parent_path().filename() == "snapshots") {
            const std::string hub_dir = p.parent_path().parent_path().filename().string();
            if (hub_dir.rfind("models--", 0) == 0) {
                const size_t sep = hub_dir.find("--", 8);
                if (sep != std::string::npos && sep + 2 < hub_dir.size()) {
                    return hub_dir.substr(sep + 2);
                }
            }
        }
        std::string base = p.filename().string();
        return base.empty() ? cleaned : base;
    }

    void load_configs(const std::string& model_dir) {
        const std::string cfg_path = model_dir + "/config.json";
        const Json root = parse_json(read_file_to_string(cfg_path));
        const std::string mtype = root["model_type"].as_string();
        if (!mtype.empty() && mtype != "cohere_asr_v2") {
            throw std::runtime_error("Unsupported STT model_type '" + mtype + "' (expected cohere_asr_v2)");
        }

        cfg_.vocab_size = static_cast<int>(root["vocab_size"].as_int(16384));
        cfg_.eos_token_id = static_cast<int>(root["eos_token_id"].as_int(3));
        cfg_.decoder_start_token_id = static_cast<int>(root["decoder_start_token_id"].as_int(13764));
        cfg_.tie_word_embeddings = root["tie_word_embeddings"].as_bool(true);

        if (root.contains("quantization") && root["quantization"].is_object()) {
            cfg_.default_group_size = static_cast<int>(root["quantization"]["group_size"].as_int(64));
        } else if (root.contains("quantization_config") && root["quantization_config"].is_object()) {
            cfg_.default_group_size = static_cast<int>(root["quantization_config"]["group_size"].as_int(64));
        }

        const Json& ec = root["encoder_config"];
        if (ec.is_object()) {
            cfg_.enc_hidden = static_cast<int>(ec["hidden_size"].as_int(768));
            cfg_.enc_layers = static_cast<int>(ec["num_hidden_layers"].as_int(24));
            cfg_.enc_heads = static_cast<int>(ec["num_attention_heads"].as_int(8));
            cfg_.enc_head_dim = static_cast<int>(ec["head_dim"].as_int(cfg_.enc_hidden / std::max(1, cfg_.enc_heads)));
            cfg_.enc_inter = static_cast<int>(ec["intermediate_size"].as_int(2304));
            cfg_.enc_conv_kernel = static_cast<int>(ec["conv_kernel_size"].as_int(9));
            cfg_.sub_factor = static_cast<int>(ec["subsampling_factor"].as_int(8));
            cfg_.sub_channels = static_cast<int>(ec["subsampling_conv_channels"].as_int(256));
            cfg_.sub_stride = static_cast<int>(ec["subsampling_conv_stride"].as_int(2));
            cfg_.num_mel_bins = static_cast<int>(ec["num_mel_bins"].as_int(128));
            cfg_.enc_rms_eps = static_cast<float>(ec["rms_norm_eps"].as_double(2.44140625e-10));
            cfg_.enc_ff_scale = static_cast<float>(ec["feed_forward_residual_scale"].as_double(0.5));
            if (ec.contains("rope_parameters") && ec["rope_parameters"].is_object()) {
                cfg_.enc_rope_theta = static_cast<float>(ec["rope_parameters"]["rope_theta"].as_double(10000.0));
            }
        }

        const Json& dc = root["decoder_config"];
        if (dc.is_object()) {
            cfg_.dec_hidden = static_cast<int>(dc["hidden_size"].as_int(1024));
            cfg_.dec_layers = static_cast<int>(dc["num_hidden_layers"].as_int(4));
            cfg_.dec_heads = static_cast<int>(dc["num_attention_heads"].as_int(8));
            cfg_.dec_kv_heads = static_cast<int>(dc["num_key_value_heads"].as_int(4));
            cfg_.dec_cross_kv_heads = cfg_.dec_heads;
            cfg_.dec_head_dim = static_cast<int>(dc["head_dim"].as_int(cfg_.dec_hidden / std::max(1, cfg_.dec_heads)));
            cfg_.dec_inter = static_cast<int>(dc["intermediate_size"].as_int(3072));
            cfg_.dec_max_pos = static_cast<int>(dc["max_position_embeddings"].as_int(4096));
            cfg_.dec_rms_eps = static_cast<float>(dc["rms_norm_eps"].as_double(2.44140625e-10));
            if (dc.contains("rope_parameters") && dc["rope_parameters"].is_object()) {
                cfg_.dec_rope_theta = static_cast<float>(dc["rope_parameters"]["rope_theta"].as_double(10000.0));
            }
        }

        // Optional processor_config.json overrides for audio frontend
        const std::string proc_path = model_dir + "/processor_config.json";
        std::error_code ec_fs;
        if (std::filesystem::is_regular_file(proc_path, ec_fs) && !ec_fs) {
            const Json proc = parse_json(read_file_to_string(proc_path));
            const Json& fe = proc["feature_extractor"];
            if (fe.is_object()) {
                audio_cfg_.sample_rate = static_cast<int>(fe["sampling_rate"].as_int(16000));
                audio_cfg_.n_fft = static_cast<int>(fe["n_fft"].as_int(512));
                audio_cfg_.win_length = static_cast<int>(fe["win_length"].as_int(400));
                audio_cfg_.hop_length = static_cast<int>(fe["hop_length"].as_int(160));
                audio_cfg_.n_mels = static_cast<int>(fe["feature_size"].as_int(cfg_.num_mel_bins));
                audio_cfg_.preemph = static_cast<float>(fe["preemphasis"].as_double(0.97));
                audio_cfg_.dither = static_cast<float>(fe["dither"].as_double(1e-5));
                audio_cfg_.max_audio_clip_s = static_cast<int>(fe["max_audio_clip_s"].as_int(35));
                audio_cfg_.overlap_chunk_s = static_cast<int>(fe["overlap_chunk_second"].as_int(5));
            }
        }
    }

    void load_tokenizer(const std::string& model_dir) {
        const std::string tok_path = model_dir + "/tokenizer.json";
        const Json root = parse_json(read_file_to_string(tok_path));
        const Json& model_obj = root["model"];
        const Json& vocab = model_obj["vocab"];
        if (!vocab.is_object()) {
            throw std::runtime_error("CohereAsrV2: tokenizer.json missing model.vocab object");
        }

        int max_id = cfg_.vocab_size - 1;
        for (const auto& kv : vocab.as_object()) {
            const int id = static_cast<int>(kv.second.as_int(-1));
            if (id > max_id) max_id = id;
        }
        const Json& added = root["added_tokens"];
        if (added.is_array()) {
            for (const auto& item : added.as_array()) {
                const int id = static_cast<int>(item["id"].as_int(-1));
                if (id > max_id) max_id = id;
            }
        }

        const size_t n_vocab = static_cast<size_t>(max_id + 1);
        id_to_piece_.assign(n_vocab, {});
        is_special_.assign(n_vocab, 0u);

        for (const auto& kv : vocab.as_object()) {
            const int id = static_cast<int>(kv.second.as_int(-1));
            if (id >= 0 && static_cast<size_t>(id) < n_vocab) {
                id_to_piece_[static_cast<size_t>(id)] = kv.first;
                token_to_id_[kv.first] = id;
            }
        }
        if (added.is_array()) {
            for (const auto& item : added.as_array()) {
                const int id = static_cast<int>(item["id"].as_int(-1));
                const std::string content = item["content"].as_string();
                const bool special = item["special"].as_bool(false);
                if (id >= 0 && static_cast<size_t>(id) < n_vocab) {
                    id_to_piece_[static_cast<size_t>(id)] = content;
                    token_to_id_[content] = id;
                    is_special_[static_cast<size_t>(id)] = special ? 1u : 0u;
                }
            }
        }
        if (auto it = token_to_id_.find("<|nospeech|>"); it != token_to_id_.end()) {
            nospeech_token_id_ = it->second;
        }
    }

    bool has_tensor(const std::string& mlx_key) const {
        if (store_.has(mlx_key)) return true;
        const std::string hf = to_hf_key_alias(mlx_key);
        return (hf != mlx_key) && store_.has(hf);
    }

    const TensorView& get_tensor(const std::string& mlx_key) const {
        if (store_.has(mlx_key)) return store_.get(mlx_key);
        const std::string hf = to_hf_key_alias(mlx_key);
        if (hf != mlx_key && store_.has(hf)) return store_.get(hf);
        throw std::runtime_error("CohereAsrV2: missing required tensor '" + mlx_key +
                                 "' (HF alias '" + hf + "')");
    }

    LinearWeight bind_linear(const std::string& prefix, uint32_t out_dim, uint32_t in_dim) const {
        LinearWeight lw;
        lw.w = get_tensor(prefix + ".weight");
        lw.out_dim = out_dim;
        lw.in_dim = in_dim;

        if (has_tensor(prefix + ".scales") && has_tensor(prefix + ".biases")) {
            lw.s = get_tensor(prefix + ".scales");
            lw.b = get_tensor(prefix + ".biases");
            lw.scale_dtype = scalar_dtype_code(lw.s.dtype);
            uint32_t gs = static_cast<uint32_t>(cfg_.default_group_size);
            if (!lw.s.shape.empty() && lw.s.shape.back() > 0) {
                const uint32_t n_groups = static_cast<uint32_t>(lw.s.shape.back());
                if (in_dim % n_groups == 0u) {
                    gs = in_dim / n_groups;
                }
            }
            lw.group_size = gs;
            const size_t q8_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
            const size_t q4_bytes = q8_bytes / 2u;
            if (lw.w.nbytes == q8_bytes) {
                lw.quant_kind = 3u; // MLX Q8
            } else if (lw.w.nbytes == q4_bytes) {
                lw.quant_kind = 4u; // MLX Q4
            } else {
                throw std::runtime_error("CohereAsrV2: unexpected quantized weight size for '" + prefix +
                                         "' (nbytes=" + std::to_string(lw.w.nbytes) +
                                         ", expected " + std::to_string(q8_bytes) + " or " +
                                         std::to_string(q4_bytes) + ")");
            }
        } else {
            lw.quant_kind = scalar_dtype_code(lw.w.dtype);
            lw.group_size = 64u;
            lw.scale_dtype = lw.quant_kind;
        }

        if (has_tensor(prefix + ".bias")) {
            lw.bias = get_tensor(prefix + ".bias");
            lw.has_bias = 1u;
            lw.bias_dtype = scalar_dtype_code(lw.bias.dtype);
        }
        return lw;
    }

    Conv2dWeight bind_conv2d(const std::string& prefix) const {
        Conv2dWeight cw;
        cw.w = get_tensor(prefix + ".weight");
        cw.bias = get_tensor(prefix + ".bias");
        cw.w_dtype = scalar_dtype_code(cw.w.dtype);
        return cw;
    }

    void load_weights(const std::string& model_dir) {
        const std::vector<std::string> skip_prefixes = {
            "word_boundary_head.",
            "word_timestamp_head.",
            "aux_ctc.",
        };
        store_.load_dir(ctx_.device(), model_dir, skip_prefixes,
                        /*prefetch_now=*/true,
                        /*allow_unaligned_q4=*/true,
                        /*allow_unaligned_bf16=*/true);

        dummy_buf_ = (id<MTLBuffer>)ctx_.alloc_shared(64u);

        // Subsampler (stride-2 depthwise separable conv2d stack)
        sub_conv0_ = bind_conv2d("model.encoder.subsampler.layers.0");
        sub_conv2_ = bind_conv2d("model.encoder.subsampler.layers.2");
        sub_conv3_ = bind_conv2d("model.encoder.subsampler.layers.3");
        sub_conv5_ = bind_conv2d("model.encoder.subsampler.layers.5");
        sub_conv6_ = bind_conv2d("model.encoder.subsampler.layers.6");

        const uint32_t flat_dim = static_cast<uint32_t>(cfg_.sub_channels * (cfg_.num_mel_bins / cfg_.sub_factor));
        sub_linear_ = bind_linear("model.encoder.subsampler.linear",
                                  static_cast<uint32_t>(cfg_.enc_hidden), flat_dim);

        // Encoder Conformer blocks
        enc_layers_.resize(static_cast<size_t>(cfg_.enc_layers));
        const uint32_t H = static_cast<uint32_t>(cfg_.enc_hidden);
        const uint32_t I = static_cast<uint32_t>(cfg_.enc_inter);
        for (int i = 0; i < cfg_.enc_layers; ++i) {
            const std::string p = "model.encoder.layers." + std::to_string(i);
            auto& lw = enc_layers_[static_cast<size_t>(i)];

            lw.norm_ff1 = get_tensor(p + ".norm_feed_forward1.weight");
            lw.ff1_gate = bind_linear(p + ".feed_forward1.gate_proj", I, H);
            lw.ff1_up   = bind_linear(p + ".feed_forward1.up_proj", I, H);
            lw.ff1_down = bind_linear(p + ".feed_forward1.down_proj", H, I);

            lw.norm_self_att = get_tensor(p + ".norm_self_att.weight");
            lw.q_proj = bind_linear(p + ".self_attn.q_proj", H, H);
            lw.k_proj = bind_linear(p + ".self_attn.k_proj", H, H);
            lw.v_proj = bind_linear(p + ".self_attn.v_proj", H, H);
            lw.o_proj = bind_linear(p + ".self_attn.o_proj", H, H);
            lw.q_norm = get_tensor(p + ".self_attn.q_norm.weight");
            lw.k_norm = get_tensor(p + ".self_attn.k_norm.weight");

            lw.norm_conv = get_tensor(p + ".norm_conv.weight");
            lw.conv_pw1  = bind_linear(p + ".conv.pointwise_conv1", 2u * H, H);
            lw.conv_dw_w = get_tensor(p + ".conv.depthwise_conv.weight");
            lw.conv_dw_b = get_tensor(p + ".conv.depthwise_conv.bias");
            lw.conv_dw_dtype = scalar_dtype_code(lw.conv_dw_w.dtype);

            // Pre-fold BatchNorm1d (eps = 1e-5) into FP32 scale & shift buffers
            const TensorView& bn_w = get_tensor(p + ".conv.norm.weight");
            const TensorView& bn_b = get_tensor(p + ".conv.norm.bias");
            const TensorView& bn_m = get_tensor(p + ".conv.norm.running_mean");
            const TensorView& bn_v = get_tensor(p + ".conv.norm.running_var");
            std::vector<float> scale_f(H);
            std::vector<float> shift_f(H);
            for (uint32_t h = 0; h < H; ++h) {
                const float wv = host_read_scalar(bn_w, h);
                const float bv = host_read_scalar(bn_b, h);
                const float mv = host_read_scalar(bn_m, h);
                const float vv = host_read_scalar(bn_v, h);
                const float sc = wv / std::sqrt(vv + 1e-5f);
                scale_f[h] = sc;
                shift_f[h] = bv - mv * sc;
            }
            lw.bn_scale = (id<MTLBuffer>)ctx_.alloc_shared_copy(scale_f.data(), H * sizeof(float));
            lw.bn_shift = (id<MTLBuffer>)ctx_.alloc_shared_copy(shift_f.data(), H * sizeof(float));
            lw.conv_pw2 = bind_linear(p + ".conv.pointwise_conv2", H, H);

            lw.norm_ff2 = get_tensor(p + ".norm_feed_forward2.weight");
            lw.ff2_gate = bind_linear(p + ".feed_forward2.gate_proj", I, H);
            lw.ff2_up   = bind_linear(p + ".feed_forward2.up_proj", I, H);
            lw.ff2_down = bind_linear(p + ".feed_forward2.down_proj", H, I);
        }
        enc_out_norm_ = get_tensor("model.encoder.out_norm.weight");

        // Decoder
        const uint32_t DH = static_cast<uint32_t>(cfg_.dec_hidden);
        const uint32_t DI = static_cast<uint32_t>(cfg_.dec_inter);
        const uint32_t DQ = static_cast<uint32_t>(cfg_.dec_heads * cfg_.dec_head_dim);
        const uint32_t DKV = static_cast<uint32_t>(cfg_.dec_kv_heads * cfg_.dec_head_dim);
        const uint32_t DCKV = static_cast<uint32_t>(cfg_.dec_cross_kv_heads * cfg_.dec_head_dim);

        dec_embed_ = bind_linear("model.decoder.embed_tokens", static_cast<uint32_t>(cfg_.vocab_size), DH);
        dec_proj_  = bind_linear("model.decoder.proj", DH, H);
        dec_norm_  = get_tensor("model.decoder.norm.weight");
        if (!cfg_.tie_word_embeddings && has_tensor("proj_out.weight")) {
            dec_lm_head_ = bind_linear("proj_out", static_cast<uint32_t>(cfg_.vocab_size), DH);
        } else {
            dec_lm_head_ = dec_embed_;
        }

        dec_layers_.resize(static_cast<size_t>(cfg_.dec_layers));
        for (int i = 0; i < cfg_.dec_layers; ++i) {
            const std::string p = "model.decoder.layers." + std::to_string(i);
            auto& lw = dec_layers_[static_cast<size_t>(i)];

            lw.input_layernorm = get_tensor(p + ".input_layernorm.weight");
            lw.self_q = bind_linear(p + ".self_attn.q_proj", DQ, DH);
            lw.self_k = bind_linear(p + ".self_attn.k_proj", DKV, DH);
            lw.self_v = bind_linear(p + ".self_attn.v_proj", DKV, DH);
            lw.self_o = bind_linear(p + ".self_attn.o_proj", DH, DQ);
            lw.self_q_norm = get_tensor(p + ".self_attn.q_norm.weight");
            lw.self_k_norm = get_tensor(p + ".self_attn.k_norm.weight");

            lw.post_attention_layernorm = get_tensor(p + ".post_attention_layernorm.weight");
            lw.cross_q = bind_linear(p + ".encoder_attn.q_proj", DQ, DH);
            lw.cross_k = bind_linear(p + ".encoder_attn.k_proj", DCKV, DH);
            lw.cross_v = bind_linear(p + ".encoder_attn.v_proj", DCKV, DH);
            lw.cross_o = bind_linear(p + ".encoder_attn.o_proj", DH, DQ);
            lw.cross_q_norm = get_tensor(p + ".encoder_attn.q_norm.weight");
            lw.cross_k_norm = get_tensor(p + ".encoder_attn.k_norm.weight");

            lw.final_layernorm = get_tensor(p + ".final_layernorm.weight");
            lw.mlp_gate = bind_linear(p + ".mlp.gate_proj", DI, DH);
            lw.mlp_up   = bind_linear(p + ".mlp.up_proj", DI, DH);
            lw.mlp_down = bind_linear(p + ".mlp.down_proj", DH, DI);
        }
    }

    void init_frontend() {
        const int n_fft = audio_cfg_.n_fft;
        const int win_len = audio_cfg_.win_length;
        const int n_bins = n_fft / 2 + 1;
        const int n_mels = audio_cfg_.n_mels;

        // 1. Symmetric Hann window zero-padded symmetrically to n_fft
        stft_window_.assign(static_cast<size_t>(n_fft), 0.0f);
        const int left_pad = (n_fft - win_len) / 2;
        if (store_.has("preprocessor.featurizer.window")) {
            const TensorView& wv = store_.get("preprocessor.featurizer.window");
            const int n_copy = std::min(win_len, static_cast<int>(wv.numel()));
            for (int i = 0; i < n_copy; ++i) {
                stft_window_[static_cast<size_t>(left_pad + i)] = host_read_scalar(wv, static_cast<size_t>(i));
            }
        } else {
            constexpr double kTwoPi = 6.28318530717958647692;
            const double denom = static_cast<double>(std::max(1, win_len - 1));
            for (int i = 0; i < win_len; ++i) {
                stft_window_[static_cast<size_t>(left_pad + i)] =
                    static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / denom)));
            }
        }

        // 2. Slaney 128-bin mel filterbank [n_mels, n_bins]
        mel_fb_.assign(static_cast<size_t>(n_mels) * static_cast<size_t>(n_bins), 0.0f);
        if (store_.has("preprocessor.featurizer.fb")) {
            const TensorView& fb = store_.get("preprocessor.featurizer.fb");
            const size_t expected = static_cast<size_t>(n_mels) * static_cast<size_t>(n_bins);
            if (static_cast<size_t>(fb.numel()) == expected) {
                for (size_t i = 0; i < expected; ++i) {
                    mel_fb_[i] = host_read_scalar(fb, i);
                }
            }
        } else {
            const double f_min = 0.0;
            const double f_max = static_cast<double>(audio_cfg_.sample_rate) * 0.5;
            const double mel_min = slaney_hz_to_mel(f_min);
            const double mel_max = slaney_hz_to_mel(f_max);
            std::vector<double> f_pts(static_cast<size_t>(n_mels + 2));
            for (int i = 0; i < n_mels + 2; ++i) {
                const double frac = static_cast<double>(i) / static_cast<double>(n_mels + 1);
                f_pts[static_cast<size_t>(i)] = slaney_mel_to_hz(mel_min + frac * (mel_max - mel_min));
            }
            std::vector<double> all_freqs(static_cast<size_t>(n_bins));
            for (int k = 0; k < n_bins; ++k) {
                all_freqs[static_cast<size_t>(k)] =
                    static_cast<double>(k) * f_max / static_cast<double>(n_bins - 1);
            }
            for (int m = 0; m < n_mels; ++m) {
                const double f0 = f_pts[static_cast<size_t>(m)];
                const double f1 = f_pts[static_cast<size_t>(m + 1)];
                const double f2 = f_pts[static_cast<size_t>(m + 2)];
                const double enorm = 2.0 / (f2 - f0);
                for (int k = 0; k < n_bins; ++k) {
                    const double fk = all_freqs[static_cast<size_t>(k)];
                    const double lower = (fk - f0) / (f1 - f0);
                    const double upper = (f2 - fk) / (f2 - f1);
                    const double w = std::max(0.0, std::min(lower, upper)) * enorm;
                    mel_fb_[static_cast<size_t>(m) * static_cast<size_t>(n_bins) + static_cast<size_t>(k)] =
                        static_cast<float>(w);
                }
            }
        }

        // 3. vDSP FFT setup (n_fft = 512 -> log2n = 9)
        fft_log2n_ = static_cast<vDSP_Length>(std::llround(std::log2(static_cast<double>(n_fft))));
        fft_setup_ = vDSP_create_fftsetup(fft_log2n_, kFFTRadix2);
        if (!fft_setup_) {
            throw std::runtime_error("CohereAsrV2: vDSP_create_fftsetup failed");
        }
    }

    void init_pipelines() {
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(
            ctx_.device(), "cohere_asr_m30.metallib");
        if (!lib) {
            throw std::runtime_error("CohereAsrV2: failed to load cohere_asr_m30.metallib");
        }
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            return (id<MTLComputePipelineState>)MetalContext::pipeline_cached(
                ctx_.device(), "cohere_asr", lib, name);
        };
        pso_conv2d_s2_  = mk("cohere_conv2d_s2");
        pso_conv2d_pw1_ = mk("cohere_conv2d_pw1");
        pso_flatten_    = mk("cohere_subsampler_flatten");
        pso_gemv_       = mk("cohere_linear_gemv");
        pso_gemm_       = mk("cohere_linear_gemm");
        pso_rmsnorm_    = mk("cohere_rmsnorm");
        pso_silu_mul_   = mk("cohere_silu_mul");
        pso_qk_rope_    = mk("cohere_qknorm_rope");
        pso_sdpa_       = mk("cohere_sdpa");
        pso_conv_glu_   = mk("cohere_conv_glu_mask");
        pso_dw_conv1d_  = mk("cohere_depthwise_conv1d_bn_silu");
        pso_embed_      = mk("cohere_embed_lookup");
        pso_argmax_     = mk("cohere_argmax");
    }

    // Computes [n_frames, 128] normalized log-mel spectrogram matching CohereAudioFrontend.
    void extract_mel_features(const float* pcm, size_t n_samples,
                              std::vector<float>& out_mel,
                              int& out_frames,
                              int& out_seq_len) {
        const int n_fft = audio_cfg_.n_fft;
        const int half_fft = n_fft / 2;
        const int n_bins = half_fft + 1;
        const int hop = audio_cfg_.hop_length;
        const int n_mels = audio_cfg_.n_mels;

        // Center zero-padded buffer: [half_fft zeros | preemph(dither(pcm)) | half_fft zeros]
        std::vector<float> padded(n_samples + static_cast<size_t>(n_fft), 0.0f);
        float* x = padded.data() + half_fft;

        // Deterministic dither seeded with sample count (matching mlx_cohere_audio.py)
        if (audio_cfg_.dither > 0.0f) {
            std::mt19937_64 rng(static_cast<uint64_t>(n_samples));
            std::normal_distribution<float> dist(0.0f, audio_cfg_.dither);
            for (size_t i = 0; i < n_samples; ++i) {
                x[i] = pcm[i] + dist(rng);
            }
        } else {
            std::memcpy(x, pcm, n_samples * sizeof(float));
        }

        // Pre-emphasis in-place from back to front: x[i] = x[i] - preemph * x[i-1]
        if (audio_cfg_.preemph > 0.0f && n_samples > 1u) {
            const float pre = audio_cfg_.preemph;
            for (size_t i = n_samples - 1u; i >= 1u; --i) {
                x[i] -= pre * x[i - 1u];
            }
        }

        const int n_frames = static_cast<int>(1u + n_samples / static_cast<size_t>(hop));
        const int seq_len = std::min(static_cast<int>(n_samples / static_cast<size_t>(hop)), n_frames);
        out_frames = n_frames;
        out_seq_len = seq_len;

        std::vector<float> power(static_cast<size_t>(n_frames) * static_cast<size_t>(n_bins), 0.0f);
        std::vector<float> frame_buf(static_cast<size_t>(n_fft), 0.0f);
        std::vector<float> realp(static_cast<size_t>(half_fft), 0.0f);
        std::vector<float> imagp(static_cast<size_t>(half_fft), 0.0f);
        DSPSplitComplex split{realp.data(), imagp.data()};

        for (int t = 0; t < n_frames; ++t) {
            const float* src = padded.data() + static_cast<size_t>(t) * static_cast<size_t>(hop);
            vDSP_vmul(src, 1, stft_window_.data(), 1, frame_buf.data(), 1, static_cast<vDSP_Length>(n_fft));
            vDSP_ctoz(reinterpret_cast<const DSPComplex*>(frame_buf.data()), 2,
                      &split, 1, static_cast<vDSP_Length>(half_fft));
            vDSP_fft_zrip(fft_setup_, &split, 1, fft_log2n_, FFT_FORWARD);

            float* p_row = power.data() + static_cast<size_t>(t) * static_cast<size_t>(n_bins);
            // vDSP_fft_zrip scales output by 2x -> power scales by 0.25x; Nyquist lives in imagp[0].
            p_row[0] = 0.25f * realp[0] * realp[0];
            p_row[half_fft] = 0.25f * imagp[0] * imagp[0];
            for (int k = 1; k < half_fft; ++k) {
                const float re = realp[static_cast<size_t>(k)];
                const float im = imagp[static_cast<size_t>(k)];
                p_row[k] = 0.25f * (re * re + im * im);
            }
        }

        // mel[n_frames, n_mels] = power[n_frames, n_bins] @ mel_fb^T[n_bins, n_mels]
        out_mel.assign(static_cast<size_t>(n_frames) * static_cast<size_t>(n_mels), 0.0f);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    n_frames, n_mels, n_bins,
                    1.0f,
                    power.data(), n_bins,
                    mel_fb_.data(), n_bins,
                    0.0f,
                    out_mel.data(), n_mels);

        // Log + Bessel-corrected per-feature normalization over 0..<seq_len + mask frames >= seq_len
        const float guard = audio_cfg_.log_zero_guard;
        for (size_t i = 0; i < out_mel.size(); ++i) {
            out_mel[i] = std::log(std::max(0.0f, out_mel[i]) + guard);
        }

        if (seq_len > 0) {
            for (int m = 0; m < n_mels; ++m) {
                double sum = 0.0;
                for (int t = 0; t < seq_len; ++t) {
                    sum += static_cast<double>(out_mel[static_cast<size_t>(t) * static_cast<size_t>(n_mels) + static_cast<size_t>(m)]);
                }
                const double mean = sum / static_cast<double>(seq_len);
                double var = 0.0;
                if (seq_len > 1) {
                    for (int t = 0; t < seq_len; ++t) {
                        const double d = static_cast<double>(out_mel[static_cast<size_t>(t) * static_cast<size_t>(n_mels) + static_cast<size_t>(m)]) - mean;
                        var += d * d;
                    }
                    var /= static_cast<double>(seq_len - 1);
                }
                const float inv_std = 1.0f / (static_cast<float>(std::sqrt(var)) + 1e-5f);
                const float mean_f = static_cast<float>(mean);
                for (int t = 0; t < seq_len; ++t) {
                    float& v = out_mel[static_cast<size_t>(t) * static_cast<size_t>(n_mels) + static_cast<size_t>(m)];
                    v = (v - mean_f) * inv_std;
                }
                for (int t = seq_len; t < n_frames; ++t) {
                    out_mel[static_cast<size_t>(t) * static_cast<size_t>(n_mels) + static_cast<size_t>(m)] = 0.0f;
                }
            }
        }
    }

    void ensure_workspace(uint32_t T0, uint32_t T1, uint32_t T2, uint32_t T3, uint32_t dec_cap) {
        const size_t H_enc = static_cast<size_t>(cfg_.enc_hidden);
        const size_t I_enc = static_cast<size_t>(cfg_.enc_inter);
        const size_t sub_c = static_cast<size_t>(cfg_.sub_channels);
        const size_t f_in  = static_cast<size_t>(cfg_.num_mel_bins);
        const size_t f1    = f_in / 2u;
        const size_t f2    = f1 / 2u;
        const size_t f3    = f2 / 2u;

        auto ensure_shared = [&](__strong id<MTLBuffer>& buf, size_t bytes) {
            if (buf == nil || [buf length] < bytes) {
                buf = (id<MTLBuffer>)ctx_.alloc_shared_uninit(std::max<size_t>(bytes, 256u));
            }
        };
        auto ensure_priv = [&](__strong id<MTLBuffer>& buf, size_t bytes) {
            if (buf == nil || [buf length] < bytes) {
                buf = (id<MTLBuffer>)ctx_.alloc_private(std::max<size_t>(bytes, 256u));
            }
        };

        ensure_shared(mel_buf_, static_cast<size_t>(T0) * f_in * sizeof(float));
        ensure_priv(sub_a_buf_, static_cast<size_t>(T1) * f1 * sub_c * sizeof(float));
        ensure_priv(sub_b_buf_, static_cast<size_t>(T2) * f2 * sub_c * sizeof(float));
        ensure_priv(sub_flat_buf_, static_cast<size_t>(T3) * f3 * sub_c * sizeof(float));

        ensure_priv(enc_x_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));
        ensure_priv(enc_norm_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));
        ensure_priv(enc_gate_buf_, static_cast<size_t>(T3) * I_enc * sizeof(float));
        ensure_priv(enc_up_buf_, static_cast<size_t>(T3) * I_enc * sizeof(float));
        ensure_priv(enc_q_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));
        ensure_priv(enc_k_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));
        ensure_priv(enc_v_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));
        ensure_priv(enc_attn_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));
        ensure_priv(enc_conv_pw1_buf_, static_cast<size_t>(T3) * (2u * H_enc) * sizeof(float));
        ensure_priv(enc_conv_glu_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));
        ensure_priv(enc_conv_dw_buf_, static_cast<size_t>(T3) * H_enc * sizeof(float));

        const size_t DH = static_cast<size_t>(cfg_.dec_hidden);
        const size_t DI = static_cast<size_t>(cfg_.dec_inter);
        const size_t DQ = static_cast<size_t>(cfg_.dec_heads * cfg_.dec_head_dim);
        const size_t DKV = static_cast<size_t>(cfg_.dec_kv_heads * cfg_.dec_head_dim);
        const size_t DCKV = static_cast<size_t>(cfg_.dec_cross_kv_heads * cfg_.dec_head_dim);
        const size_t max_prompt = 16u;

        ensure_priv(dec_mem_buf_, static_cast<size_t>(T3) * DH * sizeof(float));
        ensure_priv(dec_x_buf_, max_prompt * DH * sizeof(float));
        ensure_priv(dec_norm_buf_, max_prompt * DH * sizeof(float));
        ensure_priv(dec_q_buf_, max_prompt * DQ * sizeof(float));
        ensure_priv(dec_k_tmp_buf_, max_prompt * DKV * sizeof(float));
        ensure_priv(dec_attn_buf_, max_prompt * DQ * sizeof(float));
        ensure_priv(dec_gate_buf_, max_prompt * DI * sizeof(float));
        ensure_priv(dec_up_buf_, max_prompt * DI * sizeof(float));
        ensure_priv(dec_logits_buf_, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        ensure_shared(dec_ids_buf_, max_prompt * sizeof(int32_t));
        ensure_shared(dec_argmax_buf_, 64u);

        const size_t n_dl = static_cast<size_t>(cfg_.dec_layers);
        if (cross_k_bufs_.size() != n_dl) {
            cross_k_bufs_.assign(n_dl, nil);
            cross_v_bufs_.assign(n_dl, nil);
            self_k_bufs_.assign(n_dl, nil);
            self_v_bufs_.assign(n_dl, nil);
        }
        const size_t cross_bytes = static_cast<size_t>(T3) * DCKV * sizeof(float);
        const size_t self_bytes = static_cast<size_t>(dec_cap) * DKV * sizeof(float);
        for (size_t l = 0; l < n_dl; ++l) {
            ensure_priv(cross_k_bufs_[l], cross_bytes);
            ensure_priv(cross_v_bufs_[l], cross_bytes);
            ensure_priv(self_k_bufs_[l], self_bytes);
            ensure_priv(self_v_bufs_[l], self_bytes);
        }
    }

    void enc_linear(id<MTLComputeCommandEncoder> enc,
                    const LinearWeight& lw,
                    id<MTLBuffer> x_buf, size_t x_off,
                    id<MTLBuffer> y_buf, size_t y_off,
                    uint32_t M, float res_scale) {
        CohereLinearParams p{};
        p.M = M;
        p.N = lw.out_dim;
        p.K = lw.in_dim;
        p.quant_kind = lw.quant_kind;
        p.group_size = lw.group_size;
        p.scale_dtype = lw.scale_dtype;
        p.has_bias = lw.has_bias;
        p.bias_dtype = lw.bias_dtype;
        p.res_scale = res_scale;

        id<MTLBuffer> w_buf = (id<MTLBuffer>)lw.w.buffer;
        id<MTLBuffer> s_buf = lw.s.valid() ? (id<MTLBuffer>)lw.s.buffer : dummy_buf_;
        id<MTLBuffer> b_buf = lw.b.valid() ? (id<MTLBuffer>)lw.b.buffer : dummy_buf_;
        id<MTLBuffer> bi_buf = lw.bias.valid() ? (id<MTLBuffer>)lw.bias.buffer : dummy_buf_;

        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w_buf offset:lw.w.offset atIndex:1];
        [enc setBuffer:s_buf offset:(lw.s.valid() ? lw.s.offset : 0u) atIndex:2];
        [enc setBuffer:b_buf offset:(lw.b.valid() ? lw.b.offset : 0u) atIndex:3];
        [enc setBuffer:bi_buf offset:(lw.bias.valid() ? lw.bias.offset : 0u) atIndex:4];
        [enc setBuffer:y_buf offset:y_off atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];

        if (M == 1u) {
            [enc setComputePipelineState:pso_gemv_];
            [enc dispatchThreadgroups:MTLSizeMake((lw.out_dim + 3u) / 4u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:pso_gemm_];
            [enc dispatchThreadgroups:MTLSizeMake((lw.out_dim + 31u) / 32u, (M + 31u) / 32u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    }

    void enc_rmsnorm(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> x_buf, size_t x_off,
                     const TensorView& w,
                     id<MTLBuffer> y_buf, size_t y_off,
                     uint32_t T, uint32_t D, float eps) {
        CohereRmsNormParams p{T, D, scalar_dtype_code(w.dtype), eps};
        [enc setComputePipelineState:pso_rmsnorm_];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.buffer offset:w.offset atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    void enc_silu_mul(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> out, uint32_t count) {
        [enc setComputePipelineState:pso_silu_mul_];
        [enc setBuffer:gate offset:0 atIndex:0];
        [enc setBuffer:up offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&count length:sizeof(count) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
       threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    void enc_qknorm_rope(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x_buf, const TensorView& w, id<MTLBuffer> y_buf,
                         uint32_t T, uint32_t H, uint32_t D,
                         bool apply_rope, uint32_t pos_offset, uint32_t dst_row_offset,
                         float eps, float rope_theta) {
        CohereQkRopeParams p{
            T, H, D, scalar_dtype_code(w.dtype),
            apply_rope ? 1u : 0u, pos_offset, dst_row_offset, eps, rope_theta
        };
        [enc setComputePipelineState:pso_qk_rope_];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.buffer offset:w.offset atIndex:1];
        [enc setBuffer:y_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(H, T, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    void enc_sdpa(id<MTLComputeCommandEncoder> enc,
                  id<MTLBuffer> q_buf, id<MTLBuffer> k_buf, id<MTLBuffer> v_buf, id<MTLBuffer> o_buf,
                  uint32_t T_q, uint32_t valid_q, uint32_t valid_k,
                  uint32_t H_q, uint32_t H_kv, uint32_t D,
                  bool is_causal, uint32_t pos_offset) {
        CohereSdpaParams p{
            T_q, valid_q, valid_k, H_q, H_kv, D,
            is_causal ? 1u : 0u, pos_offset,
            1.0f / std::sqrt(static_cast<float>(D))
        };
        [enc setComputePipelineState:pso_sdpa_];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:k_buf offset:0 atIndex:1];
        [enc setBuffer:v_buf offset:0 atIndex:2];
        [enc setBuffer:o_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, T_q, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    void encode_decoder_forward(id<MTLComputeCommandEncoder> enc,
                                uint32_t T_q, uint32_t pos_offset, uint32_t valid_enc) {
        const uint32_t DH = static_cast<uint32_t>(cfg_.dec_hidden);
        const uint32_t DI = static_cast<uint32_t>(cfg_.dec_inter);
        const uint32_t HQ = static_cast<uint32_t>(cfg_.dec_heads);
        const uint32_t HKV = static_cast<uint32_t>(cfg_.dec_kv_heads);
        const uint32_t HCKV = static_cast<uint32_t>(cfg_.dec_cross_kv_heads);
        const uint32_t D = static_cast<uint32_t>(cfg_.dec_head_dim);

        // 1. Token embedding lookup
        {
            CohereEmbedParams ep{
                T_q, DH, dec_embed_.quant_kind, dec_embed_.group_size, dec_embed_.scale_dtype
            };
            id<MTLBuffer> s_buf = dec_embed_.s.valid() ? (id<MTLBuffer>)dec_embed_.s.buffer : dummy_buf_;
            id<MTLBuffer> b_buf = dec_embed_.b.valid() ? (id<MTLBuffer>)dec_embed_.b.buffer : dummy_buf_;
            [enc setComputePipelineState:pso_embed_];
            [enc setBuffer:dec_ids_buf_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)dec_embed_.w.buffer offset:dec_embed_.w.offset atIndex:1];
            [enc setBuffer:s_buf offset:(dec_embed_.s.valid() ? dec_embed_.s.offset : 0u) atIndex:2];
            [enc setBuffer:b_buf offset:(dec_embed_.b.valid() ? dec_embed_.b.offset : 0u) atIndex:3];
            [enc setBuffer:dec_x_buf_ offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(DH, T_q, 1u)
           threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        // 2. Decoder transformer layers (causal self-attn + cross-attn + SwiGLU MLP)
        const uint32_t valid_k_self = pos_offset + T_q;
        const size_t v_cache_byte_off = static_cast<size_t>(pos_offset) * static_cast<size_t>(HKV * D) * sizeof(float);

        for (size_t l = 0; l < dec_layers_.size(); ++l) {
            const auto& lw = dec_layers_[l];

            // Self-attention
            enc_rmsnorm(enc, dec_x_buf_, 0u, lw.input_layernorm, dec_norm_buf_, 0u, T_q, DH, cfg_.dec_rms_eps);
            enc_linear(enc, lw.self_q, dec_norm_buf_, 0u, dec_q_buf_, 0u, T_q, 0.0f);
            enc_linear(enc, lw.self_k, dec_norm_buf_, 0u, dec_k_tmp_buf_, 0u, T_q, 0.0f);
            enc_linear(enc, lw.self_v, dec_norm_buf_, 0u, self_v_bufs_[l], v_cache_byte_off, T_q, 0.0f);
            enc_qknorm_rope(enc, dec_q_buf_, lw.self_q_norm, dec_q_buf_,
                            T_q, HQ, D, /*apply_rope=*/true, pos_offset, 0u,
                            cfg_.dec_rms_eps, cfg_.dec_rope_theta);
            enc_qknorm_rope(enc, dec_k_tmp_buf_, lw.self_k_norm, self_k_bufs_[l],
                            T_q, HKV, D, /*apply_rope=*/true, pos_offset, pos_offset,
                            cfg_.dec_rms_eps, cfg_.dec_rope_theta);
            enc_sdpa(enc, dec_q_buf_, self_k_bufs_[l], self_v_bufs_[l], dec_attn_buf_,
                     T_q, T_q, valid_k_self, HQ, HKV, D, /*is_causal=*/(T_q > 1u), pos_offset);
            enc_linear(enc, lw.self_o, dec_attn_buf_, 0u, dec_x_buf_, 0u, T_q, 1.0f);

            // Cross-attention over precomputed encoder memory KV
            enc_rmsnorm(enc, dec_x_buf_, 0u, lw.post_attention_layernorm, dec_norm_buf_, 0u, T_q, DH, cfg_.dec_rms_eps);
            enc_linear(enc, lw.cross_q, dec_norm_buf_, 0u, dec_q_buf_, 0u, T_q, 0.0f);
            enc_qknorm_rope(enc, dec_q_buf_, lw.cross_q_norm, dec_q_buf_,
                            T_q, HQ, D, /*apply_rope=*/false, 0u, 0u,
                            cfg_.dec_rms_eps, cfg_.dec_rope_theta);
            enc_sdpa(enc, dec_q_buf_, cross_k_bufs_[l], cross_v_bufs_[l], dec_attn_buf_,
                     T_q, T_q, valid_enc, HQ, HCKV, D, /*is_causal=*/false, 0u);
            enc_linear(enc, lw.cross_o, dec_attn_buf_, 0u, dec_x_buf_, 0u, T_q, 1.0f);

            // SwiGLU MLP
            enc_rmsnorm(enc, dec_x_buf_, 0u, lw.final_layernorm, dec_norm_buf_, 0u, T_q, DH, cfg_.dec_rms_eps);
            enc_linear(enc, lw.mlp_gate, dec_norm_buf_, 0u, dec_gate_buf_, 0u, T_q, 0.0f);
            enc_linear(enc, lw.mlp_up, dec_norm_buf_, 0u, dec_up_buf_, 0u, T_q, 0.0f);
            enc_silu_mul(enc, dec_gate_buf_, dec_up_buf_, dec_gate_buf_, T_q * DI);
            enc_linear(enc, lw.mlp_down, dec_gate_buf_, 0u, dec_x_buf_, 0u, T_q, 1.0f);
        }

        // 3. Final RMSNorm on last token -> LM head GEMV -> GPU argmax
        const size_t last_row_off = static_cast<size_t>(T_q - 1u) * static_cast<size_t>(DH) * sizeof(float);
        enc_rmsnorm(enc, dec_x_buf_, last_row_off, dec_norm_, dec_norm_buf_, 0u, 1u, DH, cfg_.dec_rms_eps);
        enc_linear(enc, dec_lm_head_, dec_norm_buf_, 0u, dec_logits_buf_, 0u, 1u, 0.0f);

        const uint32_t vocab_u = static_cast<uint32_t>(cfg_.vocab_size);
        [enc setComputePipelineState:pso_argmax_];
        [enc setBuffer:dec_logits_buf_ offset:0 atIndex:0];
        [enc setBuffer:dec_argmax_buf_ offset:0 atIndex:1];
        [enc setBytes:&vocab_u length:sizeof(vocab_u) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    std::string transcribe_chunk(const float* pcm, size_t n_samples,
                                 const std::vector<int>& prompt,
                                 int budget,
                                 double& out_fe_ms,
                                 double& out_enc_ms,
                                 double& out_dec_ms,
                                 int& out_tokens) {
        // 1. Audio frontend (Accelerate vDSP + BLAS)
        const auto t_fe0 = std::chrono::steady_clock::now();
        std::vector<float> mel;
        int T0_i = 0;
        int len0_i = 0;
        extract_mel_features(pcm, n_samples, mel, T0_i, len0_i);
        out_fe_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_fe0).count();
        if (T0_i <= 0 || len0_i <= 0) return {};

        const uint32_t T0 = static_cast<uint32_t>(T0_i);
        const uint32_t len0 = static_cast<uint32_t>(len0_i);
        const uint32_t T1 = (T0 - 1u) / 2u + 1u;
        const uint32_t len1 = (len0 - 1u) / 2u + 1u;
        const uint32_t T2 = (T1 - 1u) / 2u + 1u;
        const uint32_t len2 = (len1 - 1u) / 2u + 1u;
        const uint32_t T3 = (T2 - 1u) / 2u + 1u;
        const uint32_t len3 = (len2 - 1u) / 2u + 1u;

        const uint32_t F0 = static_cast<uint32_t>(cfg_.num_mel_bins);
        const uint32_t F1 = F0 / 2u;
        const uint32_t F2 = F1 / 2u;
        const uint32_t F3 = F2 / 2u;
        const uint32_t sub_c = static_cast<uint32_t>(cfg_.sub_channels);
        const uint32_t H_enc = static_cast<uint32_t>(cfg_.enc_hidden);
        const uint32_t I_enc = static_cast<uint32_t>(cfg_.enc_inter);
        const uint32_t H_enc_heads = static_cast<uint32_t>(cfg_.enc_heads);
        const uint32_t D_enc = static_cast<uint32_t>(cfg_.enc_head_dim);
        const uint32_t H_dec_ckv = static_cast<uint32_t>(cfg_.dec_cross_kv_heads);
        const uint32_t D_dec = static_cast<uint32_t>(cfg_.dec_head_dim);

        const uint32_t dec_cap = static_cast<uint32_t>(prompt.size()) + static_cast<uint32_t>(budget) + 8u;
        ensure_workspace(T0, T1, T2, T3, dec_cap);

        // Copy mel spectrogram & prompt token IDs into shared buffers
        std::memcpy([mel_buf_ contents], mel.data(), mel.size() * sizeof(float));
        std::memcpy([dec_ids_buf_ contents], prompt.data(), prompt.size() * sizeof(int32_t));

        // 2. Single command buffer: Subsampler + 24/48 Conformer Layers + Bridge + Cross-KV + 6-tok Prompt Prefill
        const auto t_enc0 = std::chrono::steady_clock::now();
        {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Subsampler Conv2d stack
            auto run_conv2d_s2 = [&](const Conv2dWeight& cw,
                                     id<MTLBuffer> x_buf, id<MTLBuffer> y_buf,
                                     uint32_t ti, uint32_t fi, uint32_t ci,
                                     uint32_t to, uint32_t fo, uint32_t co,
                                     uint32_t valid_o, bool is_dw, bool silu) {
                CohereConv2dS2Params p{ti, fi, ci, to, fo, co, valid_o, is_dw ? 1u : 0u, silu ? 1u : 0u, cw.w_dtype};
                [enc setComputePipelineState:pso_conv2d_s2_];
                [enc setBuffer:x_buf offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)cw.w.buffer offset:cw.w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)cw.bias.buffer offset:cw.bias.offset atIndex:2];
                [enc setBuffer:y_buf offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(co, fo, to)
               threadsPerThreadgroup:MTLSizeMake(32u, 4u, 2u)];
            };
            auto run_conv2d_pw1 = [&](const Conv2dWeight& cw,
                                      id<MTLBuffer> x_buf, id<MTLBuffer> y_buf,
                                      uint32_t t, uint32_t f, uint32_t ci, uint32_t co,
                                      uint32_t valid_l, bool silu) {
                CohereConv2dPwParams p{t, f, ci, co, valid_l, silu ? 1u : 0u, cw.w_dtype};
                [enc setComputePipelineState:pso_conv2d_pw1_];
                [enc setBuffer:x_buf offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)cw.w.buffer offset:cw.w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)cw.bias.buffer offset:cw.bias.offset atIndex:2];
                [enc setBuffer:y_buf offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(co, f, t)
               threadsPerThreadgroup:MTLSizeMake(32u, 4u, 2u)];
            };

            run_conv2d_s2(sub_conv0_, mel_buf_, sub_a_buf_, T0, F0, 1u, T1, F1, sub_c, len1, false, true);
            run_conv2d_s2(sub_conv2_, sub_a_buf_, sub_b_buf_, T1, F1, sub_c, T2, F2, sub_c, len2, true, false);
            run_conv2d_pw1(sub_conv3_, sub_b_buf_, sub_a_buf_, T2, F2, sub_c, sub_c, len2, true);
            run_conv2d_s2(sub_conv5_, sub_a_buf_, sub_b_buf_, T2, F2, sub_c, T3, F3, sub_c, len3, true, false);
            run_conv2d_pw1(sub_conv6_, sub_b_buf_, sub_a_buf_, T3, F3, sub_c, sub_c, len3, true);

            {
                CohereFlattenParams fp{T3, F3, sub_c};
                [enc setComputePipelineState:pso_flatten_];
                [enc setBuffer:sub_a_buf_ offset:0 atIndex:0];
                [enc setBuffer:sub_flat_buf_ offset:0 atIndex:1];
                [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(F3, sub_c, T3)
               threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }

            enc_linear(enc, sub_linear_, sub_flat_buf_, 0u, enc_x_buf_, 0u, T3, 0.0f);

            // Conformer encoder layers
            for (const auto& lw : enc_layers_) {
                // FFN1 (0.5x residual)
                enc_rmsnorm(enc, enc_x_buf_, 0u, lw.norm_ff1, enc_norm_buf_, 0u, T3, H_enc, cfg_.enc_rms_eps);
                enc_linear(enc, lw.ff1_gate, enc_norm_buf_, 0u, enc_gate_buf_, 0u, T3, 0.0f);
                enc_linear(enc, lw.ff1_up, enc_norm_buf_, 0u, enc_up_buf_, 0u, T3, 0.0f);
                enc_silu_mul(enc, enc_gate_buf_, enc_up_buf_, enc_gate_buf_, T3 * I_enc);
                enc_linear(enc, lw.ff1_down, enc_gate_buf_, 0u, enc_x_buf_, 0u, T3, cfg_.enc_ff_scale);

                // Bidirectional Self-Attention with QK-RMSNorm + RoPE
                enc_rmsnorm(enc, enc_x_buf_, 0u, lw.norm_self_att, enc_norm_buf_, 0u, T3, H_enc, cfg_.enc_rms_eps);
                enc_linear(enc, lw.q_proj, enc_norm_buf_, 0u, enc_q_buf_, 0u, T3, 0.0f);
                enc_linear(enc, lw.k_proj, enc_norm_buf_, 0u, enc_k_buf_, 0u, T3, 0.0f);
                enc_linear(enc, lw.v_proj, enc_norm_buf_, 0u, enc_v_buf_, 0u, T3, 0.0f);
                enc_qknorm_rope(enc, enc_q_buf_, lw.q_norm, enc_q_buf_,
                                T3, H_enc_heads, D_enc, /*apply_rope=*/true, 0u, 0u,
                                cfg_.enc_rms_eps, cfg_.enc_rope_theta);
                enc_qknorm_rope(enc, enc_k_buf_, lw.k_norm, enc_k_buf_,
                                T3, H_enc_heads, D_enc, /*apply_rope=*/true, 0u, 0u,
                                cfg_.enc_rms_eps, cfg_.enc_rope_theta);
                enc_sdpa(enc, enc_q_buf_, enc_k_buf_, enc_v_buf_, enc_attn_buf_,
                         T3, len3, len3, H_enc_heads, H_enc_heads, D_enc, /*is_causal=*/false, 0u);
                enc_linear(enc, lw.o_proj, enc_attn_buf_, 0u, enc_x_buf_, 0u, T3, 1.0f);

                // Conformer Convolution Module: PW1 -> GLU+mask -> DWConv1d+BN+SiLU -> PW2
                enc_rmsnorm(enc, enc_x_buf_, 0u, lw.norm_conv, enc_norm_buf_, 0u, T3, H_enc, cfg_.enc_rms_eps);
                enc_linear(enc, lw.conv_pw1, enc_norm_buf_, 0u, enc_conv_pw1_buf_, 0u, T3, 0.0f);
                {
                    CohereConvGluParams gp{T3, H_enc, len3};
                    [enc setComputePipelineState:pso_conv_glu_];
                    [enc setBuffer:enc_conv_pw1_buf_ offset:0 atIndex:0];
                    [enc setBuffer:enc_conv_glu_buf_ offset:0 atIndex:1];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(H_enc, T3, 1u)
                   threadsPerThreadgroup:MTLSizeMake(64u, 4u, 1u)];
                }
                {
                    CohereDwConv1dParams dp{T3, H_enc, static_cast<uint32_t>(cfg_.enc_conv_kernel), lw.conv_dw_dtype};
                    [enc setComputePipelineState:pso_dw_conv1d_];
                    [enc setBuffer:enc_conv_glu_buf_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)lw.conv_dw_w.buffer offset:lw.conv_dw_w.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)lw.conv_dw_b.buffer offset:lw.conv_dw_b.offset atIndex:2];
                    [enc setBuffer:lw.bn_scale offset:0 atIndex:3];
                    [enc setBuffer:lw.bn_shift offset:0 atIndex:4];
                    [enc setBuffer:enc_conv_dw_buf_ offset:0 atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(H_enc, T3, 1u)
                   threadsPerThreadgroup:MTLSizeMake(64u, 4u, 1u)];
                }
                enc_linear(enc, lw.conv_pw2, enc_conv_dw_buf_, 0u, enc_x_buf_, 0u, T3, 1.0f);

                // FFN2 (0.5x residual)
                enc_rmsnorm(enc, enc_x_buf_, 0u, lw.norm_ff2, enc_norm_buf_, 0u, T3, H_enc, cfg_.enc_rms_eps);
                enc_linear(enc, lw.ff2_gate, enc_norm_buf_, 0u, enc_gate_buf_, 0u, T3, 0.0f);
                enc_linear(enc, lw.ff2_up, enc_norm_buf_, 0u, enc_up_buf_, 0u, T3, 0.0f);
                enc_silu_mul(enc, enc_gate_buf_, enc_up_buf_, enc_gate_buf_, T3 * I_enc);
                enc_linear(enc, lw.ff2_down, enc_gate_buf_, 0u, enc_x_buf_, 0u, T3, cfg_.enc_ff_scale);
            }

            // Encoder out_norm -> Decoder bridge projection -> Precompute cross-KV once for all decoder layers
            enc_rmsnorm(enc, enc_x_buf_, 0u, enc_out_norm_, enc_norm_buf_, 0u, T3, H_enc, cfg_.enc_rms_eps);
            enc_linear(enc, dec_proj_, enc_norm_buf_, 0u, dec_mem_buf_, 0u, T3, 0.0f);
            for (size_t l = 0; l < dec_layers_.size(); ++l) {
                const auto& dl = dec_layers_[l];
                enc_linear(enc, dl.cross_k, dec_mem_buf_, 0u, cross_k_bufs_[l], 0u, T3, 0.0f);
                enc_qknorm_rope(enc, cross_k_bufs_[l], dl.cross_k_norm, cross_k_bufs_[l],
                                T3, H_dec_ckv, D_dec, /*apply_rope=*/false, 0u, 0u,
                                cfg_.dec_rms_eps, cfg_.dec_rope_theta);
                enc_linear(enc, dl.cross_v, dec_mem_buf_, 0u, cross_v_bufs_[l], 0u, T3, 0.0f);
            }

            // Prompt prefill (6 tokens) + first predicted token argmax
            encode_decoder_forward(enc, static_cast<uint32_t>(prompt.size()), 0u, len3);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "cohere_asr_encode_prefill");
        }
        out_enc_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_enc0).count();

        // 3. Autoregressive greedy decode loop
        const auto t_dec0 = std::chrono::steady_clock::now();
        std::vector<int> generated;
        generated.reserve(64u);

        int tok = static_cast<int>(*reinterpret_cast<const uint32_t*>([dec_argmax_buf_ contents]));
        uint32_t pos = static_cast<uint32_t>(prompt.size());
        int repeat_run = 0;
        int prev_tok = -1;

        for (int step = 0; step < budget; ++step) {
            if (tok == cfg_.eos_token_id) break;
            if (nospeech_token_id_ >= 0 && tok == nospeech_token_id_) break;
            generated.push_back(tok);
            if (tok == prev_tok) {
                if (++repeat_run >= 12) break;
            } else {
                prev_tok = tok;
                repeat_run = 1;
            }
            if (step + 1 >= budget) break;

            *reinterpret_cast<int32_t*>([dec_ids_buf_ contents]) = tok;
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_decoder_forward(enc, 1u, pos, len3);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "cohere_asr_decode_step");

            tok = static_cast<int>(*reinterpret_cast<const uint32_t*>([dec_argmax_buf_ contents]));
            pos += 1u;
        }
        out_dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_dec0).count();
        out_tokens = static_cast<int>(generated.size());
        return decode_tokens(generated);
    }

    static std::string normalize_language(const std::string& raw) {
        std::string s = raw;
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s.empty() || s == "auto" || s == "unklang") return "auto";
        // Strip BCP-47 region suffix (e.g. "en-us" -> "en")
        const size_t dash = s.find_first_of("-_");
        if (dash != std::string::npos) s = s.substr(0, dash);
        static const std::unordered_set<std::string> kSupported = {
            "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"
        };
        if (kSupported.count(s)) return s;
        return "auto";
    }

    std::vector<int> build_prompt_tokens(const std::string& language, const std::string& mode) const {
        auto lookup = [&](const std::string& tok) -> int {
            auto it = token_to_id_.find(tok);
            if (it == token_to_id_.end()) {
                throw std::runtime_error("CohereAsrV2: tokenizer missing required prompt token '" + tok + "'");
            }
            return it->second;
        };
        const std::string lang_tok = (language == "auto") ? "unklang" : language;
        return {
            cfg_.decoder_start_token_id,
            lookup("<|startofcontext|>"),
            lookup("<|startoftranscript|>"),
            lookup("<|pnc|>"),
            lookup("<|" + mode + "|>"),
            lookup("<|" + lang_tok + "|>")
        };
    }

    std::string decode_tokens(const std::vector<int>& tokens) const {
        // Exact tokenizer.json decoder pipeline:
        //   Replace("▁" -> " ") -> ByteFallback (<0xHH>) -> Fuse -> Strip(leading 1 space) + trim.
        std::string out;
        out.reserve(tokens.size() * 6u);
        for (int id : tokens) {
            if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) continue;
            if (is_special_[static_cast<size_t>(id)]) continue;
            const std::string& piece = id_to_piece_[static_cast<size_t>(id)];
            if (piece.size() == 6u && piece[0] == '<' && piece[1] == '0' &&
                piece[2] == 'x' && piece[5] == '>') {
                const int hi = parse_hex_nibble(piece[3]);
                const int lo = parse_hex_nibble(piece[4]);
                if (hi >= 0 && lo >= 0) {
                    out.push_back(static_cast<char>((hi << 4) | lo));
                    continue;
                }
            }
            out += replace_all(piece, "\xE2\x96\x81", " ");
        }
        if (!out.empty() && out.front() == ' ') {
            out.erase(out.begin());
        }
        return trim_string(out);
    }

    MetalContext& ctx_;
    std::string model_dir_;
    std::string model_id_;
    std::string arch_;
    double load_ms_ = 0.0;
    std::mutex run_mtx_;

    CohereAudioConfig audio_cfg_;
    CohereModelConfig cfg_;
    SafetensorsStore store_;

    // Tokenizer tables
    std::vector<std::string> id_to_piece_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, int> token_to_id_;
    int nospeech_token_id_ = -1;

    // Audio frontend tables
    std::vector<float> stft_window_;
    std::vector<float> mel_fb_;
    FFTSetup fft_setup_ = nullptr;
    vDSP_Length fft_log2n_ = 9;

    // Model weights
    Conv2dWeight sub_conv0_, sub_conv2_, sub_conv3_, sub_conv5_, sub_conv6_;
    LinearWeight sub_linear_;
    std::vector<EncoderLayerWeights> enc_layers_;
    TensorView enc_out_norm_;

    LinearWeight dec_embed_;
    LinearWeight dec_proj_;
    LinearWeight dec_lm_head_;
    TensorView dec_norm_;
    std::vector<DecoderLayerWeights> dec_layers_;

    // Metal compute pipelines
    id<MTLComputePipelineState> pso_conv2d_s2_  = nil;
    id<MTLComputePipelineState> pso_conv2d_pw1_ = nil;
    id<MTLComputePipelineState> pso_flatten_    = nil;
    id<MTLComputePipelineState> pso_gemv_       = nil;
    id<MTLComputePipelineState> pso_gemm_       = nil;
    id<MTLComputePipelineState> pso_rmsnorm_    = nil;
    id<MTLComputePipelineState> pso_silu_mul_   = nil;
    id<MTLComputePipelineState> pso_qk_rope_    = nil;
    id<MTLComputePipelineState> pso_sdpa_       = nil;
    id<MTLComputePipelineState> pso_conv_glu_   = nil;
    id<MTLComputePipelineState> pso_dw_conv1d_  = nil;
    id<MTLComputePipelineState> pso_embed_      = nil;
    id<MTLComputePipelineState> pso_argmax_     = nil;

    // Reusable Metal workspace buffers (grow on demand)
    id<MTLBuffer> dummy_buf_        = nil;
    id<MTLBuffer> mel_buf_          = nil;
    id<MTLBuffer> sub_a_buf_        = nil;
    id<MTLBuffer> sub_b_buf_        = nil;
    id<MTLBuffer> sub_flat_buf_     = nil;
    id<MTLBuffer> enc_x_buf_        = nil;
    id<MTLBuffer> enc_norm_buf_     = nil;
    id<MTLBuffer> enc_gate_buf_     = nil;
    id<MTLBuffer> enc_up_buf_       = nil;
    id<MTLBuffer> enc_q_buf_        = nil;
    id<MTLBuffer> enc_k_buf_        = nil;
    id<MTLBuffer> enc_v_buf_        = nil;
    id<MTLBuffer> enc_attn_buf_     = nil;
    id<MTLBuffer> enc_conv_pw1_buf_ = nil;
    id<MTLBuffer> enc_conv_glu_buf_ = nil;
    id<MTLBuffer> enc_conv_dw_buf_  = nil;

    id<MTLBuffer> dec_mem_buf_      = nil;
    id<MTLBuffer> dec_x_buf_        = nil;
    id<MTLBuffer> dec_norm_buf_     = nil;
    id<MTLBuffer> dec_q_buf_        = nil;
    id<MTLBuffer> dec_k_tmp_buf_    = nil;
    id<MTLBuffer> dec_attn_buf_     = nil;
    id<MTLBuffer> dec_gate_buf_     = nil;
    id<MTLBuffer> dec_up_buf_       = nil;
    id<MTLBuffer> dec_logits_buf_   = nil;
    id<MTLBuffer> dec_ids_buf_      = nil;
    id<MTLBuffer> dec_argmax_buf_   = nil;

    std::vector<id<MTLBuffer>> cross_k_bufs_;
    std::vector<id<MTLBuffer>> cross_v_bufs_;
    std::vector<id<MTLBuffer>> self_k_bufs_;
    std::vector<id<MTLBuffer>> self_v_bufs_;
};

} // namespace

std::unique_ptr<SttEngine> load_cohere_asr_v2(MetalContext& ctx, const std::string& model_dir) {
    return std::make_unique<CohereAsrV2Engine>(ctx, model_dir);
}

} // namespace mi
