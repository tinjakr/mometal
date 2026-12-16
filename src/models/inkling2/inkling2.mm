#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "inkling2.hpp"
#include "metal_bind.hpp"
#include "mometal_abi.h"
#include "json.hpp"
#include "memory_governor.hpp"
#include "prefix_cache.hpp"
#include "spec_runner.hpp"
#include "state_bank.hpp"
#include "state_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unistd.h>

namespace mi {

namespace {

struct InkEmbedParams { uint32_t M, D; float eps; uint32_t V; };
struct AttnResParams {
    uint32_t M, D, n_closed, use_partial, n_q, closed_stride;
    float eps, scale;
};
struct CtrlParams { uint32_t M, D, R; float eps; };
struct SconvParams { uint32_t M, C, H, has_add; float inv_div; uint32_t save_tape; };
struct InkAttnParams {
    uint32_t M, Hq, Hkv, D, d_rel, rel_extent, window, pos, kv_len, kv_cap;
    float qk_clip, rel_clip, log_alpha, log_floor, eps, scale;
    uint32_t num_splits;
};
struct RouterParams { uint32_t M, D, E, K; float route_scale; };
struct ActQuantParams { uint32_t rows, width; };
struct MoeNvfp4Params { uint32_t M, D, I, K_top; float gate_cap, up_cap; uint32_t use_act_quant; };
struct MoeGroupParams { uint32_t total_slots, E; };
struct SoftcapParams { uint32_t N; float cap; };
struct MtpMixParams { uint32_t M_out, D, row_offset; float eps, b0, b1, b2, b3; };
struct MtpAttnParams {
    uint32_t M, Hq, Hkv, D, pos, ctx_len, kv_cap, window;
    float eps, rope_theta, scale;
};
struct MtpAddNormParams { uint32_t M, D, has_res, write_sum; float eps; };
struct MarkovPrepParams { uint32_t rank, D, step, prev_idx, V, block_size; };

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void validate_tensor(const TensorView& tv, const std::string& name, DType expected_dtype,
                     size_t expected_elems, bool min_elems_only = false) {
    if (!tv.valid()) {
        throw std::runtime_error("Inkling2Model: invalid tensor " + name);
    }
    if (tv.dtype != expected_dtype) {
        throw std::runtime_error("Inkling2Model: unexpected dtype for " + name);
    }
    const size_t elem_sz = dtype_size(expected_dtype);
    const size_t need_bytes = expected_elems * elem_sz;
    if (min_elems_only ? (tv.nbytes < need_bytes) : (tv.nbytes != need_bytes)) {
        throw std::runtime_error("Inkling2Model: size mismatch for " + name +
                                 " (got " + std::to_string(tv.nbytes) + " bytes, expected " +
                                 (min_elems_only ? ">= " : "") + std::to_string(need_bytes) + ")");
    }
}

void validate_tensor_bytes(const TensorView& tv, const std::string& name,
                           DType dt1, DType dt2, size_t expected_bytes) {
    if (!tv.valid() || (tv.dtype != dt1 && tv.dtype != dt2) || tv.nbytes != expected_bytes) {
        throw std::runtime_error("Inkling2Model: invalid dtype/size for " + name +
                                 " (got " + std::to_string(tv.nbytes) + " bytes, expected " +
                                 std::to_string(expected_bytes) + ")");
    }
}

} // namespace

Inkling2Model::LinearWeight Inkling2Model::load_linear(
    const std::string& full_key, const std::unordered_map<std::string, int>& quant_bits,
    uint32_t expected_out, uint32_t expected_in, bool min_out_only
) {
    LinearWeight lw;
    lw.w = store_.get(full_key);
    if (!lw.w.valid() || lw.w.shape.size() != 2 || lw.w.shape[0] <= 0 || lw.w.shape[1] <= 0) {
        throw std::runtime_error("Inkling2Model: expected non-empty 2D weight tensor for " + full_key);
    }
    auto it = quant_bits.find(full_key);
    if (it != quant_bits.end() && store_.has(full_key + ".mtplx_scales")) {
        lw.s = store_.get(full_key + ".mtplx_scales");
        lw.b = store_.get(full_key + ".mtplx_biases");
        if (lw.w.dtype != DType::U32 || lw.s.dtype != DType::BF16 || lw.b.dtype != DType::BF16) {
            throw std::runtime_error("Inkling2Model: invalid quantized weight/scale/bias dtype for " + full_key);
        }
        if (lw.s.shape.size() != 2 || lw.b.shape.size() != 2 ||
            lw.s.shape != lw.b.shape || lw.s.shape[0] != lw.w.shape[0]) {
            throw std::runtime_error("Inkling2Model: scale/bias shape mismatch for " + full_key);
        }
        lw.out_dim = static_cast<uint32_t>(lw.w.shape[0]);
        if (it->second == 8) {
            lw.kind = LinKind::Q8_G64;
            lw.in_dim = static_cast<uint32_t>(lw.w.shape[1] * 4);
        } else if (it->second == 4) {
            lw.kind = LinKind::Q4_G64;
            lw.in_dim = static_cast<uint32_t>(lw.w.shape[1] * 8);
        } else {
            throw std::runtime_error("Unsupported mtplx bit width for " + full_key);
        }
        if (lw.in_dim == 0u || (lw.in_dim % 64u) != 0u ||
            lw.s.shape[1] != static_cast<int64_t>(lw.in_dim / 64u)) {
            throw std::runtime_error("Inkling2Model: quantized group-64 dimension mismatch for " + full_key);
        }
    } else {
        if (lw.w.dtype != DType::BF16) {
            throw std::runtime_error("Inkling2Model: expected BF16 dtype for unquantized weight " + full_key);
        }
        lw.kind = LinKind::BF16;
        lw.out_dim = static_cast<uint32_t>(lw.w.shape[0]);
        lw.in_dim  = static_cast<uint32_t>(lw.w.shape[1]);
    }
    if (expected_out > 0u && (min_out_only ? (lw.out_dim < expected_out) : (lw.out_dim != expected_out))) {
        throw std::runtime_error("Inkling2Model: out_dim mismatch for " + full_key +
                                 " (got " + std::to_string(lw.out_dim) + ", expected " +
                                 (min_out_only ? ">= " : "") + std::to_string(expected_out) + ")");
    }
    if (expected_in > 0u && lw.in_dim != expected_in) {
        throw std::runtime_error("Inkling2Model: in_dim mismatch for " + full_key +
                                 " (got " + std::to_string(lw.in_dim) + ", expected " +
                                 std::to_string(expected_in) + ")");
    }
    return lw;
}

Inkling2Model::Inkling2Model(
    MetalContext& ctx, const std::string& model_dir, int max_seq_len,
    bool exact_nvfp4_act, const std::string& mtp_dir, int mtp_depth
)
    : ctx_(ctx), max_seq_len_(max_seq_len), exact_nvfp4_act_(exact_nvfp4_act),
      mtp_depth_(std::clamp(mtp_depth, 1, 3)) {
    mi::validate_max_seq_len(max_seq_len_, "inkling2");
    if (!ctx_.supports_register_direct_lane()) {
        throw std::runtime_error(
            "inkling2: refusing to run because GPU simdgroup lane-layout probe did not pass (" +
            ctx_.lane_probe().detail + ")");
    }
    auto t0 = std::chrono::steady_clock::now();

#ifdef MOMETAL_SHADER_DIR
    std::string shader_dir = MOMETAL_SHADER_DIR;
#else
    std::string shader_dir = "shaders";
#endif
    ctx_.load_shader_file("common", shader_dir + "/common.metal");
    ctx_.load_shader_file("inkling2", shader_dir + "/inkling2.metal");

    pso_qmm_bf16_            = ctx_.pipeline("inkling2", "inkling_qmm_bf16_f32");
    pso_qmm_bf16_b4_         = ctx_.pipeline("inkling2", "inkling_qmm_bf16_m8");
    pso_qmm_bf16_tiled_      = ctx_.pipeline("inkling2", "inkling_qmm_bf16_tiled");
    pso_rmsnorm_             = ctx_.pipeline("inkling2", "inkling_rmsnorm_f32_bf16w");
    pso_swiglu_              = ctx_.pipeline_u32_constants("common", "swiglu_f32_unified", "f32", {}, {{3u, false}});
    pso_copy_                = ctx_.pipeline("common", "vec_copy_f32");
    pso_argmax1_             = ctx_.pipeline("common", "argmax_stage1");
    pso_argmax2_             = ctx_.pipeline("common", "argmax_stage2");

    pso_ink_embed_           = ctx_.pipeline("inkling2", "inkling_embed_bf16_norm");
    pso_ink_attn_res_        = ctx_.pipeline_u32_constants("inkling2", "inkling_attn_res_unified", "plain", {}, {{0u, false}});
    pso_ink_attn_res_norm1_  = ctx_.pipeline_u32_constants("inkling2", "inkling_attn_res_unified", "norm1", {}, {{0u, true}});
    pso_ink_ctrl_fused_      = ctx_.pipeline("inkling2", "inkling_controller_norm_fused");
    pso_ink_sconv_st_        = ctx_.pipeline_u32_constants("inkling2", "inkling_sconv_unified", "st", {}, {{1u, false}});
    pso_ink_sconv_dy_        = ctx_.pipeline_u32_constants("inkling2", "inkling_sconv_unified", "dy", {}, {{1u, true}});
    pso_ink_q_rel_prep_      = ctx_.pipeline("inkling2", "inkling_q_rel_prep");
    pso_ink_kv_prep_         = ctx_.pipeline("inkling2", "inkling_kv_prep_write");
    pso_ink_rel_prof_        = ctx_.pipeline("inkling2", "inkling_rel_profiles");
    pso_ink_attn_            = ctx_.pipeline("inkling2", "inkling_rel_sink_attn_gated");
    pso_ink_router_sel_      = ctx_.pipeline("inkling2", "inkling_router_topk_select");
    pso_ink_act_q_           = ctx_.pipeline_u32_constants("inkling2", "inkling_quant_act_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_mxfp8_act_q_     = ctx_.pipeline_u32_constants("inkling2", "inkling_quant_act_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_w13_         = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_swiglu_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_w2_          = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_combine_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_mxfp8_w13_   = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_swiglu_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_mxfp8_w2_    = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_combine_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_sort_        = ctx_.pipeline("inkling2", "inkling_moe_group_sort");
    pso_ink_moe_w13_grp_     = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_grouped_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_w2_grp_      = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_grouped_unified", "nvfp4", {}, {{2u, false}});
    pso_ink_moe_mxfp8_w13_grp_ = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w13_grouped_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_mxfp8_w2_grp_  = ctx_.pipeline_u32_constants("inkling2", "inkling_moe_w2_grouped_unified", "mxfp8", {}, {{2u, true}});
    pso_ink_moe_reduce_      = ctx_.pipeline("inkling2", "inkling_moe_reduce_slots");
    pso_ink_softcap_         = ctx_.pipeline("inkling2", "inkling_logit_softcap");

    pso_mtp_mix_norm_        = ctx_.pipeline("inkling2", "inkling_mtp_mix_norm");
    pso_mtp_k_rope_          = ctx_.pipeline("inkling2", "inkling_mtp_k_rope_write");
    pso_mtp_qkv_prep_        = ctx_.pipeline("inkling2", "inkling_mtp_qkv_rope_prep");
    pso_mtp_attn_            = ctx_.pipeline("inkling2", "inkling_mtp_attn");
    pso_mtp_add_norm_        = ctx_.pipeline("inkling2", "inkling_mtp_add_norm");
    pso_mtp_fill_masks_      = ctx_.pipeline("inkling2", "inkling_mtp_fill_masks");
    pso_mtp_markov_prep_     = ctx_.pipeline("inkling2", "inkling_mtp_markov_prep");
    pso_mtp_markov_gate_     = ctx_.pipeline("inkling2", "inkling_mtp_markov_gate");
    pso_mtp_add_h_bias_      = ctx_.pipeline("inkling2", "inkling_mtp_add_h_bias");

    Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;

    hidden_size_         = static_cast<int>(tc["hidden_size"].as_int(2304));
    num_layers_          = static_cast<int>(tc["num_hidden_layers"].as_int(24));
    vocab_size_          = static_cast<int>(tc["vocab_size"].as_int(201024));
    unpadded_vocab_size_ = static_cast<int>(tc["unpadded_vocab_size"].as_int(200058));
    num_heads_           = static_cast<int>(tc["num_attention_heads"].as_int(24));
    num_kv_heads_        = static_cast<int>(tc["num_key_value_heads"].as_int(8));
    head_dim_            = static_cast<int>(tc["head_dim"].as_int(128));
    d_rel_               = static_cast<int>(tc["d_rel"].as_int(16));
    rel_extent_          = static_cast<int>(tc["rel_extent"].as_int(1024));
    sliding_window_      = static_cast<int>(tc["sliding_window_size"].as_int(1024));
    attn_res_block_      = static_cast<int>(tc["n_layers_per_attn_res_block"].as_int(6));
    num_experts_         = static_cast<int>(tc["n_routed_experts"].as_int(128));
    top_k_               = static_cast<int>(tc["num_experts_per_tok"].as_int(8));
    moe_inter_           = static_cast<int>(tc["intermediate_size"].as_int(1152));
    route_scale_         = static_cast<float>(tc["route_scale"].as_double(8.0));
    gate_softcap_        = static_cast<float>(tc["mlp_gate_softcap"].as_double(4.0));
    up_softcap_          = static_cast<float>(tc["mlp_up_softcap"].as_double(25.0));
    logit_softcap_       = static_cast<float>(tc["final_logit_softcapping"].as_double(30.0));
    qk_clip_             = static_cast<float>(tc["qk_l2_clip_threshold"].as_double(22.627416997969522));
    rel_clip_            = static_cast<float>(tc["rel_l2_clip_threshold"].as_double(8.0));
    log_alpha_           = static_cast<float>(tc["log_scaling_alpha"].as_double(0.1));
    log_floor_           = static_cast<float>(tc["log_scaling_n_floor"].as_double(8192.0));
    rms_eps_             = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));

    const Json& lc = tc["loop_config"];
    core_start_ = static_cast<int>(lc["core_start"].as_int(6));
    core_end_   = static_cast<int>(lc["core_end"].as_int(18));
    num_passes_ = static_cast<int>(lc["num_passes"].as_int(3));
    gate_rank_  = static_cast<int>(lc["gate_rank"].as_int(64));

    // Check the hyperparameters against the fixed threadgroup and scratch buffer sizes of the kernels.
    if (hidden_size_ <= 0 || hidden_size_ > 2304 || (hidden_size_ % 32) != 0) {
        throw std::runtime_error("Inkling2Model: unsupported hidden_size " + std::to_string(hidden_size_) +
                                 " (expected multiple of 32 in 1..2304)");
    }
    if (num_layers_ <= 0) {
        throw std::runtime_error("Inkling2Model: num_hidden_layers must be > 0");
    }
    if (vocab_size_ <= 0 || unpadded_vocab_size_ <= 0 || unpadded_vocab_size_ > vocab_size_) {
        throw std::runtime_error("Inkling2Model: invalid vocab_size / unpadded_vocab_size");
    }
    if (num_heads_ <= 0 || num_kv_heads_ <= 0 || (num_heads_ % num_kv_heads_) != 0) {
        throw std::runtime_error("Inkling2Model: invalid attention head counts");
    }
    if (head_dim_ != 128) {
        throw std::runtime_error("Inkling2Model: unsupported head_dim " + std::to_string(head_dim_) + " (expected 128)");
    }
    if (d_rel_ != 16) {
        throw std::runtime_error("Inkling2Model: unsupported d_rel " + std::to_string(d_rel_) + " (expected 16)");
    }
    if (rel_extent_ <= 0 || sliding_window_ <= 0) {
        throw std::runtime_error("Inkling2Model: rel_extent and sliding_window_size must be > 0");
    }
    if (attn_res_block_ <= 0) {
        throw std::runtime_error("Inkling2Model: n_layers_per_attn_res_block must be > 0");
    }
    if (num_experts_ <= 0 || num_experts_ > 128) {
        throw std::runtime_error("Inkling2Model: n_routed_experts out of supported range 1..128");
    }
    if (top_k_ <= 0 || top_k_ > 8 || top_k_ > num_experts_) {
        throw std::runtime_error("Inkling2Model: num_experts_per_tok out of supported range 1..8");
    }
    if (moe_inter_ <= 0 || (moe_inter_ % 32) != 0) {
        throw std::runtime_error("Inkling2Model: intermediate_size must be a positive multiple of 32 (got " +
                                 std::to_string(moe_inter_) + ")");
    }
    if (core_start_ < 0 || core_end_ < core_start_ || core_end_ > num_layers_ || num_passes_ < 1) {
        throw std::runtime_error("Inkling2Model: invalid loop_config core_start/core_end/num_passes");
    }
    if (gate_rank_ <= 0 || gate_rank_ > 64 || (gate_rank_ % 4) != 0) {
        throw std::runtime_error("Inkling2Model: gate_rank must be a multiple of 4 in 1..64 (got " +
                                 std::to_string(gate_rank_) + ")");
    }
    {
        int entry_bnd = 0, core_bnd = 0, post_bnd = 0;
        for (int i = 0; i < core_start_; ++i) if ((i % attn_res_block_) == 0) ++entry_bnd;
        for (int i = core_start_; i < core_end_; ++i) if ((i % attn_res_block_) == 0) ++core_bnd;
        for (int i = core_end_; i < num_layers_; ++i) if ((i % attn_res_block_) == 0) ++post_bnd;
        if (entry_bnd > 4 || (entry_bnd + core_bnd + post_bnd) > 6 || std::max(1, core_bnd) > 4) {
            throw std::runtime_error("Inkling2Model: AttnRes boundary count exceeds scratch buffer capacity");
        }
    }

    std::set<int> local_ids;
    for (const auto& lid : tc["local_layer_ids"].as_array()) {
        local_ids.insert(static_cast<int>(lid.as_int()));
    }

    // Optional per-tensor quantization bits from mtplx_inkling_precision.
    std::unordered_map<std::string, int> quant_bits;
    bool has_q8 = false;
    if (cfg.contains("mtplx_inkling_precision") && cfg["mtplx_inkling_precision"].is_object()) {
        for (const auto& [k, v] : cfg["mtplx_inkling_precision"].as_object()) {
            int b = static_cast<int>(v["bits"].as_int(8));
            quant_bits[k] = b;
            if (b == 8) has_q8 = true;
        }
    }

    // Map the weights, skipping the vision tower. The inkling2.metal BF16/NVFP4/MXFP8 kernels and the
    // common.metal Q4 kernels load through packed_uchar2/packed_uchar4, so unaligned tensors are used in place.
    // The qmm_q8_g64_* kernels take typed uint*/ushort* pointers, so a model with Q8 tensors keeps aligned copies.
    store_.load_dir(ctx_.device(), model_dir, {"model.visual."},
                    /*prefetch_now=*/true, /*allow_unaligned_q4=*/!has_q8,
                    /*allow_unaligned_bf16=*/!has_q8);

    const std::string pfx = "model.llm.";
    const uint32_t D_u     = static_cast<uint32_t>(hidden_size_);
    const uint32_t q_dim_u = static_cast<uint32_t>(num_heads_ * head_dim_);
    const uint32_t kv_dim_u = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
    const uint32_t r_dim_u = static_cast<uint32_t>(num_heads_ * d_rel_);
    const size_t   D_sz_v  = static_cast<size_t>(hidden_size_);
    const size_t   E_sz    = static_cast<size_t>(num_experts_);
    const size_t   I_sz    = static_cast<size_t>(moe_inter_);

    embed_        = load_linear(pfx + "embed.weight", quant_bits,
                                static_cast<uint32_t>(vocab_size_), D_u, /*min_out_only=*/true);
    if (embed_.kind != LinKind::BF16 && embed_.kind != LinKind::Q4_G64) {
        throw std::runtime_error("Inkling2Model: unsupported embed.weight quantization (expected BF16 or Q4_G64)");
    }
    embed_norm_   = store_.get(pfx + "embed_norm.weight");
    final_norm_   = store_.get(pfx + "norm.weight");
    output_query_ = store_.get(pfx + "attn_res.output_query");
    unembed_      = load_linear(pfx + "unembed.weight", quant_bits,
                                static_cast<uint32_t>(unpadded_vocab_size_), D_u, /*min_out_only=*/true);
    validate_tensor(embed_norm_,   pfx + "embed_norm.weight",    DType::BF16, D_sz_v);
    validate_tensor(final_norm_,   pfx + "norm.weight",          DType::BF16, D_sz_v);
    validate_tensor(output_query_, pfx + "attn_res.output_query", DType::F32, D_sz_v);

    // Assemble the cross-pass message queries [core_size, 4, D] from main [core_size*2, D] and kv [core_size*2, D].
    int core_size = core_end_ - core_start_;
    if (core_size > 0) {
        const TensorView& mq_main = store_.get(pfx + "middle_cycle_cross_pass_queries");
        const TensorView& mq_kv   = store_.get(pfx + "middle_cycle_cross_pass_kv_queries");
        const size_t need_mq_bytes = static_cast<size_t>(core_size) * 2ull * static_cast<size_t>(hidden_size_) * sizeof(float);
        if (mq_main.dtype != DType::F32 || mq_kv.dtype != DType::F32 ||
            !mq_main.host_ptr || !mq_kv.host_ptr ||
            mq_main.nbytes < need_mq_bytes || mq_kv.nbytes < need_mq_bytes) {
            throw std::runtime_error("Inkling2Model: invalid middle_cycle_cross_pass_queries tensor dtype/size");
        }
        const uint8_t* main_b = mq_main.host_ptr;
        const uint8_t* kv_b   = mq_kv.host_ptr;
        const size_t row_bytes = D_sz_v * sizeof(float);
        msg_queries_buf_.resize(core_size);
        for (int i = 0; i < core_size; ++i) {
            std::vector<float> q4(static_cast<size_t>(4) * hidden_size_);
            // [main[i,0], kv[i,0], kv[i,1], main[i,1]]
            std::memcpy(q4.data() + 0 * hidden_size_, main_b + static_cast<size_t>(2 * i + 0) * row_bytes, row_bytes);
            std::memcpy(q4.data() + 1 * hidden_size_, kv_b   + static_cast<size_t>(2 * i + 0) * row_bytes, row_bytes);
            std::memcpy(q4.data() + 2 * hidden_size_, kv_b   + static_cast<size_t>(2 * i + 1) * row_bytes, row_bytes);
            std::memcpy(q4.data() + 3 * hidden_size_, main_b + static_cast<size_t>(2 * i + 1) * row_bytes, row_bytes);
            msg_queries_buf_[i] = ctx_.alloc_shared_copy(q4.data(), q4.size() * sizeof(float));
        }
    }

    // Per-layer weights
    layers_.resize(num_layers_);
    for (int i = 0; i < num_layers_; ++i) {
        std::string lp = pfx + "layers." + std::to_string(i) + ".";
        LayerWeights& lw = layers_[i];
        lw.is_sliding  = (local_ids.count(i) > 0);
        lw.is_boundary = (i % attn_res_block_) == 0;
        if (i > 0) {
            lw.attn_query = store_.get(pfx + "attn_res.attn_queries." + std::to_string(i - 1));
            validate_tensor(lw.attn_query, pfx + "attn_res.attn_queries." + std::to_string(i - 1),
                            DType::F32, (lw.is_sliding ? 1ull : 3ull) * D_sz_v);
        }
        lw.mlp_query = store_.get(pfx + "attn_res.mlp_queries." + std::to_string(i));
        validate_tensor(lw.mlp_query, pfx + "attn_res.mlp_queries." + std::to_string(i), DType::F32, D_sz_v);

        if (lw.is_sliding) {
            lw.attn_norm = store_.get(lp + "attn_norm.weight");
            validate_tensor(lw.attn_norm, lp + "attn_norm.weight", DType::BF16, D_sz_v);
        } else {
            lw.q_input_norm = store_.get(lp + "q_input_norm.weight");
            lw.k_input_norm = store_.get(lp + "k_input_norm.weight");
            lw.v_input_norm = store_.get(lp + "v_input_norm.weight");
            validate_tensor(lw.q_input_norm, lp + "q_input_norm.weight", DType::BF16, D_sz_v);
            validate_tensor(lw.k_input_norm, lp + "k_input_norm.weight", DType::BF16, D_sz_v);
            validate_tensor(lw.v_input_norm, lp + "v_input_norm.weight", DType::BF16, D_sz_v);
        }
        lw.mlp_norm = store_.get(lp + "mlp_norm.weight");
        validate_tensor(lw.mlp_norm, lp + "mlp_norm.weight", DType::BF16, D_sz_v);

        lw.wq_du     = load_linear(lp + "attn.wq_du.weight",           quant_bits, q_dim_u,  D_u);
        lw.wk_dv     = load_linear(lp + "attn.wk_dv.weight",           quant_bits, kv_dim_u, D_u);
        lw.wv_dv     = load_linear(lp + "attn.wv_dv.weight",           quant_bits, kv_dim_u, D_u);
        lw.wr_du     = load_linear(lp + "attn.wr_du.weight",           quant_bits, r_dim_u,  D_u);
        lw.sink_proj = load_linear(lp + "attn.attn_sink_proj.weight",  quant_bits, static_cast<uint32_t>(num_heads_), D_u);
        lw.gate_attn = load_linear(lp + "attn.gate_attn.weight",       quant_bits, q_dim_u,  D_u);
        lw.wo_ud     = load_linear(lp + "attn.wo_ud.weight",           quant_bits, D_u,      q_dim_u);

        lw.q_scale   = store_.get(lp + "attn.q_l2_clip.scale");
        lw.r_scale   = store_.get(lp + "attn.rel_l2_clip.scale");
        lw.rel_basis = store_.get(lp + "attn.rel_logits_proj.proj");
        validate_tensor(lw.q_scale,   lp + "attn.q_l2_clip.scale",      DType::BF16, static_cast<size_t>(q_dim_u));
        validate_tensor(lw.r_scale,   lp + "attn.rel_l2_clip.scale",    DType::BF16, static_cast<size_t>(r_dim_u));
        validate_tensor(lw.rel_basis, lp + "attn.rel_logits_proj.proj", DType::BF16, static_cast<size_t>(d_rel_) * rel_extent_);

        if (lw.is_sliding) {
            lw.k_sconv_w = store_.get(lp + "attn.k_sconv.weight");
            lw.v_sconv_w = store_.get(lp + "attn.v_sconv.weight");
            validate_tensor(lw.k_sconv_w, lp + "attn.k_sconv.weight", DType::BF16, 4ull * kv_dim_u);
            validate_tensor(lw.v_sconv_w, lp + "attn.v_sconv.weight", DType::BF16, 4ull * kv_dim_u);
        } else {
            lw.k_sconv_w        = store_.get(lp + "attn.k_sconv.static_w");
            lw.k_sconv_dyn_proj = store_.get(lp + "attn.k_sconv.weight_proj");
            lw.v_sconv_w        = store_.get(lp + "attn.v_sconv.static_w");
            lw.v_sconv_dyn_proj = store_.get(lp + "attn.v_sconv.weight_proj");
            validate_tensor(lw.k_sconv_w,        lp + "attn.k_sconv.static_w",    DType::BF16, 4ull * kv_dim_u);
            validate_tensor(lw.k_sconv_dyn_proj, lp + "attn.k_sconv.weight_proj", DType::BF16, 4ull * num_kv_heads_ * D_sz_v);
            validate_tensor(lw.v_sconv_w,        lp + "attn.v_sconv.static_w",    DType::BF16, 4ull * kv_dim_u);
            validate_tensor(lw.v_sconv_dyn_proj, lp + "attn.v_sconv.weight_proj", DType::BF16, 4ull * num_kv_heads_ * D_sz_v);
        }
        lw.attn_sconv_w = store_.get(lp + "attn_sconv.weight");
        lw.mlp_sconv_w  = store_.get(lp + "mlp_sconv.weight");
        validate_tensor(lw.attn_sconv_w, lp + "attn_sconv.weight", DType::BF16, 4ull * D_sz_v);
        validate_tensor(lw.mlp_sconv_w,  lp + "mlp_sconv.weight",  DType::BF16, 4ull * D_sz_v);

        lw.router_w    = store_.get(lp + "mlp.gate.weight");
        lw.router_bias = store_.get(lp + "mlp.gate.bias");
        validate_tensor(lw.router_w,    lp + "mlp.gate.weight", DType::BF16, E_sz * D_sz_v);
        validate_tensor(lw.router_bias, lp + "mlp.gate.bias",   DType::F32,  E_sz);

        lw.w13_w       = store_.get(lp + "mlp.experts.w13_weight");
        lw.w13_scale   = store_.get(lp + "mlp.experts.w13_weight_scale");
        lw.w2_w        = store_.get(lp + "mlp.experts.w2_weight");
        lw.w2_scale    = store_.get(lp + "mlp.experts.w2_weight_scale");
        lw.is_mxfp8    = (lw.w13_w.dtype == DType::F8_E4M3);
        if (lw.is_mxfp8) {
            validate_tensor(lw.w13_w,     lp + "mlp.experts.w13_weight",       DType::F8_E4M3, E_sz * (2ull * I_sz) * D_sz_v);
            validate_tensor(lw.w13_scale, lp + "mlp.experts.w13_weight_scale", DType::U8,      E_sz * (2ull * I_sz) * (D_sz_v / 32ull));
            validate_tensor(lw.w2_w,      lp + "mlp.experts.w2_weight",        DType::F8_E4M3, E_sz * D_sz_v * I_sz);
            validate_tensor(lw.w2_scale,  lp + "mlp.experts.w2_weight_scale",  DType::U8,      E_sz * D_sz_v * (I_sz / 32ull));
        } else {
            validate_tensor(lw.w13_w, lp + "mlp.experts.w13_weight", DType::U8, E_sz * (2ull * I_sz) * (D_sz_v / 2ull));
            validate_tensor_bytes(lw.w13_scale, lp + "mlp.experts.w13_weight_scale", DType::F8_E4M3, DType::U8,
                                  E_sz * (2ull * I_sz) * (D_sz_v / 16ull));
            validate_tensor(lw.w2_w, lp + "mlp.experts.w2_weight", DType::U8, E_sz * D_sz_v * (I_sz / 2ull));
            validate_tensor_bytes(lw.w2_scale, lp + "mlp.experts.w2_weight_scale", DType::F8_E4M3, DType::U8,
                                  E_sz * D_sz_v * (I_sz / 16ull));
            lw.w13_amax  = store_.get(lp + "mlp.experts.w13_weight_amax");
            lw.w13_denom = store_.get(lp + "mlp.experts.w13_weight_outer_scale_denominator");
            lw.w2_amax   = store_.get(lp + "mlp.experts.w2_weight_amax");
            lw.w2_denom  = store_.get(lp + "mlp.experts.w2_weight_outer_scale_denominator");
            validate_tensor(lw.w13_amax,  lp + "mlp.experts.w13_weight_amax", DType::F32, E_sz);
            validate_tensor(lw.w13_denom, lp + "mlp.experts.w13_weight_outer_scale_denominator", DType::F32, 1ull);
            validate_tensor(lw.w2_amax,   lp + "mlp.experts.w2_weight_amax",  DType::F32, E_sz);
            validate_tensor(lw.w2_denom,  lp + "mlp.experts.w2_weight_outer_scale_denominator",  DType::F32, 1ull);
        }

        if (store_.has(lp + "controllers.attn.down_weight")) {
            lw.has_controllers = true;
            const char* cnames[4] = {"attn", "k", "v", "mlp"};
            const size_t R_sz = static_cast<size_t>(gate_rank_);
            for (int c = 0; c < 4; ++c) {
                std::string cp = lp + "controllers." + cnames[c] + ".";
                lw.ctrl[c].down   = store_.get(cp + "down_weight");
                lw.ctrl[c].forget = store_.get(cp + "forget_weight");
                lw.ctrl[c].gain   = store_.get(cp + "gain_weight");
                validate_tensor(lw.ctrl[c].down,   cp + "down_weight",   DType::BF16, R_sz * (2ull * D_sz_v));
                validate_tensor(lw.ctrl[c].forget, cp + "forget_weight", DType::BF16, D_sz_v * R_sz);
                validate_tensor(lw.ctrl[c].gain,   cp + "gain_weight",   DType::BF16, D_sz_v * R_sz);
            }
        }
    }
    if (num_passes_ > 1) {
        for (int i = core_start_; i < core_end_; ++i) {
            if (!layers_[i].has_controllers) {
                throw std::runtime_error("Inkling2Model: core layer " + std::to_string(i) +
                                         " missing required loop controller weights");
            }
        }
    }

    // Lazily initialize optional Q4_G64 / Q8_G64 linear backends only when the checkpoint uses them.
    if (has_q8) {
        pso_qmm_q8_       = ctx_.pipeline("common", "qmm_q8_g64_f32");
        pso_qmm_q8_b4_    = ctx_.pipeline("common", "qmm_q8_g64_m8");
        pso_qmm_q8_tiled_ = ctx_.pipeline("common", "qmm_q8_g64_tiled");
    }
    if (embed_.kind == LinKind::Q4_G64) {
        pso_embed_q4_ = ctx_.pipeline("common", "embed_q4_g64_f32");
    }
    {
        bool any_q4_linear = false;
        std::vector<mi::LinearShape> q4_shapes;
        auto want_q4 = [&](const LinearWeight& lw, uint32_t override_n = 0u) {
            if (lw.kind != LinKind::Q4_G64) return;
            any_q4_linear = true;
            const uint32_t N = override_n ? override_n : lw.out_dim;
            const uint32_t K = lw.in_dim;
            if (!mi::linear_supported(N, K)) return;
            blocks::Q4MatRef ref{lw.w, lw.s, lw.b, N, K, {}};
            const bool a16 = ref.aligned16();
            constexpr uint32_t roles = (1u << mi::LIN1_ST) | (1u << mi::LIN1_RES) |
                                       (1u << mi::LIN2_ST) | (1u << mi::LIN2_RES) |
                                       (1u << mi::LIN3_ST) | (1u << mi::LIN3_RES) |
                                       (1u << mi::LIN8_ST) | (1u << mi::LIN8_RES) |
                                       (1u << mi::LIN16_ST) | (1u << mi::LIN16_RES) |
                                       (1u << mi::LIN24_ST) | (1u << mi::LIN24_RES) |
                                       (1u << mi::LINT_ST) | (1u << mi::LINT_RES);
            for (auto& s : q4_shapes) {
                if (s.N == N && s.K == K && s.a16 == a16) { s.roles |= roles; return; }
            }
            q4_shapes.push_back(mi::LinearShape{N, K, a16, roles});
        };
        want_q4(unembed_, static_cast<uint32_t>(unpadded_vocab_size_));
        for (const auto& lw : layers_) {
            for (const LinearWeight* p : {&lw.wq_du, &lw.wk_dv, &lw.wv_dv, &lw.wr_du, &lw.sink_proj, &lw.gate_attn, &lw.wo_ud}) {
                want_q4(*p);
            }
        }
        if (any_q4_linear) {
            pso_f32_to_f16_ = ctx_.pipeline("common", "vec_f32_to_f16");
            pso_qmm_q4_smalln_ = ctx_.pipeline("common", "qmm_q4_g64_smalln_f16x");
            if (!q4_shapes.empty()) {
                blocks::LinearExecConfig lcfg;
                lcfg.cache_tag = "tfc_lin_ink2";
                lcfg.enable_metal4_nax = blocks::LinearExec::probe_metal4_nax(ctx_);
                lcfg.imm_mask = 0x7u;
                lcfg.tg_mult32 = true;
                lin_exec_.init(ctx_, q4_shapes, {}, lcfg);
            }
            const size_t max_in = std::max<size_t>(static_cast<size_t>(hidden_size_),
                                                   static_cast<size_t>(num_heads_) * head_dim_);
            buf_q4_x_f16_ = ctx_.alloc_private(static_cast<size_t>(chunk_size_) * max_in * sizeof(uint16_t));
        }
    }

    // Visit schedule. With the default config: [0..5, (6..17) x 3, 18..23], 48 visits.
    for (int i = 0; i < core_start_; ++i) visit_order_.push_back(i);
    for (int p = 0; p < num_passes_; ++p) {
        for (int i = core_start_; i < core_end_; ++i) visit_order_.push_back(i);
    }
    for (int i = core_end_; i < num_layers_; ++i) visit_order_.push_back(i);

    // Per-visit KV and short-conv caches.
    // The sliding ring needs at least window + chunk_size - 1 slots, so that a prefill of chunk_size tokens does not
    // overwrite KV slots that attention still reads. With 16 slots of MTP slack, rounded up to 32: 1184.
    const int sliding_ring_cap = ((sliding_window_ + std::max(chunk_size_, 16) + 16 + 31) / 32) * 32;
    const int eff_sliding_cap  = std::max(1, std::min(max_seq_len_, sliding_ring_cap));
    visit_states_.resize(visit_order_.size());
    size_t kv_bytes = 0;
    size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    for (size_t v = 0; v < visit_order_.size(); ++v) {
        int lidx = visit_order_[v];
        VisitState& vs = visit_states_[v];
        vs.is_sliding = layers_[lidx].is_sliding;
        vs.kv_cap = vs.is_sliding ? eff_sliding_cap : max_seq_len_;
        size_t kv_sz = static_cast<size_t>(vs.kv_cap) * kv_dim * sizeof(uint16_t);
        vs.k_cache = ctx_.alloc_private(kv_sz);
        vs.v_cache = ctx_.alloc_private(kv_sz);
        vs.conv_k    = ctx_.alloc_private(3ull * kv_dim * sizeof(float));
        vs.conv_v    = ctx_.alloc_private(3ull * kv_dim * sizeof(float));
        vs.conv_attn = ctx_.alloc_private(3ull * hidden_size_ * sizeof(float));
        vs.conv_mlp  = ctx_.alloc_private(3ull * hidden_size_ * sizeof(float));
        kv_bytes += 2 * kv_sz + 3ull * (2 * kv_dim + 2 * hidden_size_) * sizeof(float);
    }

    // Optional MTP drafter. "auto" uses <model_dir>/mtp.safetensors when it exists.
    std::string resolved_mtp = mtp_dir;
    if (resolved_mtp == "off" || resolved_mtp == "none") {
        resolved_mtp.clear();
    } else if (resolved_mtp == "auto") {
        std::string cand = model_dir + "/mtp.safetensors";
        if (std::filesystem::exists(cand)) resolved_mtp = cand;
        else resolved_mtp.clear();
    }

    if (!resolved_mtp.empty()) {
        if (std::filesystem::is_directory(resolved_mtp)) {
            resolved_mtp = resolved_mtp + "/mtp.safetensors";
        }
        // The drafter tensors are all BF16 and only inkling2.metal kernels read them, at any byte offset.
        mtp_store_.load_file(ctx_.device(), resolved_mtp, /*prefetch_now=*/true, {},
                             /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);

        std::set<int> mtp_local = {0, 2};
        if (tc.contains("mtp_config") && tc["mtp_config"].is_object()) {
            const Json& mc = tc["mtp_config"];
            mtp_num_layers_  = static_cast<int>(mc["num_hidden_layers"].as_int(3));
            mtp_inter_       = static_cast<int>(mc["intermediate_size"].as_int(9216));
            mtp_block_size_  = static_cast<int>(mc["block_size"].as_int(8));
            mtp_markov_rank_ = static_cast<int>(mc["markov_rank"].as_int(256));
            mtp_rope_theta_  = static_cast<float>(mc["rope_theta"].as_double(1000000.0));
            if (mc.contains("local_layer_ids") && mc["local_layer_ids"].is_array()) {
                mtp_local.clear();
                for (const auto& lid : mc["local_layer_ids"].as_array()) mtp_local.insert(static_cast<int>(lid.as_int()));
            }
            if (mc.contains("target_layer_ids") && mc["target_layer_ids"].is_array()) {
                const auto& tids = mc["target_layer_ids"].as_array();
                for (size_t i = 0; i < std::min<size_t>(4, tids.size()); ++i) {
                    target_capture_ids_[i] = static_cast<int>(tids[i].as_int());
                }
            }
        }

        if (mtp_num_layers_ <= 0 || mtp_num_layers_ > 3) {
            throw std::runtime_error("Inkling2Model: mtp num_hidden_layers out of supported range 1..3");
        }
        if (mtp_block_size_ < 2 || mtp_block_size_ > 8) {
            throw std::runtime_error("Inkling2Model: mtp block_size out of supported range 2..8");
        }
        // Keep mtp_depth_ + 1 <= mtp_block_size_: Markov step s reads row s + 1 of buf_mtp_normed_.
        mtp_depth_ = std::min(mtp_depth_, mtp_block_size_ - 1);
        if (mtp_inter_ <= 0 || (mtp_inter_ % 32) != 0 || mtp_markov_rank_ <= 0) {
            throw std::runtime_error("Inkling2Model: mtp intermediate_size must be a positive multiple of 32 and markov_rank > 0");
        }
        for (int c = 0; c < 4; ++c) {
            if (target_capture_ids_[c] < 0 || target_capture_ids_[c] > static_cast<int>(visit_order_.size())) {
                throw std::runtime_error("Inkling2Model: mtp target_layer_ids[" + std::to_string(c) + "] out of visit range");
            }
        }

        // softmax(fuse_weight [4, 4], axis=-1), computed once on the CPU. memcpy because the tensor may be unaligned.
        TensorView fw = mtp_store_.get("fuse_weight");
        if (fw.dtype != DType::BF16 || !fw.host_ptr || fw.nbytes < 16u * sizeof(uint16_t)) {
            throw std::runtime_error("Inkling2Model: invalid MTP fuse_weight tensor dtype/size (expected BF16 [4, 4])");
        }
        for (int r = 0; r < 4; ++r) {
            float vals[4];
            float mx = -1e30f;
            for (int c = 0; c < 4; ++c) {
                uint16_t raw = 0;
                std::memcpy(&raw, fw.host_ptr + static_cast<size_t>(r * 4 + c) * sizeof(uint16_t), sizeof(uint16_t));
                vals[c] = bf16_bits_to_f32(raw);
                mx = std::max(mx, vals[c]);
            }
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) { vals[c] = std::exp(vals[c] - mx); sum += vals[c]; }
            for (int c = 0; c < 4; ++c) mtp_blend_[r][c] = vals[c] / sum;
        }

        const size_t mtp_R = static_cast<size_t>(mtp_markov_rank_);
        const size_t mtp_I = static_cast<size_t>(mtp_inter_);
        const size_t mtp_rnn_in = 2ull * mtp_R + 2ull * D_sz_v;

        mtp_mask_embed_         = mtp_store_.get("mask_embed");
        mtp_output_norm_        = mtp_store_.get("norm.weight");
        mtp_markov_dflare_norm_ = mtp_store_.get("markov_head.dflare_norm.weight");
        mtp_markov_w1_          = mtp_store_.get("markov_head.markov_w1.weight");
        mtp_markov_rnn_w_       = mtp_store_.get("markov_head.rnn_proj.weight");
        mtp_markov_rnn_b_       = mtp_store_.get("markov_head.rnn_proj.bias");
        mtp_markov_hid_w_       = mtp_store_.get("markov_head.hidden_out.weight");
        mtp_markov_hid_b_       = mtp_store_.get("markov_head.hidden_out.bias");

        validate_tensor(mtp_mask_embed_,         "mtp:mask_embed",                     DType::BF16, D_sz_v);
        validate_tensor(mtp_output_norm_,        "mtp:norm.weight",                    DType::BF16, D_sz_v);
        validate_tensor(mtp_markov_dflare_norm_, "mtp:markov_head.dflare_norm.weight", DType::BF16, D_sz_v);
        if (!mtp_markov_w1_.valid() || mtp_markov_w1_.dtype != DType::BF16 ||
            mtp_markov_w1_.shape.size() != 2 || mtp_markov_w1_.shape[0] <= 0 ||
            mtp_markov_w1_.shape[1] != static_cast<int64_t>(mtp_markov_rank_)) {
            throw std::runtime_error("Inkling2Model: invalid mtp markov_head.markov_w1.weight dtype/shape");
        }
        validate_tensor(mtp_markov_rnn_w_, "mtp:markov_head.rnn_proj.weight",   DType::BF16, 3ull * mtp_R * mtp_rnn_in);
        validate_tensor(mtp_markov_rnn_b_, "mtp:markov_head.rnn_proj.bias",     DType::BF16, 3ull * mtp_R);
        validate_tensor(mtp_markov_hid_w_, "mtp:markov_head.hidden_out.weight", DType::BF16, D_sz_v * mtp_R);
        validate_tensor(mtp_markov_hid_b_, "mtp:markov_head.hidden_out.bias",   DType::BF16, D_sz_v);

        mtp_blocks_.resize(mtp_num_layers_);
        mtp_states_.resize(mtp_num_layers_);
        for (int b = 0; b < mtp_num_layers_; ++b) {
            std::string lp = "layers." + std::to_string(b) + ".";
            DraftBlockWeights& bw = mtp_blocks_[b];
            bw.is_sliding          = (mtp_local.count(b) > 0);
            bw.dflare_norm         = mtp_store_.get(lp + "dflare_norm.weight");
            bw.input_layernorm     = mtp_store_.get(lp + "input_layernorm.weight");
            bw.post_attn_layernorm = mtp_store_.get(lp + "post_attention_layernorm.weight");
            bw.q_proj              = mtp_store_.get(lp + "self_attn.q_proj.weight");
            bw.k_proj              = mtp_store_.get(lp + "self_attn.k_proj.weight");
            bw.v_proj              = mtp_store_.get(lp + "self_attn.v_proj.weight");
            bw.o_proj              = mtp_store_.get(lp + "self_attn.o_proj.weight");
            bw.k_proj_ctx          = mtp_store_.get(lp + "self_attn.k_proj_ctx.weight");
            bw.v_proj_ctx          = mtp_store_.get(lp + "self_attn.v_proj_ctx.weight");
            bw.q_norm              = mtp_store_.get(lp + "self_attn.q_norm.weight");
            bw.k_norm              = mtp_store_.get(lp + "self_attn.k_norm.weight");
            bw.k_norm_ctx          = mtp_store_.get(lp + "self_attn.k_norm_ctx.weight");
            bw.gate_proj           = mtp_store_.get(lp + "mlp.gate_proj.weight");
            bw.up_proj             = mtp_store_.get(lp + "mlp.up_proj.weight");
            bw.down_proj           = mtp_store_.get(lp + "mlp.down_proj.weight");

            validate_tensor(bw.dflare_norm,         "mtp:" + lp + "dflare_norm.weight",              DType::BF16, D_sz_v);
            validate_tensor(bw.input_layernorm,     "mtp:" + lp + "input_layernorm.weight",          DType::BF16, D_sz_v);
            validate_tensor(bw.post_attn_layernorm, "mtp:" + lp + "post_attention_layernorm.weight", DType::BF16, D_sz_v);
            validate_tensor(bw.q_proj,              "mtp:" + lp + "self_attn.q_proj.weight",         DType::BF16, static_cast<size_t>(q_dim_u) * D_sz_v);
            validate_tensor(bw.k_proj,              "mtp:" + lp + "self_attn.k_proj.weight",         DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.v_proj,              "mtp:" + lp + "self_attn.v_proj.weight",         DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.o_proj,              "mtp:" + lp + "self_attn.o_proj.weight",         DType::BF16, D_sz_v * static_cast<size_t>(q_dim_u));
            validate_tensor(bw.k_proj_ctx,          "mtp:" + lp + "self_attn.k_proj_ctx.weight",     DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.v_proj_ctx,          "mtp:" + lp + "self_attn.v_proj_ctx.weight",     DType::BF16, static_cast<size_t>(kv_dim_u) * D_sz_v);
            validate_tensor(bw.q_norm,              "mtp:" + lp + "self_attn.q_norm.weight",         DType::BF16, static_cast<size_t>(head_dim_));
            validate_tensor(bw.k_norm,              "mtp:" + lp + "self_attn.k_norm.weight",         DType::BF16, static_cast<size_t>(head_dim_));
            validate_tensor(bw.k_norm_ctx,          "mtp:" + lp + "self_attn.k_norm_ctx.weight",     DType::BF16, static_cast<size_t>(head_dim_));
            validate_tensor(bw.gate_proj,           "mtp:" + lp + "mlp.gate_proj.weight",            DType::BF16, mtp_I * D_sz_v);
            validate_tensor(bw.up_proj,             "mtp:" + lp + "mlp.up_proj.weight",              DType::BF16, mtp_I * D_sz_v);
            validate_tensor(bw.down_proj,           "mtp:" + lp + "mlp.down_proj.weight",            DType::BF16, D_sz_v * mtp_I);

            DraftBlockState& bs = mtp_states_[b];
            bs.is_sliding = bw.is_sliding;
            bs.kv_cap = bs.is_sliding ? std::max(1, std::min(max_seq_len_, sliding_window_)) : max_seq_len_;
            size_t dkv_sz = static_cast<size_t>(bs.kv_cap) * kv_dim * sizeof(uint16_t);
            bs.k_cache = ctx_.alloc_private(dkv_sz);
            bs.v_cache = ctx_.alloc_private(dkv_sz);
            kv_bytes += 2 * dkv_sz;
        }

        // Per-visit conv tapes of 4 steps, so a rollback needs no replay (about 15.3 MB in total).
        for (auto& vs : visit_states_) {
            vs.tape_k    = ctx_.alloc_private(4ull * 3ull * kv_dim * sizeof(float));
            vs.tape_v    = ctx_.alloc_private(4ull * 3ull * kv_dim * sizeof(float));
            vs.tape_attn = ctx_.alloc_private(4ull * 3ull * hidden_size_ * sizeof(float));
            vs.tape_mlp  = ctx_.alloc_private(4ull * 3ull * hidden_size_ * sizeof(float));
            kv_bytes += 4ull * 3ull * (2 * kv_dim + 2 * hidden_size_) * sizeof(float);
        }

        size_t C_sz = static_cast<size_t>(chunk_size_);
        size_t D_sz = static_cast<size_t>(hidden_size_);
        for (int c = 0; c < 4; ++c) buf_mtp_cap_[c] = ctx_.alloc_private(C_sz * D_sz * sizeof(float));
        buf_mtp_mix_           = ctx_.alloc_private(C_sz * D_sz * sizeof(float));
        buf_mtp_markov_ctx_    = ctx_.alloc_private(D_sz * sizeof(float));
        buf_mtp_h_             = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * D_sz * sizeof(float));
        buf_mtp_res_           = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * D_sz * sizeof(float));
        buf_mtp_normed_        = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * D_sz * sizeof(float));
        buf_mtp_k_self_        = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * kv_dim * sizeof(uint16_t));
        buf_mtp_v_self_        = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * kv_dim * sizeof(uint16_t));
        buf_mtp_mlp_g_         = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * mtp_inter_ * sizeof(float));
        buf_mtp_mlp_u_         = ctx_.alloc_private(static_cast<size_t>(mtp_block_size_) * mtp_inter_ * sizeof(float));
        buf_mtp_rnn_in_        = ctx_.alloc_private((2ull * mtp_markov_rank_ + 2ull * D_sz) * sizeof(float));
        buf_mtp_rnn_out_       = ctx_.alloc_private(3ull * mtp_markov_rank_ * sizeof(float));
        buf_mtp_rnn_state_     = ctx_.alloc_private(static_cast<size_t>(mtp_markov_rank_) * sizeof(float));
        buf_mtp_signal_        = ctx_.alloc_private(static_cast<size_t>(mtp_markov_rank_) * sizeof(float));
        buf_mtp_eff_h_         = ctx_.alloc_private(D_sz * sizeof(float));
        buf_mtp_tok_ring_      = ctx_.alloc_shared(8 * sizeof(uint32_t));
        buf_mtp_verify_logits_ = ctx_.alloc_private(4ull * unpadded_vocab_size_ * sizeof(float));
        mtp_loaded_ = true;
    }

    // Scratch buffers, packed into a single phase-aliased PlacementArena (MTLHeapTypePlacement).
    // Phase 0x1: trunk/residual persistent across sublayers
    // Phase 0x2: attention sublayer (disjoint from MoE)
    // Phase 0x4: MoE sublayer (disjoint from attention)
    // Phase 0x8: LM-head argmax scratch
    size_t C = static_cast<size_t>(chunk_size_);
    size_t D = static_cast<size_t>(hidden_size_);
    size_t q_dim = static_cast<size_t>(num_heads_) * head_dim_;

    buf_token_ids_ = ctx_.alloc_shared(C * sizeof(int));
    constexpr uint64_t kPhTrunk = 0x7ull; // live across trunk, attention, and MoE
    constexpr uint64_t kPhAttn  = 0x2ull;
    constexpr uint64_t kPhMoe   = 0x4ull;
    constexpr uint64_t kPhHead  = 0x8ull;

    const uint32_t h_x            = scratch_arena_.declare("x",            C * D * sizeof(float), kPhTrunk);
    const uint32_t h_entry_x      = scratch_arena_.declare("entry_x",      C * D * sizeof(float), kPhTrunk);
    const uint32_t h_closed       = scratch_arena_.declare("closed",       6ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_entry_closed = scratch_arena_.declare("entry_closed", 4ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_msg_bank     = scratch_arena_.declare("msg_bank",     4ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_msg_out      = scratch_arena_.declare("msg_out",      4ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_read_out     = scratch_arena_.declare("read_out",     3ull * C * D * sizeof(float), kPhTrunk);
    const uint32_t h_proj_out     = scratch_arena_.declare("proj_out",     C * D * sizeof(float), kPhTrunk);
    const uint32_t h_residual     = scratch_arena_.declare("residual",     C * D * sizeof(float), kPhTrunk);

    const uint32_t h_q_in         = scratch_arena_.declare("q_in",         C * D * sizeof(float), kPhAttn);
    const uint32_t h_k_in         = scratch_arena_.declare("k_in",         C * D * sizeof(float), kPhAttn);
    const uint32_t h_v_in         = scratch_arena_.declare("v_in",         C * D * sizeof(float), kPhAttn);
    const uint32_t h_q_lin        = scratch_arena_.declare("q_lin",        C * q_dim * sizeof(float), kPhAttn);
    const uint32_t h_k_lin        = scratch_arena_.declare("k_lin",        C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_v_lin        = scratch_arena_.declare("v_lin",        C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_k_conv       = scratch_arena_.declare("k_conv",       C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_v_conv       = scratch_arena_.declare("v_conv",       C * kv_dim * sizeof(float), kPhAttn);
    const uint32_t h_dyn_w_k      = scratch_arena_.declare("dyn_w_k",      C * num_kv_heads_ * 4 * sizeof(float), kPhAttn);
    const uint32_t h_dyn_w_v      = scratch_arena_.declare("dyn_w_v",      C * num_kv_heads_ * 4 * sizeof(float), kPhAttn);
    const uint32_t h_r_lin        = scratch_arena_.declare("r_lin",        C * num_heads_ * d_rel_ * sizeof(float), kPhAttn);
    const uint32_t h_sink         = scratch_arena_.declare("sink",         C * num_heads_ * sizeof(float), kPhAttn);
    const uint32_t h_gate         = scratch_arena_.declare("gate",         C * q_dim * sizeof(float), kPhAttn);
    const uint32_t h_q_ready      = scratch_arena_.declare("q_ready",      C * q_dim * sizeof(float), kPhAttn);
    const uint32_t h_r_ready      = scratch_arena_.declare("r_ready",      C * num_heads_ * d_rel_ * sizeof(float), kPhAttn);
    const uint32_t h_profiles     = scratch_arena_.declare("profiles",     C * num_heads_ * rel_extent_ * sizeof(float), kPhAttn);
    const uint32_t h_attn_out     = scratch_arena_.declare("attn_out",     C * q_dim * sizeof(float), kPhAttn);

    const uint32_t h_router_logits = scratch_arena_.declare("router_logits", C * num_experts_ * sizeof(float), kPhMoe);
    const uint32_t h_ffn_in        = scratch_arena_.declare("ffn_in",        C * D * sizeof(float), kPhMoe);
    const uint32_t h_ffn_q         = scratch_arena_.declare("ffn_q",         C * D * sizeof(float), kPhMoe);
    const uint32_t h_ffn_outer     = scratch_arena_.declare("ffn_outer",     C * sizeof(float), kPhMoe);
    const uint32_t h_top_idx       = scratch_arena_.declare("top_idx",       C * top_k_ * sizeof(uint32_t), kPhMoe);
    const uint32_t h_top_w         = scratch_arena_.declare("top_w",         C * top_k_ * sizeof(float), kPhMoe);
    const uint32_t h_moe_mid       = scratch_arena_.declare("moe_mid",       C * top_k_ * moe_inter_ * sizeof(float), kPhMoe);
    const uint32_t h_moe_mid_q     = scratch_arena_.declare("moe_mid_q",     C * top_k_ * moe_inter_ * sizeof(float), kPhMoe);
    const uint32_t h_moe_mid_outer = scratch_arena_.declare("moe_mid_outer", C * top_k_ * sizeof(float), kPhMoe);
    const uint32_t h_moe_out       = scratch_arena_.declare("moe_out",       C * D * sizeof(float), kPhMoe);
    const uint32_t h_moe_exp_cnt   = scratch_arena_.declare("moe_exp_cnt",   static_cast<size_t>(num_experts_) * sizeof(uint32_t), kPhMoe);
    const uint32_t h_moe_exp_off   = scratch_arena_.declare("moe_exp_off",   static_cast<size_t>(num_experts_) * sizeof(uint32_t), kPhMoe);
    const uint32_t h_moe_sorted    = scratch_arena_.declare("moe_sorted",    C * top_k_ * sizeof(uint32_t), kPhMoe);
    const uint32_t h_moe_slot_out  = scratch_arena_.declare("moe_slot_out",  C * top_k_ * D * sizeof(float), kPhMoe);

    const uint32_t h_argmax_parts  = scratch_arena_.declare("argmax_parts",  4 * 128 * 8, kPhHead);

    scratch_arena_.finalize((id<MTLDevice>)ctx_.device(), /*untracked=*/false);
    if (scratch_arena_.heap() != nil) {
        ctx_.add_resident_allocations({scratch_arena_.heap()}, /*commit_now=*/true);
    }

    buf_x_             = scratch_arena_.buffer(h_x);
    buf_entry_x_       = scratch_arena_.buffer(h_entry_x);
    buf_closed_        = scratch_arena_.buffer(h_closed);
    buf_entry_closed_  = scratch_arena_.buffer(h_entry_closed);
    buf_msg_bank_      = scratch_arena_.buffer(h_msg_bank);
    buf_msg_out_       = scratch_arena_.buffer(h_msg_out);
    buf_read_out_      = scratch_arena_.buffer(h_read_out);
    buf_q_in_          = scratch_arena_.buffer(h_q_in);
    buf_k_in_          = scratch_arena_.buffer(h_k_in);
    buf_v_in_          = scratch_arena_.buffer(h_v_in);
    buf_q_lin_         = scratch_arena_.buffer(h_q_lin);
    buf_k_lin_         = scratch_arena_.buffer(h_k_lin);
    buf_v_lin_         = scratch_arena_.buffer(h_v_lin);
    buf_k_conv_        = scratch_arena_.buffer(h_k_conv);
    buf_v_conv_        = scratch_arena_.buffer(h_v_conv);
    buf_dyn_w_k_       = scratch_arena_.buffer(h_dyn_w_k);
    buf_dyn_w_v_       = scratch_arena_.buffer(h_dyn_w_v);
    buf_router_logits_ = scratch_arena_.buffer(h_router_logits);
    buf_r_lin_         = scratch_arena_.buffer(h_r_lin);
    buf_sink_          = scratch_arena_.buffer(h_sink);
    buf_gate_          = scratch_arena_.buffer(h_gate);
    buf_q_ready_       = scratch_arena_.buffer(h_q_ready);
    buf_r_ready_       = scratch_arena_.buffer(h_r_ready);
    buf_profiles_      = scratch_arena_.buffer(h_profiles);
    buf_attn_out_      = scratch_arena_.buffer(h_attn_out);
    buf_proj_out_      = scratch_arena_.buffer(h_proj_out);
    buf_residual_      = scratch_arena_.buffer(h_residual);
    buf_ffn_in_        = scratch_arena_.buffer(h_ffn_in);
    buf_ffn_q_         = scratch_arena_.buffer(h_ffn_q);
    buf_ffn_outer_     = scratch_arena_.buffer(h_ffn_outer);
    buf_top_idx_       = scratch_arena_.buffer(h_top_idx);
    buf_top_w_         = scratch_arena_.buffer(h_top_w);
    buf_moe_mid_       = scratch_arena_.buffer(h_moe_mid);
    buf_moe_mid_q_     = scratch_arena_.buffer(h_moe_mid_q);
    buf_moe_mid_outer_ = scratch_arena_.buffer(h_moe_mid_outer);
    buf_moe_out_       = scratch_arena_.buffer(h_moe_out);
    buf_moe_exp_cnt_   = scratch_arena_.buffer(h_moe_exp_cnt);
    buf_moe_exp_off_   = scratch_arena_.buffer(h_moe_exp_off);
    buf_moe_sorted_    = scratch_arena_.buffer(h_moe_sorted);
    buf_moe_slot_out_  = scratch_arena_.buffer(h_moe_slot_out);
    buf_logits_        = ctx_.alloc_shared(static_cast<size_t>(vocab_size_) * sizeof(float));
    buf_argmax_parts_  = scratch_arena_.buffer(h_argmax_parts);
    buf_argmax_out_    = ctx_.alloc_shared(4 * sizeof(uint32_t));

    // ModelInfo
    info_.arch = "inkling2";
    info_.model_dir = model_dir;
    bool any_mxfp8 = false, any_nvfp4 = false;
    for (const auto& lw : layers_) {
        if (lw.is_mxfp8) any_mxfp8 = true;
        else any_nvfp4 = true;
    }
    const char* moe_desc = (any_mxfp8 && !any_nvfp4) ? "MXFP8 MoE"
                         : (any_mxfp8 && any_nvfp4)  ? "MXFP8/NVFP4 MoE"
                                                     : "NVFP4 MoE";
    info_.quant_desc = quant_bits.empty()
        ? (std::string("BF16 attn + ") + moe_desc + " (Official)")
        : (std::string("Q8_AFFINE_G64 attn/head + ") + moe_desc + " (MTPLX pack)");
    if (mtp_loaded_) info_.quant_desc += " + MTP(d=" + std::to_string(mtp_depth_) + ")";
    info_.vocab_size = unpadded_vocab_size_;
    info_.hidden_size = hidden_size_;
    info_.num_layers = num_layers_;
    info_.num_visits = static_cast<int>(visit_order_.size());
    info_.max_seq_len = max_seq_len_;
    info_.mapped_weight_bytes = store_.total_mapped_bytes() + mtp_store_.total_mapped_bytes();
    info_.kv_cache_bytes = kv_bytes;

    if (cfg.contains("eos_token_id")) {
        const auto& e = cfg["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    }
    if (info_.eos_token_ids.empty()) info_.eos_token_ids = {200006, 200010, 199999};

    reset();

    auto t1 = std::chrono::steady_clock::now();
    info_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

Inkling2Model::~Inkling2Model() {
    clear_ram_snapshots();
    if (scratch_arena_.heap() != nil) {
        ctx_.remove_resident_allocations({scratch_arena_.heap()}, /*commit_now=*/true);
    }
}

void Inkling2Model::reset() {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (const auto& vs : visit_states_) {
            id<MTLBuffer> ck = vs.conv_k, cv = vs.conv_v, ca = vs.conv_attn, cm = vs.conv_mlp;
            [blit fillBuffer:ck range:NSMakeRange(0, ck.length) value:0];
            [blit fillBuffer:cv range:NSMakeRange(0, cv.length) value:0];
            [blit fillBuffer:ca range:NSMakeRange(0, ca.length) value:0];
            [blit fillBuffer:cm range:NSMakeRange(0, cm.length) value:0];
        }
        if (buf_mtp_markov_ctx_ != nil) {
            id<MTLBuffer> mc = buf_mtp_markov_ctx_;
            [blit fillBuffer:mc range:NSMakeRange(0, mc.length) value:0];
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal Inkling reset error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
    pos_ = 0;
    mtp_pos_ = 0;
    token_history_.clear();
}

bool Inkling2Model::rewind_to(int target_pos) {
    if (target_pos < 0 || target_pos > pos_) return false;
    if (target_pos == pos_) return true;
    if (target_pos == 0) {
        reset();
        return true;
    }
    if (static_cast<int>(token_history_.size()) < target_pos) return false;
    std::vector<int> prefix(token_history_.begin(), token_history_.begin() + target_pos);
    std::vector<int> restored;
    const int got = restore_best_ram_snapshot_impl(prefix, restored, {}, nullptr, /*exact_only=*/true);
    return got == target_pos;
}

void Inkling2Model::encode_linear(
    id enc_id, const LinearWeight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    QmmParams p{M, w.out_dim, w.in_dim, add_res ? 1u : 0u};

    if (w.kind == LinKind::Q4_G64) {
        const uint32_t n_in = M * w.in_dim;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_f32_to_f16_];
        bind_buffers(enc, {{x_buf, x_off}, buf_q4_x_f16_});
        [enc setBytes:&n_in length:sizeof(n_in) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_in, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (mi::linear_supported(w.out_dim, w.in_dim)) {
            blocks::Q4MatRef ref{w.w, w.s, w.b, w.out_dim, w.in_dim, {}};
            lin_exec_.encode_linear(enc, ref, buf_q4_x_f16_, 0, y_buf, y_off, M, add_res);
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_smalln_];
            bind_buffers(enc, {w.w, w.s, w.b, buf_q4_x_f16_, {y_buf, y_off}});
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), ceil_div(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }

    // The tiled and m8 kernels require K to be a multiple of 64 (Q8_G64) or 32 (BF16).
    const bool is_bf16 = (w.kind == LinKind::BF16);
    const bool k_ok_tiled = is_bf16 ? ((w.in_dim % 32u) == 0u) : ((w.in_dim % 64u) == 0u);
    id pso = nil;
    MTLSize grid, tg;
    if (M > 8u && k_ok_tiled) {
        pso  = is_bf16 ? pso_qmm_bf16_tiled_ : pso_qmm_q8_tiled_;
        grid = MTLSizeMake(ceil_div(w.out_dim, 32u), ceil_div(M, 32u), 1);
        tg   = MTLSizeMake(128, 1, 1);
    } else if (M > 1u && k_ok_tiled) {
        pso  = is_bf16 ? pso_qmm_bf16_b4_ : pso_qmm_q8_b4_;
        grid = MTLSizeMake(ceil_div(w.out_dim, 32u), ceil_div(M, 8u), 1);
        tg   = MTLSizeMake(128, 1, 1);
    } else {
        pso  = is_bf16 ? pso_qmm_bf16_ : pso_qmm_q8_;
        grid = MTLSizeMake(ceil_div(w.out_dim, 16u), M, 1);
        tg   = MTLSizeMake(32, 4, 1);
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    if (is_bf16) {
        bind_buffers(enc, {w.w, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:3];
    } else {
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
    }
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void Inkling2Model::encode_bf16_mat(
    id enc_id, const TensorView& w, uint32_t out_dim, uint32_t in_dim,
    id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    LinearWeight lw{LinKind::BF16, w, {}, {}, out_dim, in_dim};
    encode_linear(enc_id, lw, x_buf, x_off, y_buf, y_off, M, add_res);
}

void Inkling2Model::encode_embed(id enc_id, id tok_buf, id dst_buf, uint32_t M) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t D = static_cast<uint32_t>(hidden_size_);
    if (embed_.kind == LinKind::BF16) {
        InkEmbedParams ep{M, D, rms_eps_, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_embed_];
        bind_buffers(enc, {embed_.w, embed_norm_, tok_buf, dst_buf});
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (embed_.kind == LinKind::Q4_G64) {
        EmbedParams ep{M, D, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_q4_];
        bind_buffers(enc, {embed_.w, embed_.s, embed_.b, tok_buf, buf_q_in_});
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_rmsnorm(enc, buf_q_in_, 0, embed_norm_, dst_buf, 0, M);
    } else {
        throw std::runtime_error("Inkling2Model: unsupported embed.weight quantization (expected BF16 or Q4_G64)");
    }
}

void Inkling2Model::encode_unembed_softcap_argmax(
    id enc_id, id src_buf, size_t src_off, id logits_buf, id argmax_dst, size_t argmax_dst_off, uint32_t M, bool do_argmax
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t V = static_cast<uint32_t>(unpadded_vocab_size_);
    LinearWeight unembed_unpadded = unembed_;
    unembed_unpadded.out_dim = V;
    encode_linear(enc, unembed_unpadded, src_buf, src_off, logits_buf, 0, M);
    barrier();

    if (logit_softcap_ > 0.0f) {
        const uint32_t total_logits = M * V;
        SoftcapParams sc{total_logits, logit_softcap_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_softcap_];
        [enc setBuffer:(id<MTLBuffer>)logits_buf offset:0 atIndex:0];
        [enc setBytes:&sc length:sizeof(sc) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(total_logits, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }
    if (do_argmax) {
        const uint32_t n_tg = 128u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
        bind_buffers(enc, {logits_buf, buf_argmax_parts_});
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
        bind_buffers(enc, {buf_argmax_parts_, {argmax_dst, argmax_dst_off}});
        [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void Inkling2Model::encode_copy(id enc_id, id src, size_t src_off, id dst, size_t dst_off, uint32_t count) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Inkling2Model::encode_rmsnorm(id enc_id, id x_buf, size_t x_off, const TensorView& w, id y_buf, size_t y_off, uint32_t M) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
    bind_buffers(enc, {{x_buf, x_off}, w, {y_buf, y_off}});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Inkling2Model::encode_chunk(
    id enc_id, int M_int, int start_pos, bool compute_logits, bool compute_argmax,
    bool verify_all_logits, bool save_conv_tape, bool capture_mtp
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    uint32_t M = static_cast<uint32_t>(M_int);
    uint32_t D = static_cast<uint32_t>(hidden_size_);
    uint32_t MD = M * D;
    size_t MD_bytes = static_cast<size_t>(MD) * sizeof(float);
    uint32_t closed_stride = static_cast<uint32_t>(chunk_size_) * D;
    size_t closed_stride_bytes = static_cast<size_t>(closed_stride) * sizeof(float);
    float inv_sqrt_D = 1.0f / std::sqrt(static_cast<float>(D));
    float inv_sqrt_5 = 1.0f / std::sqrt(5.0f);
    float inv_sqrt_9 = 1.0f / 3.0f;

    // 1. Embedding + embed_norm
    encode_embed(enc, buf_token_ids_, buf_x_, M);
    barrier();

    int n_closed = 0;
    int entry_n_closed = 0;
    int msg_bank_count = 0;

    // 2. Run every visit in visit_order_.
    for (size_t visit = 0; visit < visit_order_.size(); ++visit) {
        int lidx = visit_order_[visit];
        const LayerWeights& lw = layers_[lidx];
        const VisitState& vs = visit_states_[visit];

        // Loop pass boundary. The copies in each group are independent, so one barrier follows the group.
        if (lidx == core_start_) {
            if (static_cast<int>(visit) == core_start_) {
                encode_copy(enc, buf_x_, 0, buf_entry_x_, 0, MD);
                entry_n_closed = n_closed;
                for (int b = 0; b < n_closed; ++b) {
                    encode_copy(enc, buf_closed_, b * closed_stride_bytes,
                                buf_entry_closed_, b * closed_stride_bytes, MD);
                }
                msg_bank_count = 0;
                barrier();
            } else {
                msg_bank_count = 0;
                for (int b = entry_n_closed + 1; b < n_closed; ++b) {
                    encode_copy(enc, buf_closed_, b * closed_stride_bytes,
                                buf_msg_bank_, msg_bank_count * closed_stride_bytes, MD);
                    ++msg_bank_count;
                }
                encode_copy(enc, buf_x_, 0, buf_msg_bank_, msg_bank_count * closed_stride_bytes, MD);
                ++msg_bank_count;
                barrier();

                encode_copy(enc, buf_entry_x_, 0, buf_x_, 0, MD);
                n_closed = entry_n_closed;
                for (int b = 0; b < entry_n_closed; ++b) {
                    encode_copy(enc, buf_entry_closed_, b * closed_stride_bytes,
                                buf_closed_, b * closed_stride_bytes, MD);
                }
                barrier();
            }
        }

        // Capture the hidden state before this visit for the MTP drafter (target_layer_ids, default [5, 23, 41, 48]).
        if (capture_mtp) {
            for (int c = 0; c < 4; ++c) {
                if (static_cast<int>(visit) == target_capture_ids_[c]) {
                    encode_copy(enc, buf_x_, 0, buf_mtp_cap_[c], 0, MD);
                }
            }
        }

        // Cross-pass message retrieval into buf_msg_out_. It can run concurrently with the attn_res dispatch below.
        bool has_messages = (lidx >= core_start_ && lidx < core_end_ && msg_bank_count > 0);
        if (has_messages) {
            AttnResParams mp{M, D, static_cast<uint32_t>(msg_bank_count), 0u, 4u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_];
            bind_buffers(enc, {buf_msg_bank_, buf_x_, msg_queries_buf_[lidx - core_start_], buf_msg_out_});
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Attention input through the block attention residual. A sliding layer without messages uses the kernel
        // variant that also applies the norm.
        bool shared_qkv_in = false;
        if (lidx == 0) {
            if (has_messages) {
                // core_start_ == 0, pass 1 or later: wait for buf_msg_out_, then run the fused controllers on buf_x_.
                barrier();
                id dst_bufs[3] = {buf_q_in_, buf_k_in_, buf_v_in_};
                const TensorView* norms[3] = {
                    lw.is_sliding ? &lw.attn_norm : &lw.q_input_norm,
                    lw.is_sliding ? &lw.attn_norm : &lw.k_input_norm,
                    lw.is_sliding ? &lw.attn_norm : &lw.v_input_norm
                };
                CtrlParams cp{M, D, static_cast<uint32_t>(gate_rank_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_fused_];
                for (int s = 0; s < 3; ++s) {
                    bind_buffers(enc, {buf_x_, {buf_msg_out_, s * MD_bytes}, lw.ctrl[s].down, lw.ctrl[s].forget,
                                       lw.ctrl[s].gain, {norms[s]->buffer, norms[s]->offset}, dst_bufs[s]});
                    [enc setBytes:&cp length:sizeof(cp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            } else if (lw.is_sliding) {
                encode_rmsnorm(enc, buf_x_, 0, lw.attn_norm, buf_q_in_, 0, M);
                shared_qkv_in = true;
                barrier();
            } else {
                encode_rmsnorm(enc, buf_x_, 0, lw.q_input_norm, buf_q_in_, 0, M);
                encode_rmsnorm(enc, buf_x_, 0, lw.k_input_norm, buf_k_in_, 0, M);
                encode_rmsnorm(enc, buf_x_, 0, lw.v_input_norm, buf_v_in_, 0, M);
                barrier();
            }
        } else if (lw.is_sliding && !has_messages) {
            AttnResParams ap{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_norm1_];
            bind_buffers(enc, {buf_closed_, buf_x_, lw.attn_query, buf_q_in_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.attn_norm.buffer offset:lw.attn_norm.offset atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            shared_qkv_in = true;
            barrier();
        } else {
            uint32_t n_q = lw.is_sliding ? 1u : 3u;
            AttnResParams ap{M, D, static_cast<uint32_t>(n_closed), 1u, n_q, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_];
            bind_buffers(enc, {buf_closed_, buf_x_, lw.attn_query, buf_read_out_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            size_t src_off[3] = {
                0,
                lw.is_sliding ? 0 : (1 * MD_bytes),
                lw.is_sliding ? 0 : (2 * MD_bytes)
            };
            id dst_bufs[3] = {buf_q_in_, buf_k_in_, buf_v_in_};
            const TensorView* norms[3] = {
                lw.is_sliding ? &lw.attn_norm : &lw.q_input_norm,
                lw.is_sliding ? &lw.attn_norm : &lw.k_input_norm,
                lw.is_sliding ? &lw.attn_norm : &lw.v_input_norm
            };
            if (has_messages) {
                // The three fused controller + RMSNorm dispatches write separate buffers and can run concurrently.
                CtrlParams cp{M, D, static_cast<uint32_t>(gate_rank_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_fused_];
                for (int s = 0; s < 3; ++s) {
                    bind_buffers(enc, {{buf_read_out_, src_off[s]}, {buf_msg_out_, s * MD_bytes}, lw.ctrl[s].down,
                                       lw.ctrl[s].forget, lw.ctrl[s].gain, {norms[s]->buffer, norms[s]->offset},
                                       dst_bufs[s]});
                    [enc setBytes:&cp length:sizeof(cp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            } else {
                // Global layer without messages: the three RMSNorms can run concurrently.
                for (int s = 0; s < 3; ++s) {
                    encode_rmsnorm(enc, buf_read_out_, src_off[s], *norms[s], dst_bufs[s], 0, M);
                }
                barrier();
            }
        }

        id k_in_buf = shared_qkv_in ? buf_q_in_ : buf_k_in_;
        id v_in_buf = shared_qkv_in ? buf_q_in_ : buf_v_in_;

        // The six attention projections, and the dynamic conv weight projections on global layers, share no outputs
        // and can run concurrently.
        encode_linear(enc, lw.wq_du,     buf_q_in_, 0, buf_q_lin_, 0, M);
        encode_linear(enc, lw.wr_du,     buf_q_in_, 0, buf_r_lin_, 0, M);
        encode_linear(enc, lw.sink_proj, buf_q_in_, 0, buf_sink_,  0, M);
        encode_linear(enc, lw.gate_attn, buf_q_in_, 0, buf_gate_,  0, M);
        encode_linear(enc, lw.wk_dv,     k_in_buf,  0, buf_k_lin_, 0, M);
        encode_linear(enc, lw.wv_dv,     v_in_buf,  0, buf_v_lin_, 0, M);
        if (!lw.is_sliding) {
            encode_bf16_mat(enc, lw.k_sconv_dyn_proj, static_cast<uint32_t>(num_kv_heads_ * 4), D,
                            k_in_buf, 0, buf_dyn_w_k_, 0, M);
            encode_bf16_mat(enc, lw.v_sconv_dyn_proj, static_cast<uint32_t>(num_kv_heads_ * 4), D,
                            v_in_buf, 0, buf_dyn_w_v_, 0, M);
        }
        barrier();

        // The K/V short convs and the Q/rel head prep read separate inputs and can run concurrently.
        uint32_t kv_dim = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
        InkAttnParams ap{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(d_rel_), static_cast<uint32_t>(rel_extent_),
            lw.is_sliding ? static_cast<uint32_t>(sliding_window_) : 0u,
            static_cast<uint32_t>(start_pos), static_cast<uint32_t>(start_pos + M_int),
            static_cast<uint32_t>(vs.kv_cap),
            qk_clip_, rel_clip_, log_alpha_, log_floor_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u
        };

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_q_rel_prep_];
        bind_buffers(enc, {buf_q_lin_, lw.q_scale, buf_r_lin_, lw.r_scale, buf_q_ready_, buf_r_ready_});
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (lw.is_sliding) {
            SconvParams sp{M, kv_dim, static_cast<uint32_t>(num_kv_heads_), 0u, inv_sqrt_5, save_conv_tape ? 1u : 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_];
            bind_buffers(enc, {buf_k_lin_, lw.k_sconv_w, vs.conv_k, buf_x_, buf_k_conv_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_k : vs.conv_k) offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bind_buffers(enc, {buf_v_lin_, lw.v_sconv_w, vs.conv_v, buf_x_, buf_v_conv_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_v : vs.conv_v) offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            SconvParams sp{M, kv_dim, static_cast<uint32_t>(num_kv_heads_), 0u, inv_sqrt_9, save_conv_tape ? 1u : 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_dy_];
            bind_buffers(enc, {buf_k_lin_, lw.k_sconv_w, vs.conv_k});
            [enc setBuffer:(id<MTLBuffer>)buf_k_conv_ offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_k : vs.conv_k) offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_dyn_w_k_ offset:0 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bind_buffers(enc, {buf_v_lin_, lw.v_sconv_w, vs.conv_v});
            [enc setBuffer:(id<MTLBuffer>)buf_v_conv_ offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_v : vs.conv_v) offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_dyn_w_v_ offset:0 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        // KV prep and the relative bias profiles can run concurrently. Profiles cover min(rel_extent, kv_len) lags.
        {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_kv_prep_];
            bind_buffers(enc, {buf_k_conv_, buf_v_conv_, vs.k_cache, vs.v_cache});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            uint32_t active_dist = std::min<uint32_t>(rel_extent_, ap.kv_len);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_rel_prof_];
            bind_buffers(enc, {buf_r_ready_, lw.rel_basis, buf_profiles_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(active_dist, num_heads_, M)
                threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(64u, active_dist), 4, 1)];
            barrier();

            // GQA attention with relative bias, sink and output gate
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_];
            bind_buffers(enc, {buf_q_ready_, buf_profiles_, buf_sink_, buf_gate_, vs.k_cache, vs.v_cache,
                               buf_attn_out_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(num_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier();
        }

        encode_linear(enc, lw.wo_ud, buf_attn_out_, 0, buf_proj_out_, 0, M);
        barrier();

        // Post-attention short conv and, on a block boundary, the copy of x into buf_closed_. The two are independent.
        {
            SconvParams sp{M, D, 1u, lw.is_boundary ? 0u : 1u, inv_sqrt_5, save_conv_tape ? 1u : 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_];
            bind_buffers(enc, {buf_proj_out_, lw.attn_sconv_w, vs.conv_attn, buf_x_, buf_residual_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_attn : vs.conv_attn) offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (lw.is_boundary) {
                encode_copy(enc, buf_x_, 0, buf_closed_, n_closed * closed_stride_bytes, MD);
                ++n_closed;
            }
            barrier();
        }

        // MLP input through the block attention residual, with the norm in the same kernel when there are no messages.
        if (!has_messages) {
            AttnResParams mp{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_norm1_];
            bind_buffers(enc, {buf_closed_, buf_residual_, lw.mlp_query, buf_ffn_in_});
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.mlp_norm.buffer offset:lw.mlp_norm.offset atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        } else {
            AttnResParams mp{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_];
            bind_buffers(enc, {buf_closed_, buf_residual_, lw.mlp_query, buf_read_out_});
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            CtrlParams cp{M, D, static_cast<uint32_t>(gate_rank_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_ctrl_fused_];
            bind_buffers(enc, {buf_read_out_, {buf_msg_out_, 3 * MD_bytes}, lw.ctrl[3].down, lw.ctrl[3].forget,
                               lw.ctrl[3].gain, lw.mlp_norm, buf_ffn_in_});
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // Sparse MoE. The router matmul and the NVFP4/MXFP8 activation quantization can run concurrently.
        {
            auto encode_act_quant = [&](id src_buf, id dst_buf, id outer_buf, uint32_t rows, uint32_t width) -> id {
                if (!exact_nvfp4_act_) return src_buf;
                ActQuantParams aq{rows, width};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lw.is_mxfp8 ? pso_ink_mxfp8_act_q_ : pso_ink_act_q_)];
                bind_buffers(enc, {src_buf, dst_buf});
                [enc setBytes:&aq length:sizeof(aq) atIndex:2];
                if (!lw.is_mxfp8) [enc setBuffer:(id<MTLBuffer>)outer_buf offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return dst_buf;
            };

            encode_bf16_mat(enc, lw.router_w, static_cast<uint32_t>(num_experts_), D,
                            buf_ffn_in_, 0, buf_router_logits_, 0, M);
            id w13_x_buf = encode_act_quant(buf_ffn_in_, buf_ffn_q_, buf_ffn_outer_, M, D);
            barrier();

            RouterParams rp{M, D, static_cast<uint32_t>(num_experts_), static_cast<uint32_t>(top_k_), route_scale_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_router_sel_];
            bind_buffers(enc, {buf_router_logits_, lw.router_bias, buf_top_idx_, buf_top_w_});
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            MoeNvfp4Params mp{M, D, static_cast<uint32_t>(moe_inter_), static_cast<uint32_t>(top_k_),
                              gate_softcap_, up_softcap_, exact_nvfp4_act_ ? 1u : 0u};
            const uint32_t n_slots = M * static_cast<uint32_t>(top_k_);
            if (M >= 4u) {
                MoeGroupParams gp{n_slots, static_cast<uint32_t>(num_experts_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_sort_];
                bind_buffers(enc, {buf_top_idx_, buf_moe_exp_cnt_, buf_moe_exp_off_, buf_moe_sorted_});
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lw.is_mxfp8 ? pso_ink_moe_mxfp8_w13_grp_ : pso_ink_moe_w13_grp_)];
                bind_buffers(enc, {lw.w13_w, lw.w13_scale, w13_x_buf, buf_moe_exp_cnt_, buf_moe_exp_off_,
                                   buf_moe_sorted_, buf_moe_mid_});
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                if (!lw.is_mxfp8) bind_buffers(enc, {lw.w13_amax, lw.w13_denom, buf_ffn_outer_}, 8);
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(2u * moe_inter_, 32u), num_experts_, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                id w2_mid_buf = encode_act_quant(buf_moe_mid_, buf_moe_mid_q_, buf_moe_mid_outer_,
                                                 n_slots, static_cast<uint32_t>(moe_inter_));
                if (exact_nvfp4_act_) barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lw.is_mxfp8 ? pso_ink_moe_mxfp8_w2_grp_ : pso_ink_moe_w2_grp_)];
                bind_buffers(enc, {lw.w2_w, lw.w2_scale, w2_mid_buf, buf_top_w_, buf_moe_exp_cnt_, buf_moe_exp_off_,
                                   buf_moe_sorted_, buf_moe_slot_out_});
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                if (!lw.is_mxfp8) bind_buffers(enc, {lw.w2_amax, lw.w2_denom, buf_moe_mid_outer_}, 9);
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 32u), num_experts_, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_moe_reduce_];
                bind_buffers(enc, {buf_moe_slot_out_, buf_moe_out_});
                [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lw.is_mxfp8 ? pso_ink_moe_mxfp8_w13_ : pso_ink_moe_w13_)];
                bind_buffers(enc, {lw.w13_w, lw.w13_scale, w13_x_buf, buf_top_idx_, buf_moe_mid_});
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                if (!lw.is_mxfp8) bind_buffers(enc, {lw.w13_amax, lw.w13_denom, buf_ffn_outer_}, 6);
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(moe_inter_, 16u), n_slots, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                id w2_mid_buf = encode_act_quant(buf_moe_mid_, buf_moe_mid_q_, buf_moe_mid_outer_,
                                                 n_slots, static_cast<uint32_t>(moe_inter_));
                if (exact_nvfp4_act_) barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lw.is_mxfp8 ? pso_ink_moe_mxfp8_w2_ : pso_ink_moe_w2_)];
                bind_buffers(enc, {lw.w2_w, lw.w2_scale, w2_mid_buf, buf_top_idx_, buf_top_w_, buf_moe_out_});
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                if (!lw.is_mxfp8) bind_buffers(enc, {lw.w2_amax, lw.w2_denom, buf_moe_mid_outer_}, 7);
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 16u), M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();
            }
        }

        // Post-MLP short conv plus the residual gives the new x.
        {
            SconvParams sp{M, D, 1u, 1u, inv_sqrt_5, save_conv_tape ? 1u : 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_sconv_st_];
            bind_buffers(enc, {buf_moe_out_, lw.mlp_sconv_w, vs.conv_mlp, buf_residual_, buf_x_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)(save_conv_tape ? vs.tape_mlp : vs.conv_mlp) offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    // 3. Final block attention residual and norm, optional MTP capture, unembed.
    if (compute_logits || capture_mtp) {
        {
            AttnResParams fp{M, D, static_cast<uint32_t>(n_closed), 1u, 1u, closed_stride, rms_eps_, inv_sqrt_D};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ink_attn_res_norm1_];
            bind_buffers(enc, {buf_closed_, buf_x_, output_query_, buf_read_out_});
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (capture_mtp) {
            bool copied_final = false;
            for (int c = 0; c < 4; ++c) {
                if (target_capture_ids_[c] == static_cast<int>(visit_order_.size())) {
                    encode_copy(enc, buf_read_out_, 0, buf_mtp_cap_[c], 0, MD);
                    copied_final = true;
                }
            }
            if (copied_final) barrier();
        }

        if (verify_all_logits) {
            encode_unembed_softcap_argmax(enc, buf_read_out_, 0, buf_mtp_verify_logits_,
                                          buf_argmax_out_, 0, M, /*do_argmax=*/true);
        } else if (compute_logits) {
            const size_t last_off = static_cast<size_t>(M - 1u) * D * sizeof(float);
            encode_unembed_softcap_argmax(enc, buf_read_out_, last_off, buf_logits_,
                                          buf_argmax_out_, 0, 1u, compute_argmax);
        }
    }
}

void Inkling2Model::encode_mtp_observe(id enc_id, int M_int, int start_pos) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    uint32_t M = static_cast<uint32_t>(M_int);
    uint32_t D = static_cast<uint32_t>(hidden_size_);
    uint32_t kv_dim = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    for (int b = 0; b < mtp_num_layers_; ++b) {
        const DraftBlockWeights& bw = mtp_blocks_[b];
        const DraftBlockState& bs = mtp_states_[b];

        MtpMixParams mp{M, D, 0u, rms_eps_, mtp_blend_[b][0], mtp_blend_[b][1], mtp_blend_[b][2], mtp_blend_[b][3]};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_mix_norm_];
        bind_buffers(enc, {buf_mtp_cap_[0], buf_mtp_cap_[1], buf_mtp_cap_[2], buf_mtp_cap_[3], bw.dflare_norm,
                           buf_mtp_mix_});
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_bf16_mat(enc, bw.k_proj_ctx, kv_dim, D, buf_mtp_mix_, 0, buf_k_lin_, 0, M);
        encode_bf16_mat(enc, bw.v_proj_ctx, kv_dim, D, buf_mtp_mix_, 0, buf_v_lin_, 0, M);
        barrier();

        MtpAttnParams ap{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(start_pos),
            static_cast<uint32_t>(start_pos + M_int), static_cast<uint32_t>(bs.kv_cap),
            bs.is_sliding ? static_cast<uint32_t>(sliding_window_) : 0u,
            rms_eps_, mtp_rope_theta_, attn_scale
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_k_rope_];
        bind_buffers(enc, {buf_k_lin_, buf_v_lin_, bw.k_norm_ctx, bs.k_cache, bs.v_cache});
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    }

    // The Markov context uses only the last committed row (M - 1).
    MtpMixParams mmp{1u, D, M - 1u, rms_eps_, mtp_blend_[3][0], mtp_blend_[3][1], mtp_blend_[3][2], mtp_blend_[3][3]};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_mix_norm_];
    bind_buffers(enc, {buf_mtp_cap_[0], buf_mtp_cap_[1], buf_mtp_cap_[2], buf_mtp_cap_[3], mtp_markov_dflare_norm_,
                       buf_mtp_markov_ctx_});
    [enc setBytes:&mmp length:sizeof(mmp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
}

void Inkling2Model::encode_mtp_propose(id enc_id, int count) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    uint32_t B = static_cast<uint32_t>(mtp_block_size_); // 8
    uint32_t D = static_cast<uint32_t>(hidden_size_);
    uint32_t q_dim = static_cast<uint32_t>(num_heads_ * head_dim_);
    uint32_t kv_dim = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    // 1. Row 0 = embed_norm(embed(anchor)) from buf_mtp_tok_ring_[0], rows 1..7 = mask_embed
    encode_embed(enc, buf_mtp_tok_ring_, buf_mtp_h_, 1u);

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_fill_masks_];
    bind_buffers(enc, {mtp_mask_embed_, buf_mtp_h_});
    [enc setBytes:&D length:sizeof(D) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D, B - 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // 2. Draft blocks, bidirectional over the B rows.
    for (int b = 0; b < mtp_num_layers_; ++b) {
        const DraftBlockWeights& bw = mtp_blocks_[b];
        const DraftBlockState& bs = mtp_states_[b];

        // summed = (b==0) ? h : (h + res) -> buf_mtp_res_, normed -> buf_mtp_normed_
        MtpAddNormParams anp{B, D, (b > 0) ? 1u : 0u, 1u, rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_add_norm_];
        bind_buffers(enc, {buf_mtp_h_, buf_mtp_res_, bw.input_layernorm, buf_mtp_res_, buf_mtp_normed_});
        [enc setBytes:&anp length:sizeof(anp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // Q, K and V projections, which can run concurrently. With B <= 8 rows they take the inkling_qmm_bf16_m8 path.
        encode_bf16_mat(enc, bw.q_proj, q_dim, D, buf_mtp_normed_, 0, buf_q_lin_, 0, B);
        encode_bf16_mat(enc, bw.k_proj, kv_dim, D, buf_mtp_normed_, 0, buf_k_lin_, 0, B);
        encode_bf16_mat(enc, bw.v_proj, kv_dim, D, buf_mtp_normed_, 0, buf_v_lin_, 0, B);
        barrier();

        MtpAttnParams ap{
            B, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(mtp_pos_),
            static_cast<uint32_t>(mtp_pos_), static_cast<uint32_t>(bs.kv_cap),
            bs.is_sliding ? static_cast<uint32_t>(sliding_window_) : 0u,
            rms_eps_, mtp_rope_theta_, attn_scale
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_qkv_prep_];
        bind_buffers(enc, {buf_q_lin_, buf_k_lin_, buf_v_lin_, bw.q_norm, bw.k_norm, buf_q_ready_, buf_mtp_k_self_,
                           buf_mtp_v_self_});
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(num_heads_ + num_kv_heads_, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_attn_];
        bind_buffers(enc, {buf_q_ready_, bs.k_cache, bs.v_cache, buf_mtp_k_self_, buf_mtp_v_self_, buf_attn_out_});
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_heads_, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        // summed += o_proj(attn)
        encode_bf16_mat(enc, bw.o_proj, D, q_dim, buf_attn_out_, 0, buf_mtp_res_, 0, B, true);
        barrier();

        // SwiGLU MLP -> buf_mtp_h_ (residual stays in buf_mtp_res_)
        encode_rmsnorm(enc, buf_mtp_res_, 0, bw.post_attn_layernorm, buf_mtp_normed_, 0, B);
        barrier();

        encode_bf16_mat(enc, bw.gate_proj, static_cast<uint32_t>(mtp_inter_), D, buf_mtp_normed_, 0, buf_mtp_mlp_g_, 0, B);
        encode_bf16_mat(enc, bw.up_proj,   static_cast<uint32_t>(mtp_inter_), D, buf_mtp_normed_, 0, buf_mtp_mlp_u_, 0, B);
        barrier();

        uint32_t n_mlp = B * static_cast<uint32_t>(mtp_inter_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_];
        bind_buffers(enc, {buf_mtp_mlp_g_, buf_mtp_mlp_u_, buf_mtp_mlp_g_});
        [enc setBytes:&n_mlp length:sizeof(n_mlp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_mlp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_bf16_mat(enc, bw.down_proj, D, static_cast<uint32_t>(mtp_inter_), buf_mtp_mlp_g_, 0, buf_mtp_h_, 0, B, false);
        barrier();
    }

    // 3. Final output norm: rms_norm(h + res, norm.weight) -> buf_mtp_normed_[0..7, D]
    {
        MtpAddNormParams fnp{B, D, 1u, 0u, rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_add_norm_];
        bind_buffers(enc, {buf_mtp_h_, buf_mtp_res_, mtp_output_norm_, buf_mtp_res_, buf_mtp_normed_});
        [enc setBytes:&fnp length:sizeof(fnp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    // 4. Markov RNN head: writes `count` draft tokens to buf_mtp_tok_ring_[1..count], with no CPU readback in between.
    const uint32_t rank = static_cast<uint32_t>(mtp_markov_rank_);
    const uint32_t rnn_in_dim = 2u * rank + 2u * D;
    const uint32_t V = static_cast<uint32_t>(unpadded_vocab_size_);
    const uint32_t markov_V = mtp_markov_w1_.shape.empty()
        ? V : std::min<uint32_t>(static_cast<uint32_t>(vocab_size_), static_cast<uint32_t>(mtp_markov_w1_.shape[0]));

    for (int s = 0; s < count; ++s) {
        uint32_t step_u = static_cast<uint32_t>(s);
        MarkovPrepParams mpp{rank, D, step_u, step_u, markov_V, static_cast<uint32_t>(mtp_block_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_markov_prep_];
        bind_buffers(enc, {buf_mtp_rnn_state_, mtp_markov_w1_, buf_mtp_tok_ring_, buf_mtp_normed_, buf_mtp_markov_ctx_,
                           buf_mtp_rnn_in_});
        [enc setBytes:&mpp length:sizeof(mpp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(rnn_in_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_bf16_mat(enc, mtp_markov_rnn_w_, 3u * rank, rnn_in_dim, buf_mtp_rnn_in_, 0, buf_mtp_rnn_out_, 0, 1u);
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_markov_gate_];
        bind_buffers(enc, {buf_mtp_rnn_out_, mtp_markov_rnn_b_, buf_mtp_rnn_state_, buf_mtp_signal_});
        [enc setBytes:&rank length:sizeof(rank) atIndex:4];
        [enc setBytes:&step_u length:sizeof(step_u) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // logits = unembed @ (h[s+1] + hidden_out.weight @ signal + hidden_out.bias)
        encode_bf16_mat(enc, mtp_markov_hid_w_, D, rank, buf_mtp_signal_, 0, buf_proj_out_, 0, 1u);
        barrier();

        size_t h_step_off = static_cast<size_t>(s + 1) * D * sizeof(float);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_add_h_bias_];
        bind_buffers(enc, {{buf_mtp_normed_, h_step_off}, buf_proj_out_, mtp_markov_hid_b_, buf_mtp_eff_h_});
        [enc setBytes:&D length:sizeof(D) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_unembed_softcap_argmax(enc, buf_mtp_eff_h_, 0, buf_logits_,
                                      buf_mtp_tok_ring_, static_cast<size_t>(s + 1) * sizeof(uint32_t), 1u, true);
        barrier();
    }
}

void Inkling2Model::rollback_conv_tapes(int kept_minus_one) {
    if (kept_minus_one < 0) return;
    size_t kv_bytes = 3ull * static_cast<size_t>(num_kv_heads_ * head_dim_) * sizeof(float);
    size_t d_bytes  = 3ull * static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t kv_off = static_cast<size_t>(kept_minus_one) * kv_bytes;
    size_t d_off  = static_cast<size_t>(kept_minus_one) * d_bytes;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (const auto& vs : visit_states_) {
            [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_k    sourceOffset:kv_off toBuffer:(id<MTLBuffer>)vs.conv_k    destinationOffset:0 size:kv_bytes];
            [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_v    sourceOffset:kv_off toBuffer:(id<MTLBuffer>)vs.conv_v    destinationOffset:0 size:kv_bytes];
            [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_attn sourceOffset:d_off  toBuffer:(id<MTLBuffer>)vs.conv_attn destinationOffset:0 size:d_bytes];
            [blit copyFromBuffer:(id<MTLBuffer>)vs.tape_mlp  sourceOffset:d_off  toBuffer:(id<MTLBuffer>)vs.conv_mlp  destinationOffset:0 size:d_bytes];
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal Inkling conv rollback error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
}

const float* Inkling2Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (n_tokens > max_seq_len_ - pos_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }

    auto t0 = std::chrono::steady_clock::now();
    bool completed = false;
    struct ForwardGuard {
        Inkling2Model* self;
        bool* ok;
        ~ForwardGuard() {
            if (!*ok) {
                try { self->reset(); } catch (...) {}
            }
        }
    } guard{this, &completed};
    int offset = 0;
    while (offset < n_tokens) {
        int m = std::min(chunk_size_, n_tokens - offset);
        bool is_last = (offset + m == n_tokens);
        int* dst_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        for (int i = 0; i < m; ++i) {
            int tid = tokens[offset + i];
            dst_ids[i] = (tid >= 0 && tid < vocab_size_) ? tid : 0;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, mtp_loaded_);
            if (mtp_loaded_) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_mtp_observe(enc, m, pos_);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal command buffer error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        token_history_.insert(token_history_.end(), tokens + offset, tokens + offset + m);
        pos_ += m;
        if (mtp_loaded_) mtp_pos_ += m;
        offset += m;
    }
    completed = true;

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = n_tokens;
    }
    if (out_argmax) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int Inkling2Model::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    forward(&token, 1, &next_tok, stats);
    return next_tok;
}

void Inkling2Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    int K = mtp_depth_; // 1..3 draft tokens; the verify chunk has M = K + 1 <= 4 rows
    if (max_spec_tokens_ > 0) {
        K = std::min(K, max_spec_tokens_ - 1);
    }
    const int rem_seq = max_seq_len_ - pos_;
    if (rem_seq > 1) {
        K = std::min(K, rem_seq - 1);
    } else {
        K = 0;
    }
    if (!mtp_loaded_ || K <= 0 || K + 1 > rem_seq) {
        int nxt = forward_greedy(anchor_token, stats);
        out_tokens.push_back(nxt);
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    bool completed = false;
    struct ForwardGuard {
        Inkling2Model* self;
        bool* ok;
        ~ForwardGuard() {
            if (!*ok) {
                try { self->reset(); } catch (...) {}
            }
        }
    } guard{this, &completed};
    int M = K + 1;
    int pre_pos = pos_;

    uint32_t* ring = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_mtp_tok_ring_ contents]);
    int safe_anchor = (anchor_token >= 0 && anchor_token < vocab_size_) ? anchor_token : 0;
    ring[0] = static_cast<uint32_t>(safe_anchor);

    // The drafter propose (draft blocks and K Markov steps) and the M-token verify run in one command buffer.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_mtp_propose(enc, K);
        [enc endEncoding];

        // Blit copy: token ids are integers, and a float copy kernel under fast-math may not preserve their bits.
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_tok_ring_ sourceOffset:0
                    toBuffer:(id<MTLBuffer>)buf_token_ids_ destinationOffset:0
                        size:static_cast<size_t>(M) * sizeof(uint32_t)];
        [blit endEncoding];

        id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_chunk(enc2, M, pre_pos, true, true, true, true, true);
        [enc2 endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal Inkling MTP error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    // Greedy verification via shared SpecRunner: accept drafts while matching target argmax, stopping at EOS.
    const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
    int verify_toks[8];
    for (int j = 0; j < M && j < 8; ++j) verify_toks[j] = static_cast<int>(ring[j]);
    const spec::LinearVerifyOutcome vo = spec::verify_greedy_linear(
        K, verify_toks, preds, info_.eos_token_ids, out_tokens);
    const int accepted = vo.accepted;
    const bool hit_eos = vo.hit_eos;

    // Defect #13: verify_greedy_linear always consumes (accepted + 1) rows (anchor + accepted drafts),
    // including when ending on an agreed EOS token; kept is always >= 1 so kept - 1 never underflows.
    const int kept = accepted + 1;
    (void)hit_eos;
    // The sliding KV ring has slack beyond the window (see sliding_ring_cap), so the rejected rows did not overwrite
    // slots inside it. Only the conv states need a rollback when kept < M. The drafter then observes the kept rows.
    if (kept < M) {
        rollback_conv_tapes(kept - 1);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_mtp_observe(enc, kept, pre_pos);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal Inkling MTP observe error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    token_history_.insert(token_history_.end(), verify_toks, verify_toks + kept);
    pos_ = pre_pos + kept;
    mtp_pos_ = pre_pos + kept;
    completed = true;

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = kept;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = K;
    }
}

bool Inkling2Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    const size_t total_state = compute_state_bytes(pos_, mtp_pos_);

    PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE3", 8);
    hdr.model_hash = compute_model_hash(info_);
    hdr.pos = static_cast<uint32_t>(pos_);
    hdr.reserved = mtp_loaded_ ? (0x80000000u | static_cast<uint32_t>(mtp_pos_)) : 0u;
    hdr.state_bytes = total_state;
    const MultimodalCacheMeta meta{0, 0u};
    const std::vector<uint64_t> no_images;
    MicacheV3Ext v3_ext{};
    v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

    const auto mem_budgets = MemoryGovernor::compute_budgets(ctx_.recommended_max_working_set_size());
    const size_t staging_cap = std::max<size_t>(mem_budgets.micache_staging_bytes, 4ull << 20u);

    static std::atomic<uint64_t> ink_tmp_seq{0};
    const uint64_t tmp_seq = ink_tmp_seq.fetch_add(1u, std::memory_order_relaxed);

    if (total_state > staging_cap) {
        state_io::MicacheStreamWriter writer;
        if (!writer.open(path, tmp_seq)) return false;
        uint64_t v3_ext_off = 0, state_base_off = 0;
        if (!writer.write_v3_prefix(hdr, tokens, meta, no_images, v3_ext, v3_ext_off, state_base_off)) return false;

        bool ok = true;
        const size_t stage_sz = std::min<size_t>(staging_cap, total_state);
        @autoreleasepool {
            id<MTLBuffer> stage = ctx_.alloc_shared_uninit(stage_sz);
            const uint8_t* sp = static_cast<const uint8_t*>([stage contents]);
            state_io::BlitStreamBatcher batcher(ctx_, stage, sp, stage_sz, writer);

            size_t off = 0;
            for (const auto& vs : visit_states_) {
                if (!ok) break;
                const size_t kv_rows = (vs.is_sliding && pos_ >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos_);
                const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
                ok = batcher.enqueue(vs.k_cache,   kv_sz,         kv_sz,         state_base_off + off); off += kv_sz;
                if (ok) ok = batcher.enqueue(vs.v_cache,   kv_sz,         kv_sz,         state_base_off + off); off += kv_sz;
                if (ok) ok = batcher.enqueue(vs.conv_k,    conv_kv_bytes, conv_kv_bytes, state_base_off + off); off += conv_kv_bytes;
                if (ok) ok = batcher.enqueue(vs.conv_v,    conv_kv_bytes, conv_kv_bytes, state_base_off + off); off += conv_kv_bytes;
                if (ok) ok = batcher.enqueue(vs.conv_attn, conv_d_bytes,  conv_d_bytes,  state_base_off + off); off += conv_d_bytes;
                if (ok) ok = batcher.enqueue(vs.conv_mlp,  conv_d_bytes,  conv_d_bytes,  state_base_off + off); off += conv_d_bytes;
            }
            if (ok && mtp_loaded_) {
                for (const auto& bs : mtp_states_) {
                    if (!ok) break;
                    const size_t kv_rows = (bs.is_sliding && mtp_pos_ >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos_);
                    const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
                    if (kv_sz > 0) {
                        ok = batcher.enqueue(bs.k_cache, kv_sz, kv_sz, state_base_off + off); off += kv_sz;
                        if (ok) ok = batcher.enqueue(bs.v_cache, kv_sz, kv_sz, state_base_off + off); off += kv_sz;
                    }
                }
                if (ok) ok = batcher.enqueue(buf_mtp_markov_ctx_, mctx_sz, mctx_sz, state_base_off + off);
            }
            if (ok) ok = batcher.flush();
        }
        if (!ok) return false;
        return writer.finalize_and_rename(hdr, tokens, meta, no_images, v3_ext, v3_ext_off, state_base_off, total_state);
    }

    @autoreleasepool {
        id<MTLBuffer> stage = ctx_.alloc_shared_uninit(total_state);
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_copy_out(blit, stage, pos_, mtp_pos_);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;

        return state_io::write_micache_v3_atomic(
            path, tmp_seq, hdr, tokens, meta, no_images, v3_ext, [stage contents], total_state, /*log_errors=*/true);
    }
}

bool Inkling2Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    state_io::MicacheMmapReader reader;
    state_io::ParsedMicacheFile pf{};
    if (!reader.open_and_parse(path, compute_model_hash(info_), static_cast<uint32_t>(max_seq_len_),
                               /*require_v3=*/false, /*allow_images=*/false, /*log_errors=*/true, pf)) {
        return false;
    }

    const PrefixCacheHeader& hdr = pf.hdr;
    const bool has_mtp_payload = (hdr.reserved & 0x80000000u) != 0u;
    const uint32_t saved_mtp_pos_u = hdr.reserved & 0x7FFFFFFFu;
    if (has_mtp_payload != mtp_loaded_) return false;
    if (has_mtp_payload && saved_mtp_pos_u != hdr.pos) return false;
    const int saved_mtp_pos = static_cast<int>(saved_mtp_pos_u);

    for (const auto& vs : visit_states_) {
        if (!vs.is_sliding && hdr.pos > static_cast<uint32_t>(vs.kv_cap)) return false;
    }
    if (has_mtp_payload) {
        for (const auto& bs : mtp_states_) {
            if (!bs.is_sliding && saved_mtp_pos_u > static_cast<uint32_t>(bs.kv_cap)) return false;
        }
    }
    const size_t expected_state = compute_state_bytes(static_cast<int>(hdr.pos), saved_mtp_pos);
    if (expected_state == 0 || hdr.state_bytes != expected_state) return false;

    const uint8_t* base = reader.data();
    std::vector<int> loaded_tokens(hdr.pos);
    std::memcpy(loaded_tokens.data(), base + sizeof(PrefixCacheHeader), pf.tok_bytes);

    @autoreleasepool {
        id<MTLBuffer> stage = (pf.data_off % 16u == 0u)
            ? [(id<MTLDevice>)ctx_.device() newBufferWithBytesNoCopy:reader.raw_mapped()
                                                              length:reader.map_len()
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil]
            : nil;
        size_t off = pf.data_off;
        if (!stage) {
            stage = ctx_.alloc_shared_uninit(hdr.state_bytes);
            std::memcpy([stage contents], base + pf.data_off, hdr.state_bytes);
            off = 0;
        }

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_copy_in(blit, stage, off, static_cast<int>(hdr.pos), saved_mtp_pos);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;
    }

    out_tokens = std::move(loaded_tokens);
    token_history_ = out_tokens;
    pos_ = static_cast<int>(hdr.pos);
    mtp_pos_ = (has_mtp_payload && mtp_loaded_) ? saved_mtp_pos : 0;
    return true;
}

size_t Inkling2Model::compute_state_bytes(int pos, int mtp_pos) const {
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t total = 0;
    for (const auto& vs : visit_states_) {
        const size_t kv_rows = (vs.is_sliding && pos >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos);
        total += 2ull * kv_rows * kv_dim * sizeof(uint16_t) + 2ull * conv_kv_bytes + 2ull * conv_d_bytes;
    }
    if (mtp_loaded_) {
        for (const auto& bs : mtp_states_) {
            const size_t kv_rows = (bs.is_sliding && mtp_pos >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos);
            total += 2ull * kv_rows * kv_dim * sizeof(uint16_t);
        }
        total += mctx_sz;
    }
    return total;
}

void Inkling2Model::encode_state_copy_out(id blit_id, id dst_buf, int pos, int mtp_pos) const {
    id<MTLBlitCommandEncoder> blit = blit_id;
    id<MTLBuffer> dst = dst_buf;
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t off = 0;
    for (const auto& vs : visit_states_) {
        const size_t kv_rows = (vs.is_sliding && pos >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos);
        const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
        if (kv_sz > 0) {
            [blit copyFromBuffer:(id<MTLBuffer>)vs.k_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
            [blit copyFromBuffer:(id<MTLBuffer>)vs.v_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
        }
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_k    sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_v    sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_attn sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_d_bytes];  off += conv_d_bytes;
        [blit copyFromBuffer:(id<MTLBuffer>)vs.conv_mlp  sourceOffset:0 toBuffer:dst destinationOffset:off size:conv_d_bytes];  off += conv_d_bytes;
    }
    if (mtp_loaded_) {
        for (const auto& bs : mtp_states_) {
            const size_t kv_rows = (bs.is_sliding && mtp_pos >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos);
            const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
            if (kv_sz > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)bs.k_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
                [blit copyFromBuffer:(id<MTLBuffer>)bs.v_cache sourceOffset:0 toBuffer:dst destinationOffset:off size:kv_sz]; off += kv_sz;
            }
        }
        [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_markov_ctx_ sourceOffset:0 toBuffer:dst destinationOffset:off size:mctx_sz];
    }
}

void Inkling2Model::encode_state_copy_in(id blit_id, id src_buf, size_t base_off, int pos, int mtp_pos) const {
    id<MTLBlitCommandEncoder> blit = blit_id;
    id<MTLBuffer> src = src_buf;
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t conv_kv_bytes = 3ull * kv_dim * sizeof(float);
    const size_t conv_d_bytes  = 3ull * hidden_size_ * sizeof(float);
    const size_t mctx_sz = static_cast<size_t>(hidden_size_) * sizeof(float);
    size_t off = base_off;
    for (const auto& vs : visit_states_) {
        const size_t kv_rows = (vs.is_sliding && pos >= vs.kv_cap) ? static_cast<size_t>(vs.kv_cap) : static_cast<size_t>(pos);
        const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
        if (kv_sz > 0) {
            [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.k_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
            [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.v_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
        }
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_k    destinationOffset:0 size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_v    destinationOffset:0 size:conv_kv_bytes]; off += conv_kv_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_attn destinationOffset:0 size:conv_d_bytes];  off += conv_d_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)vs.conv_mlp  destinationOffset:0 size:conv_d_bytes];  off += conv_d_bytes;
    }
    if (mtp_loaded_) {
        for (const auto& bs : mtp_states_) {
            const size_t kv_rows = (bs.is_sliding && mtp_pos >= bs.kv_cap) ? static_cast<size_t>(bs.kv_cap) : static_cast<size_t>(mtp_pos);
            const size_t kv_sz = kv_rows * kv_dim * sizeof(uint16_t);
            if (kv_sz > 0) {
                [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)bs.k_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
                [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)bs.v_cache destinationOffset:0 size:kv_sz]; off += kv_sz;
            }
        }
        [blit copyFromBuffer:src sourceOffset:off toBuffer:(id<MTLBuffer>)buf_mtp_markov_ctx_ destinationOffset:0 size:mctx_sz];
    }
}

bool Inkling2Model::save_ram_snapshot(const std::vector<int>& tokens,
                                      const std::vector<uint64_t>& image_hashes,
                                      int pin_priority) {
    if (!image_hashes.empty() || pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    const size_t bytes = compute_state_bytes(pos_, mtp_pos_);
    if (bytes == 0) return false;
    const auto budgets = MemoryGovernor::compute_budgets(ctx_.recommended_max_working_set_size());
    if (budgets.snapshot_dirty_cap_bytes == 0u || bytes > budgets.snapshot_dirty_cap_bytes) return false;

    for (auto& s : ram_snapshots_) {
        if (s.valid && s.pos == pos_ && s.tokens == tokens) {
            if (s.state_buf == nil ||
                [(id<MTLBuffer>)s.state_buf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty) {
                state_bank::discard_and_release_buffer(s.state_buf);
                s = RamSnapshot{};
                continue;
            }
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            return true;
        }
    }
    const size_t slot = state_bank::select_capture_slot(
        ram_snapshots_, MAX_RAM_SNAPSHOTS, [](const RamSnapshot& s) { return s.valid; });
    if (ram_snapshots_[slot].valid && ram_snapshots_[slot].pin_priority > pin_priority) return false;
    if (ram_snapshots_[slot].valid) {
        state_bank::discard_and_release_buffer(ram_snapshots_[slot].state_buf);
        ram_snapshots_[slot] = RamSnapshot{};
    }

    @autoreleasepool {
        id buf = ctx_.alloc_private(bytes);
        if (buf == nil) return false;
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_copy_out(blit, buf, pos_, mtp_pos_);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            state_bank::discard_and_release_buffer(buf);
            return false;
        }
        state_bank::mark_buffer_volatile(buf);
        RamSnapshot& s = ram_snapshots_[slot];
        s.tokens = tokens;
        s.pos = pos_;
        s.mtp_pos = mtp_pos_;
        s.state_buf = buf;
        s.state_bytes = bytes;
        s.pin_priority = pin_priority;
        s.last_used_seq = ++ram_snap_seq_;
        s.valid = true;
    }
    return true;
}

int Inkling2Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                             std::vector<int>& out_tokens,
                                             const std::vector<uint64_t>& target_image_hashes,
                                             std::vector<uint64_t>* out_image_hashes) {
    return restore_best_ram_snapshot_impl(target_tokens, out_tokens, target_image_hashes, out_image_hashes,
                                          /*exact_only=*/false);
}

int Inkling2Model::restore_best_ram_snapshot_impl(const std::vector<int>& target_tokens,
                                                  std::vector<int>& out_tokens,
                                                  const std::vector<uint64_t>& target_image_hashes,
                                                  std::vector<uint64_t>* out_image_hashes,
                                                  bool exact_only) {
    if (out_image_hashes) out_image_hashes->clear();
    if (!target_image_hashes.empty() || target_tokens.empty()) return 0;

    std::vector<size_t> cands;
    cands.reserve(ram_snapshots_.size());
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        const RamSnapshot& s = ram_snapshots_[i];
        if (!s.valid || s.state_buf == nil || s.pos <= 0) continue;
        if (exact_only ? (s.pos != static_cast<int>(target_tokens.size()))
                       : (s.pos >= static_cast<int>(target_tokens.size()))) continue;
        if (static_cast<int>(s.tokens.size()) != s.pos) continue;
        if (std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) {
            cands.push_back(i);
        }
    }
    if (cands.empty()) return 0;
    std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
        if (ram_snapshots_[a].pos != ram_snapshots_[b].pos) return ram_snapshots_[a].pos > ram_snapshots_[b].pos;
        return ram_snapshots_[a].last_used_seq > ram_snapshots_[b].last_used_seq;
    });

    int best_slot = -1;
    for (size_t idx : cands) {
        RamSnapshot& cand = ram_snapshots_[idx];
        if (!state_bank::pin_buffer_nonvolatile(cand.state_buf)) {
            cand.state_buf = nil;
            cand.valid = false;
            continue;
        }
        best_slot = static_cast<int>(idx);
        break;
    }
    if (best_slot < 0) return 0;

    RamSnapshot& s = ram_snapshots_[static_cast<size_t>(best_slot)];

    bool ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_copy_in(blit, s.state_buf, 0u, s.pos, s.mtp_pos);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ok = (cb.error == nil && cb.status == MTLCommandBufferStatusCompleted);
    }
    state_bank::mark_buffer_volatile(s.state_buf);
    if (!ok) return 0;

    pos_ = s.pos;
    mtp_pos_ = s.mtp_pos;
    out_tokens = s.tokens;
    token_history_ = s.tokens;
    s.last_used_seq = ++ram_snap_seq_;
    return pos_;
}

void Inkling2Model::clear_ram_snapshots() {
    for (auto& s : ram_snapshots_) {
        state_bank::discard_and_release_buffer(s.state_buf);
        s = RamSnapshot{};
    }
    ram_snapshots_.clear();
}

} // namespace mi
