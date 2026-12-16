#pragma once

// Declarative BlockPlan IR (100% pure C++20; zero ObjC++/Metal headers).
// Describes an arbitrary hybrid/dense LLM layer schedule, normalization/RoPE/MLP conventions,
// and tensor bindings so BlockGraphModel can execute any conforming model family from either
// Safetensors (MLX Q4/Q6/Q8, FP8, MXFP4, HF BF16/F16/F32) or GGUF without per-model boilerplate.

#include "weight_desc.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mi::blocks {

enum class NormKind : uint8_t {
    RMS_DIRECT   = 0, // y = x * inv_rms * w       (Llama, Mistral, Qwen2/3/3.5/3.8 MLX, LFM3)
    RMS_PLUS_ONE = 1  // y = x * inv_rms * (1 + w) (Gemma 2/3)
};

enum class RopeKind : uint8_t {
    NEOX_FULL         = 0, // split-half (j, j + Dh/2) over full Dh
    NEOX_PARTIAL      = 1, // split-half (j, j + rot_dim/2) over leading rot_dim = 2*rope_angles
    ZERO_TAIL_PARTIAL = 2, // split-half (j, j + Dh/2) with inv_freq[j] = theta^(-2j/Dh) for j < rope_angles, else 0 (LFM3)
    INTERLEAVED_NORM  = 3  // adjacent pairs (2j, 2j+1) over rot_dim (GGUF Llama/Mistral native order)
};

enum class SeqMixerKind : uint8_t {
    FULL_ATTENTION    = 0,
    SLIDING_ATTENTION = 1,
    SHORT_CONV        = 2,
    GATED_DELTA_NET   = 3
};

enum class MlpKind : uint8_t {
    SWIGLU     = 0, // silu(gate) * up -> down
    GEGLU      = 1, // gelu_tanh(gate) * up -> down (Gemma 2/3)
    MOE_SWIGLU = 2  // Sparse Mixture-of-Experts SwiGLU + optional shared expert (Qwen3-MoE, Mixtral, Qwen3.5-MoE)
};

enum class ResidualStyle : uint8_t {
    PRE_NORM      = 0, // h += op(norm(h))
    SANDWICH_NORM = 1  // h += post_norm(op(pre_norm(h))) (LFM3, Gemma 2/3)
};

struct LayerWeightNames {
    // Normalization tensors (1D BF16/F32)
    std::string pre_mixer_norm;
    std::string post_mixer_norm; // used when residual == SANDWICH_NORM
    std::string pre_mlp_norm;
    std::string post_mlp_norm;   // used when residual == SANDWICH_NORM

    // Attention projections (prefix without ".weight" for safetensors; full tensor name for GGUF)
    std::string q_proj;
    std::string k_proj;
    std::string v_proj;
    std::string o_proj;

    // Optional attention biases (full tensor name)
    std::string q_bias;
    std::string k_bias;
    std::string v_bias;
    std::string o_bias;

    // Optional QK per-head RMSNorm (full tensor name)
    std::string q_norm;
    std::string k_norm;

    // Optional per-head scalar sigmoid output gate projection (LFM3)
    std::string attn_gate_proj;

    // Short gated depthwise conv1d (LFM3)
    std::string conv_in_proj;
    std::string conv_out_proj;
    std::string conv_weight;
    std::string conv_bias;

    // GatedDeltaNet linear attention (Qwen3.5/3.8, Qwen4)
    std::string gdn_in_qkv;
    std::string gdn_in_z;
    std::string gdn_in_a;
    std::string gdn_in_b;
    std::string gdn_out_proj;
    std::string gdn_conv1d_w;
    std::string gdn_a_log;
    std::string gdn_dt_bias;
    std::string gdn_norm;

    // Dense FFN / MLP projections
    std::string mlp_gate;
    std::string mlp_up;
    std::string mlp_down;

    // Sparse MoE FFN projections (MOE_SWIGLU)
    // When moe_stacked_experts is true, moe_expert_{gate,up,down} name the 3D stacked tensors [E, N, K]
    // (e.g. "model.layers.0.mlp.switch_mlp.gate_proj" or GGUF "blk.0.ffn_gate_exps.weight").
    // When false, they contain "{e}" placeholder (e.g. "model.layers.0.mlp.experts.{e}.gate_proj").
    std::string moe_router;
    std::string moe_expert_gate;
    std::string moe_expert_up;
    std::string moe_expert_down;
    std::string moe_shared_gate;
    std::string moe_shared_up;
    std::string moe_shared_down;
    std::string moe_shared_router;
};

struct LayerPlan {
    SeqMixerKind  mixer    = SeqMixerKind::FULL_ATTENTION;
    MlpKind       mlp      = MlpKind::SWIGLU;
    ResidualStyle residual = ResidualStyle::PRE_NORM;

    bool has_qk_norm          = false;
    bool has_qkv_bias         = false;
    bool has_o_bias           = false;
    bool has_attn_scalar_gate = false; // LFM3 per-head scalar gate (separate gate_proj [Hq, D])
    bool has_attn_output_gate = false; // Qwen3.5/3.8 per-element gate interleaved in q_proj [2*Hq*Dh, D]
    bool conv_has_bias        = false;

    double   rope_theta       = 10000.0;
    uint32_t rope_angles      = 0u; // 0 = full head_dim / 2
    int      sliding_window   = 0;  // 0 = full causal
    int      conv_kernel_size = 0;  // for SHORT_CONV (e.g. 7 for LFM3)
    int      intermediate_size = 0; // 0 = use BlockPlan::intermediate_size

    // GatedDeltaNet parameters (active when mixer == GATED_DELTA_NET)
    int  gdn_num_k_heads  = 0;
    int  gdn_num_v_heads  = 0;
    int  gdn_head_k_dim   = 128;
    int  gdn_head_v_dim   = 128;
    int  gdn_conv_kernel  = 4;
    bool gdn_gate_sigmoid = false; // false = SiLU/Swish (Qwen3.8), true = Sigmoid (Qwen4)

    // Sparse MoE parameters (active when mlp == MOE_SWIGLU)
    int     moe_num_experts              = 0;
    int     moe_top_k                    = 0;
    int     moe_intermediate_size        = 0;
    bool    moe_norm_topk_prob           = true;
    uint8_t moe_router_kind              = 0; // 0 = SoftmaxTopK, 1 = SigmoidTopK
    bool    moe_has_shared_expert        = false;
    int     moe_shared_intermediate_size = 0;
    bool    moe_has_shared_gate          = false;
    bool    moe_stacked_experts          = false;

    LayerWeightNames weights;
};

struct BlockPlan {
    std::string arch; // normalized arch id ("llama", "qwen2", "qwen3", "mistral", "gemma2", "gemma3", "lfm3", "qwen38", "mixtral", "qwen2_moe", "qwen3_moe", "qwen3_5_moe")
    ModelFormat source_format = ModelFormat::SAFETENSORS_DIR;

    int   vocab_size           = 0;
    int   hidden_size          = 0;
    int   intermediate_size    = 0;
    int   num_layers           = 0;
    int   num_heads            = 0;
    int   num_kv_heads         = 0;
    int   head_dim             = 0;
    float norm_eps             = 1e-5f;
    float embed_scale          = 1.0f; // sqrt(D) for Gemma, 1.0 otherwise
    float attn_scale_override  = 0.0f; // 0 = 1/sqrt(head_dim); Gemma2 uses 1/sqrt(query_pre_attn_scalar)
    float final_logit_softcap  = 0.0f; // 0 = disabled

    NormKind norm_kind          = NormKind::RMS_DIRECT;
    RopeKind rope_kind          = RopeKind::NEOX_FULL;
    bool     tie_word_embeddings = false;
    int      default_max_context = 32768;
    int      default_kv_bits     = 8;

    // Optional Vision Tower & 3D M-RoPE (Qwen3.5/3.8 multimodal checkpoints)
    bool has_vision        = false;
    int  image_token_id    = -1;
    bool mrope_interleaved = false;
    int  mrope_section[3]  = {0, 0, 0};

    // Top-level tensor bindings (prefix without ".weight" for safetensors matrices; full tensor name for norms & GGUF)
    std::string embed_tokens;
    std::string final_norm;
    std::string lm_head; // empty -> tied to embed_tokens

    std::vector<int> eos_token_ids;

    std::vector<LayerPlan> layers;

    int num_attn_layers() const noexcept {
        int n = 0;
        for (const auto& l : layers) {
            if (l.mixer == SeqMixerKind::FULL_ATTENTION || l.mixer == SeqMixerKind::SLIDING_ATTENTION) ++n;
        }
        return n;
    }
    int num_conv_layers() const noexcept {
        int n = 0;
        for (const auto& l : layers) {
            if (l.mixer == SeqMixerKind::SHORT_CONV) ++n;
        }
        return n;
    }
    int num_gdn_layers() const noexcept {
        int n = 0;
        for (const auto& l : layers) {
            if (l.mixer == SeqMixerKind::GATED_DELTA_NET) ++n;
        }
        return n;
    }
    int num_moe_layers() const noexcept {
        int n = 0;
        for (const auto& l : layers) {
            if (l.mlp == MlpKind::MOE_SWIGLU) ++n;
        }
        return n;
    }
};

} // namespace mi::blocks
