// Contracts between the Qwen4-35B-A3B model (qwen4.mm) and its parts: the MoE block (qwen4_moe.mm), the
// hyper-connection residual (qwen4_hc.mm) and the n-gram per-layer embedding (qwen4_ple.mm).
//
// Each part writes its Metal kernels as generator templates in its own src/kgen/kgen_<part>.{hpp,cpp} (the style of
// src/kgen/kgen.cpp: C++ string templates with the model's shapes baked in), compiles them once in init() for the shapes it
// is given, and records work into a compute encoder that the caller owns. encode_* never commits, waits or ends the
// encoder, and every buffer it reads or writes is passed in or owned by the part.
//
// Activation layouts (contiguous; row m is token m of the current chunk of M tokens):
//   h       float32 [M, HC, D]  hyper-connection residual; stream s of token m starts at h + (m * HC + s) * D
//   x       half    [M, D]      input of a branch (attention, Gated DeltaNet, MoE) or of the LM head
//   y       float32 [M, D]      output of a branch, added back into h by HyperConn::encode_inject
//   inject  float32 [M, HC]     per-stream scale of y (GatedResidual's second output)
// Weights are mlx affine 4-bit, group 64 (Q4W). Norm weights are bf16 and already hold 1 + w where the reference folds it.
#pragma once

#import <Metal/Metal.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "quant_spec.hpp"
#include "safetensors.hpp"

namespace q4m {

// Quantized (MLX affine 3/4/5/6/8-bit, group_size 32/64/128) or unquantized (BF16/F16) linear weight.
// Stacked MoE experts add a leading dimension E to w, s, b.
struct Q4W {
    mi::TensorView w, s, b;
    uint32_t out = 0, in = 0;
    uint32_t experts = 0;   // 0 for a plain matrix
    mi::TensorView tile;    // optional lane-interleaved Tile288 view from TileQ4Cache (Q4_G64 only)
    mi::QuantSpec qspec = mi::QuantSpec::q4_g64();

    uint32_t scheme_code() const noexcept { return qspec.scheme_code(); }
    bool is_q4_g64() const noexcept { return qspec.is_q4_g64(); }
    size_t row_bytes() const noexcept { return qspec.row_bytes(in); }
    size_t scale_row_bytes() const noexcept { return qspec.scale_row_bytes(in); }
};

inline Q4W load_q4w(const mi::SafetensorsStore& st, const std::string& prefix,
                    const mi::QuantConfigMap* qcfg = nullptr, uint32_t expected_in = 0u) {
    Q4W q;
    q.w = st.get(prefix + ".weight");
    const auto& sh = q.w.shape;
    if (sh.size() != 2 && sh.size() != 3) {
        throw std::runtime_error(prefix + ".weight: expected a 2-D or 3-D weight tensor");
    }

    // Unquantized BF16 / F16 weight tensor (no .scales/.biases)
    if (!st.has(prefix + ".scales") && (q.w.dtype == mi::DType::BF16 || q.w.dtype == mi::DType::F16)) {
        if (sh.size() == 2) {
            q.out = static_cast<uint32_t>(sh[0]);
            q.in  = static_cast<uint32_t>(sh[1]);
        } else {
            q.experts = static_cast<uint32_t>(sh[0]);
            q.out     = static_cast<uint32_t>(sh[1]);
            q.in      = static_cast<uint32_t>(sh[2]);
        }
        if (expected_in != 0u && q.in != expected_in) {
            throw std::runtime_error(prefix + ": unquantized weight in_dim mismatch");
        }
        q.qspec = (q.w.dtype == mi::DType::BF16) ? mi::QuantSpec::bf16() : mi::QuantSpec::f16();
        // Bind valid non-nil buffers to s/b slots (unused by unquantized shader branch).
        q.s = q.w;
        q.b = q.w;
        return q;
    }

    q.s = st.get(prefix + ".scales");
    q.b = st.get(prefix + ".biases");
    if (q.w.dtype != mi::DType::U32) {
        throw std::runtime_error(prefix + ".weight: expected U32 packed affine weight");
    }
    if (q.s.shape.size() != sh.size() || q.b.shape != q.s.shape) {
        throw std::runtime_error(prefix + ": scales/biases shape rank mismatch");
    }
    int64_t w_words = 0, scale_groups = 0;
    if (sh.size() == 2) {
        q.out = static_cast<uint32_t>(sh[0]);
        w_words = sh[1];
        scale_groups = q.s.shape[1];
    } else {
        q.experts = static_cast<uint32_t>(sh[0]);
        q.out = static_cast<uint32_t>(sh[1]);
        w_words = sh[2];
        scale_groups = q.s.shape[2];
    }

    static const mi::QuantConfigMap kDefaultQcfg{};
    const mi::QuantConfigMap& active_cfg = qcfg ? *qcfg : kDefaultQcfg;
    q.in = active_cfg.resolve_in_dim(prefix, w_words, scale_groups, expected_in, &q.qspec);
    if ((q.in % q.qspec.group_size) != 0u || (q.in % 32u) != 0u) {
        throw std::runtime_error(prefix + ": logical in_dim=" + std::to_string(q.in) +
                                 " incompatible with " + q.qspec.describe());
    }
    return q;
}

// Model dimensions, from config.json's text_config.
struct Dims {
    uint32_t D = 2048;          // hidden_size
    uint32_t HC = 4;            // hc_count
    uint32_t R = 256;           // hc_lowrank
    uint32_t E = 256;           // num_experts
    uint32_t K = 8;             // num_experts_per_tok
    uint32_t I = 512;           // moe_intermediate_size
    uint32_t SI = 512;          // shared_expert_intermediate_size
    float eps = 1e-6f;          // rms_norm_eps
    uint32_t max_rows = 512;    // the largest M any encode call receives (prefill chunk size)
};

// ---- Hyper-connections (layers.py GatedResidual, _inject, and the model's final hyper_connection_mixer).
struct HcWeights {
    mi::TensorView norm;   // hc_norm.weight, bf16 [HC * D], folded; RMSNorm over each D-wide stream
    Q4W down;              // input_mix_weight_down: [R + HC, HC * D] (block inject merged in), [R, HC * D] for the final mixer
    Q4W up;                // input_mix_weight_up: [HC * D, R]
};
HcWeights load_hc(const mi::SafetensorsStore& st, const std::string& prefix,
                  const mi::QuantConfigMap* qcfg = nullptr, uint32_t expected_r = 0u);   // e.g. "model.layers.3.attn_hyper_connection"

class HyperConn {
public:
    HyperConn();
    ~HyperConn();
    void init(id<MTLDevice> dev, const Dims& d);
    // h[m, s, :] = e[m, :] for every stream s (the embedding tiled HC times); e float32 [M, D].
    void encode_tile(id<MTLComputeCommandEncoder> enc, id e, id h, uint32_t M);
    // GatedResidual with combine. n = per-stream RMSNorm(h) * norm; t = down(n);
    // x = mean over s of sigmoid(up(silu(t[:R] / HC)))[s] * n[s];  inject = 2 * sigmoid(t[R:] / HC).
    void encode_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, id inject, uint32_t M);
    // h[m, s, :] += inject[m, s] * y[m, :].
    void encode_inject(id<MTLComputeCommandEncoder> enc, id h, id y, id inject, uint32_t M);
    // encode_inject, then encode_mix (inject holds the previous inject, then the new one); one pass over h for both above
    // the small path's row count.
    void encode_inject_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id y, id x, id inject, uint32_t M);
    // The final mixer (no combine): x as in encode_mix; it is the LM head input (there is no final norm).
    void encode_final(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, uint32_t M);

private:
    struct Impl;   // defined in the part's .mm; the header stays fixed
    std::unique_ptr<Impl> impl_;
};

// ---- Sparse MoE block (layers.py SparseMoeBlock).
struct MoeShape {
    uint32_t D = 2048;
    uint32_t E = 256;
    uint32_t K = 8;
    uint32_t I = 512;
    uint32_t SI = 512;
    uint32_t max_rows = 512;
};

constexpr uint32_t MOE_DECODE_MAX_ROWS = 8;
constexpr uint32_t MOE_GEMV_MAX_ROWS = 96;
constexpr uint32_t MOE_R1_ROWS = 2;
constexpr uint32_t MOE_RT_BM = 32;
constexpr uint32_t MOE_RT_BN = 64;
constexpr uint32_t MOE_TOPK_ROWS = 4;
constexpr uint32_t MOE_SORT_TG = 1024;
constexpr uint32_t MOE_GU1_R = 2;
constexpr uint32_t MOE_DN1_R = 2;
constexpr uint32_t MOE_BM = 32;
constexpr uint32_t MOE_GU_BN = 64;
constexpr uint32_t MOE_DN_BN = 128;
constexpr uint32_t MOE_RED_TG = 256;
constexpr uint32_t MOE_BMV = 8;
constexpr uint32_t MOE_GUV_R = 2;
constexpr uint32_t MOE_DNV_R = 4;
constexpr uint32_t MOE_BM64 = 64;

enum MoeRole : int {
    MOE_ROUTER1_A16 = 0, MOE_ROUTER1_U,
    MOE_ROUTERT_A16, MOE_ROUTERT_U,
    MOE_TOPK_A16, MOE_TOPK_U,
    MOE_SORT,
    MOE_GU1_A16, MOE_GU1_U,
    MOE_DN1_A16, MOE_DN1_U,
    MOE_GUT_A16, MOE_GUT_U,
    MOE_DNT_A16, MOE_DNT_U,
    MOE_REDUCE,
    MOE_SORT8,
    MOE_GUV_A16, MOE_GUV_U,
    MOE_DNV_A16, MOE_DNV_U,
    MOE_SORT64,
    MOE_GUT64_A16, MOE_GUT64_U,
    MOE_DNT64_A16, MOE_DNT64_U,
    MOE_COUNT
};

inline uint32_t moe_max_items(const MoeShape& s, uint32_t M, uint32_t BM) {
    const uint64_t slots = static_cast<uint64_t>(M) * s.K;
    const uint64_t used = slots < s.E ? slots : s.E;
    return static_cast<uint32_t>(slots / BM + used + (M + BM - 1) / BM);
}

struct MoeWeights {
    mi::TensorView router;          // mlp.gate.weight, bf16 [E, D], not quantized; logits in float32
    Q4W gate, up, down;             // mlp.switch_mlp.{gate,up,down}_proj: [E, I, D], [E, I, D], [E, D, I]
    Q4W sh_gate, sh_up, sh_down;    // mlp.shared_expert.{gate,up,down}_proj: [SI, D], [SI, D], [D, SI]
    Q4W sh_router;                  // mlp.shared_expert_gate: [1, D]
};
MoeWeights load_moe(const mi::SafetensorsStore& st, const std::string& prefix,
                    const mi::QuantConfigMap* qcfg = nullptr);   // e.g. "model.layers.3.mlp"

class Moe {
public:
    static constexpr uint32_t kRoutedMinRows = 128;
    Moe();
    ~Moe();
    void init(id<MTLDevice> dev, const Dims& d);
    // y = sum over the top-K experts e of w_e * down_e(silu(gate_e x) * up_e x)
    //   + sigmoid(sh_router x) * sh_down(silu(sh_gate x) * sh_up x),
    // top-K by router logits (float32, x in float32), w = softmax of the K selected logits.
    void encode(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, uint32_t M);
    // Split prefill path (M >= kRoutedMinRows): runs only router + topk + routed experts into slots[0..M*K), leaving
    // slots[M*K..M*(K+1)) for an external shared-expert output (e.g. ANE), followed by encode_reduce().
    void encode_routed(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M);
    id shared_slot_buf() const;
    size_t shared_slot_offset(uint32_t M) const;
    void encode_reduce(id<MTLComputeCommandEncoder> enc, id y, uint32_t M);
    // encode() for M <= 8 followed by HyperConn::encode_inject(h, y, inject), in three dispatches (the inject is the
    // epilogue of the last one; y is written too). Returns false and records nothing when M > 8.
    bool encode_inject(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, id h, id inject, uint32_t M);
    bool metal4_nax_active() const noexcept;

private:
    struct Impl;   // defined in the part's .mm; the header stays fixed
    std::unique_ptr<Impl> impl_;
};

// ---- Per-layer n-gram embedding (layers.py PLELayer and NGramEmbedding). One per layer in ple_layer_ids.
struct PleConfig {
    uint32_t layer = 1;                 // 0-based decoder layer (ple_layer_ids counts from 1)
    uint32_t ple_index = 0;             // position of the layer in ple_layer_ids (hash seed and table sizes)
    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    uint64_t ngram_vocab_size_base = 10000000;
    uint32_t ple_embed_dim = 2048;
    uint32_t conv_kernel = 4;           // ple_conv_kernel_size; the dilation is ngram_size
    uint64_t seed = 1234;               // the reference default; config.json has no seed
    uint32_t vocab_size = 248320;
    int32_t eos_token_id = 248044;
};

class Ple {
public:
    Ple();
    ~Ple();
    // Opens the 16 n-gram tables (model.layers.<layer>.ple.ple_embedding.ngram_embedding.<h>) as CPU mmap readers, so
    // they are never wired into GPU memory, and the rest of the layer's weights from st.
    void init(id<MTLDevice> dev, const std::string& model_dir, const mi::SafetensorsStore& st, const PleConfig& c,
              const Dims& d, const mi::QuantConfigMap* qcfg = nullptr);
    mi::QuantSpec key_quant_spec() const;
    mi::QuantSpec val_quant_spec() const;
    mi::QuantSpec table_quant_spec() const;
    void reset();   // a new sequence: the token history reads as EOS and the conv state is zero
    // CPU: hashes the n-grams of the next M tokens, reads and dequantizes their table rows into a shared buffer, and
    // advances the token history. Call before encode for the same M tokens.
    void prepare(const int* tokens, uint32_t M);
    // GPU: h += ple(h) for the M prepared tokens (query from h, key and value from the n-gram rows, gated, plus the
    // dilated short conv over the gated result); advances the conv state.
    void encode(id<MTLComputeCommandEncoder> enc, id h, uint32_t M);
    // Speculative verify. mark() before the prepare() of a verify call; after that call's encode, keep(n) and then
    // encode_keep(enc) leave the layer as if only the first n of its rows had been run: keep (CPU, before the next
    // prepare) resets the token history to the marked one advanced by those n tokens; encode_keep (before the next
    // encode) records the conv state's recomputation from the state before the call and those rows (no write to h).
    void mark();
    void keep(uint32_t n);
    void encode_keep(id<MTLComputeCommandEncoder> enc);
    // After mark() and the prepare() of M tokens (encoded or not, the GPU not yet run): the same M tokens with a new
    // last one. Recomputes the history and rewrites that row's n-gram embeddings in the prepared slot.
    void refill_last(const int* tokens, uint32_t M);
    // Snapshot / checkpoint helpers: live GPU conv state buffer and host n-gram history + validity flag.
    size_t conv_state_bytes() const;
    id conv_state_buf() const;
    void get_host_state(std::vector<int64_t>& hist, bool& valid) const;
    void set_host_state(const std::vector<int64_t>& hist, bool valid);

private:
    struct Impl;   // defined in the part's .mm; the header stays fixed
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m
