#pragma once

// Model-agnostic quantization format taxonomy & byte-geometry traits (100% pure C++20; zero ObjC++/Metal).
// Shared across mometal_host (GGUF/Safetensors probing, BlockPlan), mometal_runtime (LinearExec, GgufMetalStore),
// and mometal_models.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace mi {

enum class QuantKind : uint8_t {
    Q4_G64_MLX  = 0,  // Native MLX 4-bit affine g64 (or Tile288/Tile272/Tile576/Tile544)
    BF16        = 1,  // Dense BF16 [N, K]
    F16         = 2,  // Dense FP16 [N, K]
    F32         = 3,  // Dense FP32 [N, K]
    FP8_E4M3    = 4,  // Dense FP8 E4M3FN [N, K] (+ optional scalar / per-row / block scale)
    MLX_Q8_G64  = 5,  // MLX 8-bit affine (U32 [N, K/4] + scales/biases [N, K/group_size])
    MLX_Q6_G64  = 6,  // MLX 6-bit affine (U32 [N, K*6/32] + scales/biases [N, K/group_size])
    GGUF_Q8_0   = 7,  // GGML Q8_0   (34 B / 32)
    GGUF_Q4_0   = 8,  // GGML Q4_0   (18 B / 32)
    GGUF_Q4_1   = 9,  // GGML Q4_1   (20 B / 32)
    GGUF_Q5_0   = 10, // GGML Q5_0   (22 B / 32)
    GGUF_Q5_1   = 11, // GGML Q5_1   (24 B / 32)
    GGUF_Q4_K   = 12, // GGML Q4_K   (144 B / 256)
    GGUF_Q5_K   = 13, // GGML Q5_K   (176 B / 256)
    GGUF_Q6_K   = 14, // GGML Q6_K   (210 B / 256)
    GGUF_Q3_K   = 15, // GGML Q3_K   (110 B / 256)
    GGUF_Q2_K   = 16, // GGML Q2_K   (84 B / 256)
    GGUF_IQ4_NL = 17, // GGML IQ4_NL (18 B / 32)
    GGUF_IQ4_XS = 18, // GGML IQ4_XS (136 B / 256)
    MXFP4       = 19, // OCP MXFP4 E2M1 (17 B / 32: 1B E8M0 scale + 16B packed FP4)
    COUNT       = 20
};

inline constexpr const char* quant_kind_name(QuantKind q) noexcept {
    switch (q) {
        case QuantKind::Q4_G64_MLX:  return "q4_g64";
        case QuantKind::BF16:        return "bf16";
        case QuantKind::F16:         return "f16";
        case QuantKind::F32:         return "f32";
        case QuantKind::FP8_E4M3:    return "fp8_e4m3";
        case QuantKind::MLX_Q8_G64:  return "mlx_q8";
        case QuantKind::MLX_Q6_G64:  return "mlx_q6";
        case QuantKind::GGUF_Q8_0:   return "q8_0";
        case QuantKind::GGUF_Q4_0:   return "q4_0";
        case QuantKind::GGUF_Q4_1:   return "q4_1";
        case QuantKind::GGUF_Q5_0:   return "q5_0";
        case QuantKind::GGUF_Q5_1:   return "q5_1";
        case QuantKind::GGUF_Q4_K:   return "q4_k";
        case QuantKind::GGUF_Q5_K:   return "q5_k";
        case QuantKind::GGUF_Q6_K:   return "q6_k";
        case QuantKind::GGUF_Q3_K:   return "q3_k";
        case QuantKind::GGUF_Q2_K:   return "q2_k";
        case QuantKind::GGUF_IQ4_NL: return "iq4_nl";
        case QuantKind::GGUF_IQ4_XS: return "iq4_xs";
        case QuantKind::MXFP4:       return "mxfp4";
        case QuantKind::COUNT:       return "unknown";
    }
    return "unknown";
}

inline constexpr std::optional<QuantKind> quant_kind_from_ggml_id(uint32_t ggml_type_id) noexcept {
    switch (ggml_type_id) {
        case  0u: return QuantKind::F32;         // F32
        case  1u: return QuantKind::F16;         // F16
        case  2u: return QuantKind::GGUF_Q4_0;   // Q4_0
        case  3u: return QuantKind::GGUF_Q4_1;   // Q4_1
        case  6u: return QuantKind::GGUF_Q5_0;   // Q5_0
        case  7u: return QuantKind::GGUF_Q5_1;   // Q5_1
        case  8u: return QuantKind::GGUF_Q8_0;   // Q8_0
        case 10u: return QuantKind::GGUF_Q2_K;   // Q2_K
        case 11u: return QuantKind::GGUF_Q3_K;   // Q3_K
        case 12u: return QuantKind::GGUF_Q4_K;   // Q4_K
        case 13u: return QuantKind::GGUF_Q5_K;   // Q5_K
        case 14u: return QuantKind::GGUF_Q6_K;   // Q6_K
        case 20u: return QuantKind::GGUF_IQ4_NL; // IQ4_NL
        case 23u: return QuantKind::GGUF_IQ4_XS; // IQ4_XS
        case 30u: return QuantKind::BF16;        // BF16
        default:  return std::nullopt;
    }
}

inline constexpr uint32_t quant_kind_block_elems(QuantKind q) noexcept {
    switch (q) {
        case QuantKind::BF16:
        case QuantKind::F16:
        case QuantKind::F32:
        case QuantKind::FP8_E4M3:    return 1u;
        case QuantKind::GGUF_Q8_0:
        case QuantKind::GGUF_Q4_0:
        case QuantKind::GGUF_Q4_1:
        case QuantKind::GGUF_Q5_0:
        case QuantKind::GGUF_Q5_1:
        case QuantKind::GGUF_IQ4_NL:
        case QuantKind::MXFP4:       return 32u;
        case QuantKind::Q4_G64_MLX:
        case QuantKind::MLX_Q8_G64:
        case QuantKind::MLX_Q6_G64:  return 8u;  // payload granularity (group_size 32/64/128 is stored per MatRef)
        case QuantKind::GGUF_Q4_K:
        case QuantKind::GGUF_Q5_K:
        case QuantKind::GGUF_Q6_K:
        case QuantKind::GGUF_Q3_K:
        case QuantKind::GGUF_Q2_K:
        case QuantKind::GGUF_IQ4_XS: return 256u;
        case QuantKind::COUNT:       return 0u;
    }
    return 0u;
}

inline constexpr uint32_t quant_kind_block_bytes(QuantKind q) noexcept {
    switch (q) {
        case QuantKind::BF16:        return 2u;
        case QuantKind::F16:         return 2u;
        case QuantKind::F32:         return 4u;
        case QuantKind::FP8_E4M3:    return 1u;
        case QuantKind::Q4_G64_MLX:  return 4u;  // 8 x 4-bit payload only (scales/biases separate)
        case QuantKind::MLX_Q8_G64:  return 8u;  // 8 x 8-bit payload only (scales/biases separate)
        case QuantKind::MLX_Q6_G64:  return 6u;  // 8 x 6-bit payload only (scales/biases separate)
        case QuantKind::GGUF_Q8_0:   return 34u;
        case QuantKind::GGUF_Q4_0:   return 18u;
        case QuantKind::GGUF_Q4_1:   return 20u;
        case QuantKind::GGUF_Q5_0:   return 22u;
        case QuantKind::GGUF_Q5_1:   return 24u;
        case QuantKind::GGUF_Q4_K:   return 144u;
        case QuantKind::GGUF_Q5_K:   return 176u;
        case QuantKind::GGUF_Q6_K:   return 210u;
        case QuantKind::GGUF_Q3_K:   return 110u;
        case QuantKind::GGUF_Q2_K:   return 84u;
        case QuantKind::GGUF_IQ4_NL: return 18u;
        case QuantKind::GGUF_IQ4_XS: return 136u;
        case QuantKind::MXFP4:       return 17u;
        case QuantKind::COUNT:       return 0u;
    }
    return 0u;
}

inline constexpr uint32_t quant_kind_row_bytes(QuantKind q, uint32_t K) noexcept {
    const uint32_t be = quant_kind_block_elems(q);
    const uint32_t bb = quant_kind_block_bytes(q);
    if (be == 0u || bb == 0u || (K % be) != 0u) return 0u;
    const uint64_t rb = static_cast<uint64_t>(K / be) * static_cast<uint64_t>(bb);
    if (rb > static_cast<uint64_t>(UINT32_MAX)) return 0u;
    return static_cast<uint32_t>(rb);
}

} // namespace mi
