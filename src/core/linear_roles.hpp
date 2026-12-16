// Shared Q4 linear / SwiGLU role enums, shape predicates, and offline TFC shader mapping.
// Pure C++20 (zero ObjC++ / Metal types). Replaces the legacy runtime string generator (src/kgen/).
#pragma once

#include "mometal_fc.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mi {

enum class TileKind : uint32_t {
    TILE288 = 1u, // single Q4_g64 matrix: [N/32][K/64][4] * 288 B (4.500 bpw)
    TILE576 = 2u, // fused (gate, up) pair: [N/32][K/64][4] * 576 B (4.500 bpw)
    TILE272 = 3u, // bit-exact packed-SB single Q4_g64 matrix: [N/32][K/64][4] * 272 B (4.250 bpw)
    TILE544 = 4u  // bit-exact packed-SB fused (gate, up) pair: [N/32][K/64][4] * 544 B (4.250 bpw)
};

inline size_t tile_kind_nbytes(uint32_t N, uint32_t K, TileKind kind) noexcept {
    const size_t n_slabs = (static_cast<size_t>(N) + 31u) / 32u;
    const size_t n_tiles = n_slabs * 4u * (static_cast<size_t>(K) / 64u);
    size_t stride = 288ull;
    switch (kind) {
        case TileKind::TILE288: stride = 288ull; break;
        case TileKind::TILE576: stride = 576ull; break;
        case TileKind::TILE272: stride = 272ull; break;
        case TileKind::TILE544: stride = 544ull; break;
    }
    return n_tiles * stride;
}

// Gate/up + SwiGLU projection roles across all row counts (1, 2, 3, 4 GEMV; 8/16/24-row MMA; 64-row tiled).
enum SwigluRole : int {
    SW1 = 0,
    SW2,
    SW3,
    SW4,
    SW8_A16,
    SW8_U,
    SW16_A16,
    SW16_U,
    SW24_A16,
    SW24_U,
    SWT_A16,
    SWT_U,
    SW_COUNT
};

// Q4 linear projection roles y = x W^T (store, residual add, split-K partials, and reducers).
enum LinearRole : int {
    LIN1_ST = 0,
    LIN1_RES,
    LIN1_P,
    LIN2_ST,
    LIN2_RES,
    LIN2_P,
    LIN3_ST,
    LIN3_RES,
    LIN3_P,
    LIN8_ST,
    LIN8_RES,
    LIN8_P,
    LIN16_ST,
    LIN16_RES,
    LIN24_ST,
    LIN24_RES,
    LINT_ST,
    LINT_RES,
    LIN_RED1,
    LIN_RED,
    LIN8_P8,
    LIN_RED8,
    LIN_COUNT
};

inline constexpr uint32_t LIN_ALL = (1u << LIN_COUNT) - 1u;

inline uint32_t linear_sk(uint32_t K) {
    return (K >= 12288u) ? 4u : 2u;
}

inline bool swiglu_supported(uint32_t N, uint32_t K, std::string* why_not = nullptr) {
    if (N > 0u && K > 0u && (N % 32u) == 0u && (K % 64u) == 0u) return true;
    if (why_not != nullptr) {
        *why_not = "SwiGLU needs N % 32 == 0 and K % 64 == 0 (N=" + std::to_string(N) +
                   " K=" + std::to_string(K) + ")";
    }
    return false;
}

inline bool linear_supported(uint32_t N, uint32_t K, std::string* why_not = nullptr) {
    if (N > 0u && K > 0u && (N % 64u) == 0u && (K % 64u) == 0u) return true;
    if (why_not != nullptr) {
        *why_not = "linear needs N % 64 == 0 and K % 64 == 0 (N=" + std::to_string(N) +
                   " K=" + std::to_string(K) + ")";
    }
    return false;
}

inline bool mlp_fused_supported(uint32_t H, uint32_t I, std::string* why_not = nullptr) {
    const char* bad = nullptr;
    if (H == 0u || I == 0u || (H % 1024u) != 0u || (I % 1024u) != 0u) {
        bad = "hidden and intermediate sizes must be positive multiples of 1024";
    } else if (I < 6144u) {
        bad = "intermediate size below 6144 (no split-K down projection)";
    } else if (H > 8192u) {
        bad = "hidden size above 8192 (one-row reduce)";
    }
    if (bad != nullptr) {
        if (why_not != nullptr) *why_not = bad;
        return false;
    }
    return true;
}

struct LinearShape {
    uint32_t N = 0;
    uint32_t K = 0;
    bool a16 = false;
    uint32_t roles = LIN_ALL;
};

struct TfcLinearSpec {
    const char* fn = "";
    uint32_t sk = 1u;
    bool has_sk = false;
    bool has_a16 = false;
    bool a16 = false;
    bool needs_k = true;
    bool has_ovf_fc = false;
};

inline TfcLinearSpec swiglu_tfc_spec(int role) {
    switch (role) {
        case SW1:      return {"tfc_sw_gemv1", 1u, false, false, false, true, false};
        case SW2:      return {"tfc_sw_gemv2", 1u, false, false, false, true, false};
        case SW3:      return {"tfc_sw_gemv3", 1u, false, false, false, true, false};
        case SW4:      return {"tfc_sw_gemv4", 1u, false, false, false, true, false};
        case SW8_A16:  return {"tfc_sw_nb1",   1u, false, true,  true,  true, false};
        case SW8_U:    return {"tfc_sw_nb1",   1u, false, true,  false, true, false};
        case SW16_A16: return {"tfc_sw_nb2",   1u, false, true,  true,  true, false};
        case SW16_U:   return {"tfc_sw_nb2",   1u, false, true,  false, true, false};
        case SW24_A16: return {"tfc_sw_nb3",   1u, false, true,  true,  true, false};
        case SW24_U:   return {"tfc_sw_nb3",   1u, false, true,  false, true, false};
        case SWT_A16:  return {"tfc_sw_tiled", 1u, false, true,  true,  true, true};
        case SWT_U:    return {"tfc_sw_tiled", 1u, false, true,  false, true, true};
        default:       return {};
    }
}

inline TfcLinearSpec linear_tfc_spec(int role, uint32_t K, bool a16) {
    const uint32_t sk = linear_sk(K);
    switch (role) {
        case LIN1_ST:   return {"tfc_lin_gemv1_store", 1u, false, false, false, true,  false};
        case LIN1_RES:  return {"tfc_lin_gemv1_res",   1u, false, false, false, true,  false};
        case LIN1_P:    return {"tfc_lin_gemv1_part",  2u, true,  false, false, true,  false};
        case LIN2_ST:   return {"tfc_lin_gemv2_store", 1u, false, false, false, true,  false};
        case LIN2_RES:  return {"tfc_lin_gemv2_res",   1u, false, false, false, true,  false};
        case LIN2_P:    return {"tfc_lin_gemv2_part",  sk, true,  false, false, true,  false};
        case LIN3_ST:   return {"tfc_lin_gemv3_store", 1u, false, false, false, true,  false};
        case LIN3_RES:  return {"tfc_lin_gemv3_res",   1u, false, false, false, true,  false};
        case LIN3_P:    return {"tfc_lin_gemv3_part",  sk, true,  false, false, true,  false};
        case LIN8_ST:   return {"tfc_lin_nb1_store",   1u, false, true,  a16,   true,  false};
        case LIN8_RES:  return {"tfc_lin_nb1_res",     1u, false, true,  a16,   true,  false};
        case LIN8_P:    return {"tfc_lin_nb1_part",    sk, true,  true,  a16,   true,  false};
        case LIN8_P8:   return {"tfc_lin_nb1_part",    8u, true,  true,  a16,   true,  false};
        case LIN16_ST:  return {"tfc_lin_nb2_store",   1u, false, true,  a16,   true,  false};
        case LIN16_RES: return {"tfc_lin_nb2_res",     1u, false, true,  a16,   true,  false};
        case LIN24_ST:  return {"tfc_lin_nb3_store",   1u, false, true,  a16,   true,  false};
        case LIN24_RES: return {"tfc_lin_nb3_res",     1u, false, true,  a16,   true,  false};
        case LINT_ST:   return {"tfc_lin_tiled_store", 1u, false, true,  a16,   true,  true};
        case LINT_RES:  return {"tfc_lin_tiled_res",   1u, false, true,  a16,   true,  true};
        case LIN_RED1:  return {"tfc_lin_sk_reduce",   2u, true,  false, false, false, false};
        case LIN_RED:   return {"tfc_lin_sk_reduce",   sk, true,  false, false, false, false};
        case LIN_RED8:  return {"tfc_lin_sk_reduce",   8u, true,  false, false, false, false};
        default:        return {};
    }
}

struct TfcLinearArgs {
    const char* fn = "";
    std::vector<std::pair<uint32_t, uint32_t>> u32;
    std::vector<std::pair<uint32_t, bool>> b;
};

inline TfcLinearArgs swiglu_tfc_args(int role, uint32_t N, uint32_t K, bool has_scale_ovf = false) {
    const TfcLinearSpec s = swiglu_tfc_spec(role);
    TfcLinearArgs out;
    out.fn = s.fn;
    out.u32.push_back({fc::FC_DIM_N, N});
    if (s.needs_k)    out.u32.push_back({fc::FC_DIM_K, K});
    if (s.has_a16)    out.b.push_back({fc::FC_ALIGNED16, s.a16});
    if (s.has_ovf_fc) out.b.push_back({fc::FC_HAS_SCALE_OVF, has_scale_ovf});
    return out;
}

inline TfcLinearArgs linear_tfc_args(int role, uint32_t N, uint32_t K, bool a16, bool has_scale_ovf = false) {
    const TfcLinearSpec s = linear_tfc_spec(role, K, a16);
    TfcLinearArgs out;
    out.fn = s.fn;
    out.u32.push_back({fc::FC_DIM_N, N});
    if (s.needs_k)    out.u32.push_back({fc::FC_DIM_K, K});
    if (s.has_sk)     out.u32.push_back({fc::FC_SPLIT_K, s.sk});
    if (s.has_a16)    out.b.push_back({fc::FC_ALIGNED16, s.a16});
    if (s.has_ovf_fc) out.b.push_back({fc::FC_HAS_SCALE_OVF, has_scale_ovf});
    return out;
}

inline std::string swiglu_label(int role, uint32_t N, uint32_t K) {
    static const char* kTag[SW_COUNT] = {"1", "2", "3", "4", "8", "8", "16", "16", "24", "24", "t", "t"};
    const char* tag = (role >= 0 && role < SW_COUNT) ? kTag[role] : "?";
    const char* al = (role >= SW8_A16) ? (((role - SW8_A16) % 2 == 0) ? "_a16" : "_u") : "";
    return "tfc_sw" + std::string(tag) + "_n" + std::to_string(N) + "_k" + std::to_string(K) + al;
}

inline std::string linear_label(int role, uint32_t N, uint32_t K, bool a16) {
    static const char* kTag[LIN_COUNT] = {
        "1s", "1r", "1p", "2s", "2r", "2p", "3s", "3r", "3p",
        "8s", "8r", "8p", "16s", "16r", "24s", "24r", "ts", "tr",
        "red1", "red", "8p8", "red8"
    };
    const char* tag = (role >= 0 && role < LIN_COUNT) ? kTag[role] : "?";
    const bool layout = (role >= LIN8_ST && role != LIN_RED1 && role != LIN_RED && role != LIN_RED8);
    return "tfc_lin" + std::string(tag) + "_n" + std::to_string(N) + "_k" + std::to_string(K) +
           (layout ? (a16 ? "_a16" : "_u") : "");
}

}  // namespace mi
