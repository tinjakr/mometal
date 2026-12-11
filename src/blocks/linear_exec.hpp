// Shared Q4 linear + SwiGLU execution block (offline tfc_linear_m30.metallib + Metal 4.0 NAX tiled prefill).
// Unifies Q4 GEMV / MMA / tiled GEMM / split-K / Metal 4 NAX dispatch across Qwen3.8 and Qwen4.
#pragma once

#include "../core/linear_roles.hpp"
#include "../core/metal_ctx.hpp"
#include "../core/safetensors.hpp"
#include "core/mometal_quant_scheme.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mi::blocks {

struct Q4MatRef {
    TensorView w;
    TensorView s;
    TensorView b;
    uint32_t out_dim = 0;
    uint32_t in_dim  = 0;
    TensorView tile;  // Optional lane-interleaved Tile288 (single linear) or Tile576 (paired gate+up on gate)
    uint32_t qscheme = 0u; // 0 == Q4_G64

    bool valid() const noexcept { return (w.buffer != nil || tile.buffer != nil) && out_dim > 0u && in_dim > 0u; }
    bool has_tile288() const noexcept { return qscheme == 0u && tile.buffer != nil && (out_dim & 31u) == 0u && (in_dim & 63u) == 0u; }
    bool has_tile576() const noexcept { return qscheme == 0u && tile.buffer != nil && (out_dim & 31u) == 0u && (in_dim & 63u) == 0u; }

    bool raw_aligned16() const noexcept {
        return (w.offset & 15u) == 0u &&
               (s.offset & 1u)  == 0u &&
               (b.offset & 1u)  == 0u &&
               (in_dim & 31u)   == 0u &&
               (mi::qscheme::qscheme_row_bytes(in_dim, qscheme) & 15u) == 0u;
    }

    bool aligned16() const noexcept {
        if (tile.buffer != nil) return true;
        return raw_aligned16();
    }

    static bool pair_aligned16(const Q4MatRef& a, const Q4MatRef& b) noexcept {
        return a.aligned16() && b.aligned16();
    }
};

struct LinearExecConfig {
    std::string cache_tag = "tfc_lin";
    bool enable_metal4_nax = false;
    bool enable_smalln_fallback = false; // qmm_q4_smalln_f16x from qwen38_m30.metallib (N <= 64)
    bool enable_q4d_gemv1 = false;       // tfc_q4d_gemv from tfc_q4dec_m30.metallib (M == 1 store)
    bool enable_tile_q4 = false;         // Tile288 / Tile576 lane-interleaved Q4 kernels
    bool want_m4_lmhead_base = false;
    bool want_m4_lmhead_a16 = false;
    uint32_t m4_lmhead_qscheme = 0u;     // 0 == Q4_G64; non-zero uses qmm_dyn_tiled_lmhead_max_f16x_m4
    uint32_t q4d_g1_r = 1u;
    uint32_t q4d_g1_nsg = 4u;
    uint32_t imm_mask = 0u;
    bool tg_mult32 = false;
};

class LinearExec {
public:
    LinearExec() = default;
    ~LinearExec() = default;

    // Probe Metal 4.0 NAX availability on `ctx` respecting MOMETAL_FORCE_METAL4 / MOMETAL_DISABLE_METAL4.
    static bool probe_metal4_nax(MetalContext& ctx);

    void init(MetalContext& ctx,
              const std::vector<mi::LinearShape>& lin_shapes,
              const std::vector<std::pair<uint32_t, uint32_t>>& sw_shapes,
              const LinearExecConfig& cfg);

    void init(id dev,
              const std::vector<mi::LinearShape>& lin_shapes,
              const std::vector<std::pair<uint32_t, uint32_t>>& sw_shapes,
              const LinearExecConfig& cfg,
              MetalContext* opt_ctx = nullptr);

    // Encode y = (add_res ? y : 0) + x * W^T for M rows (FP16 x -> FP32 y).
    // When buf_sk_part != nil && hidden_for_sk > 0 && M <= 8 && K >= 6144 && ((M==1 && N<=H) || N==H),
    // automatically runs split-K partials + reducer into y.
    void encode_linear(id enc, const Q4MatRef& w,
                       id x_buf, size_t x_off,
                       id y_buf, size_t y_off,
                       uint32_t M,
                       bool add_res = false,
                       id buf_sk_part = nil,
                       uint32_t hidden_for_sk = 0u) const;

    // Encode split-K partials of x * W^T (M <= 8) into buf_sk_part.
    void encode_partials(id enc, const Q4MatRef& w,
                         id x_buf, size_t x_off,
                         id buf_sk_part,
                         uint32_t M, uint32_t sk) const;

    // Encode fused gate/up + SwiGLU (FP16 x -> FP16 y) for M rows.
    void encode_swiglu(id enc, const Q4MatRef& g, const Q4MatRef& u,
                       id x_buf, size_t x_off,
                       id y_buf,
                       uint32_t M, bool rows8 = false) const;

    id pso_linear(const Q4MatRef& w, int role) const;
    id pso_linear_g1(const Q4MatRef& w) const;
    id pso_swiglu(uint32_t N, uint32_t K, int role) const;

    id pso_m4_tiled(bool a16, uint32_t qscheme = 0u) const;
    id pso_m4_swiglu(bool a16, uint32_t qs_g = 0u, uint32_t qs_u = 0u) const;
    id pso_m4_lmhead(bool a16, uint32_t qscheme = 0u) const;

    bool metal4_nax_active() const noexcept { return metal4_nax_active_; }
    size_t linear_shape_count() const noexcept { return lins_.size(); }
    size_t swiglu_shape_count() const noexcept { return sws_.size(); }
    size_t pso_count() const noexcept { return n_psos_; }

private:
    struct LinSet {
        uint32_t n = 0;
        uint32_t k = 0;
        bool a16 = false;
        uint32_t qscheme = 0u;
        id pso[mi::LIN_COUNT] = {};
        id g1 = nil;
        id t288_gemv1 = nil;
        id t288_gemv1_p = nil;
        id t288_nb1 = nil;
        id t288_nb1_p = nil;
        id t288_nb1_p8 = nil;
        id t288_nb2 = nil;
        id t288_nb3 = nil;
        id t288_tiled = nil;
    };
    struct SwSet {
        uint32_t n = 0;
        uint32_t k = 0;
        id pso[mi::SW_COUNT] = {};
        id t576_gemv1 = nil;
        id t576_nb1 = nil;
        id t576_nb2 = nil;
        id t576_nb3 = nil;
        id t576_tiled = nil;
    };

    const LinSet* find_lin(uint32_t n, uint32_t k, bool a16, uint32_t qscheme = 0u) const noexcept;
    const LinSet* find_lin_tile(uint32_t n, uint32_t k) const noexcept;
    const SwSet*  find_sw(uint32_t n, uint32_t k) const noexcept;
    id pso_swiglu_dyn_m3(uint32_t N, uint32_t K, int role, uint32_t sw_qs) const;

    id dev_ = nil;
    id tfc_lin_lib_ = nil;
    id m4_lib_ = nil;
    std::string cache_tag_ = "tfc_lin";

    std::vector<LinSet> lins_;
    std::vector<SwSet>  sws_;
    bool metal4_nax_active_ = false;
    bool enable_q4d_gemv1_  = false;
    uint32_t q4d_g1_r_   = 1u;
    uint32_t q4d_g1_nsg_ = 4u;
    size_t n_psos_ = 0;

    id pso_smalln_       = nil;
    id pso_m4_tiled_     = nil;
    id pso_m4_tiled_a16_ = nil;
    id pso_m4_sw_        = nil;
    id pso_m4_sw_a16_    = nil;
    id pso_m4_lmh_       = nil;
    id pso_m4_lmh_a16_   = nil;

    mutable std::unordered_map<uint64_t, id> m4_dyn_tiled_;
    mutable std::unordered_map<uint64_t, id> m4_dyn_sw_;
    mutable std::unordered_map<uint64_t, id> m4_dyn_lmh_;
    mutable std::unordered_map<uint64_t, id> dyn_sw_m3_;
};

} // namespace mi::blocks
