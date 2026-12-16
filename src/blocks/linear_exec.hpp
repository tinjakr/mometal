// Shared multi-quant linear + SwiGLU execution block:
//   - Q4_G64_MLX / Tile288 / Tile272 / Tile576 / Tile544 via offline tfc_linear_m30.metallib + Metal 4.0 NAX
//   - All 19 native non-Q4 formats (BF16/F16/F32/FP8/MLX-Q8/MLX-Q6/GGUF Q8_0..Q2_K, IQ4_NL/XS, MXFP4)
//     via function-constant-specialized universal_linear_m30.metallib
#pragma once

#include "../core/linear_roles.hpp"
#include "../core/metal_ctx.hpp"
#include "../core/quant_kind.hpp"
#include "../core/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mi::blocks {

struct MatRef {
    TensorView w;
    TensorView s;
    TensorView b;
    uint32_t out_dim = 0;
    uint32_t in_dim  = 0;
    TensorView tile;  // Optional lane-interleaved Tile288/Tile272 (single linear) or Tile576/Tile544 (paired gate+up on gate)
    TileKind tile_kind = TileKind::TILE288;
    uint16_t tile_exp_base0 = 0;
    uint16_t tile_exp_base1 = 0;
    QuantKind quant = QuantKind::Q4_G64_MLX;
    uint32_t group_size = 64u;     // MLX affine group_size (32/64/128) or FP8 block_k (0=scalar)
    uint32_t scale_block_n = 0u;   // FP8 2D block_n (0=scalar/per-row, >0=2D block)
    uint32_t row_bytes = 0u;       // Optional explicit row stride in bytes (0 => quant_kind_row_bytes(quant, in_dim))
    uint32_t k_blocks_override = 0u; // Optional full-row k_blocks stride when in_dim is horizontally sliced (< full K)
    uint8_t  scale_dtype = 0u;     // 0=BF16, 1=F16, 2=F32, 3=NONE (unit scale 1.0)

    static uint8_t scale_dtype_from(DType dt) noexcept {
        switch (dt) {
            case DType::BF16: return 0u;
            case DType::F16:  return 1u;
            case DType::F32:  return 2u;
            default:          return 3u;
        }
    }

    bool valid() const noexcept { return (w.buffer != nil || tile.buffer != nil) && out_dim > 0u && in_dim > 0u; }
    bool is_q4_native() const noexcept { return quant == QuantKind::Q4_G64_MLX; }
    uint32_t effective_row_bytes() const noexcept {
        return row_bytes != 0u ? row_bytes : quant_kind_row_bytes(quant, in_dim);
    }
    bool has_tile288() const noexcept {
        if (!is_q4_native() || tile.buffer == nil || out_dim == 0u || in_dim == 0u ||
            (out_dim & 31u) != 0u || (in_dim & 63u) != 0u) return false;
        if (tile_kind == TileKind::TILE576 || tile_kind == TileKind::TILE544) return false;
        if (tile.nbytes != 0u) {
            return tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE288) ||
                   tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE272);
        }
        return true;
    }
    bool has_tile288_any_n() const noexcept {
        if (!is_q4_native() || tile.buffer == nil || out_dim == 0u || in_dim == 0u ||
            (in_dim & 63u) != 0u) return false;
        if (tile_kind == TileKind::TILE576 || tile_kind == TileKind::TILE544) return false;
        if (tile.nbytes != 0u) {
            return tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE288) ||
                   tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE272);
        }
        return true;
    }
    bool has_tile576() const noexcept {
        if (!is_q4_native() || tile.buffer == nil || out_dim == 0u || in_dim == 0u ||
            (out_dim & 31u) != 0u || (in_dim & 63u) != 0u) return false;
        if (tile_kind == TileKind::TILE272) return false;
        if (tile.nbytes != 0u) {
            return tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE576) ||
                   tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE544);
        }
        return tile_kind == TileKind::TILE576 || tile_kind == TileKind::TILE544;
    }
    bool is_tile272() const noexcept {
        if (!is_q4_native() || tile.buffer == nil || out_dim == 0u || in_dim == 0u ||
            (in_dim & 63u) != 0u) return false;
        if (tile_kind == TileKind::TILE576 || tile_kind == TileKind::TILE544) return false;
        if (tile.nbytes != 0u) {
            return tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE272);
        }
        return tile_kind == TileKind::TILE272;
    }
    bool is_tile544() const noexcept {
        if (!is_q4_native() || tile.buffer == nil || out_dim == 0u || in_dim == 0u ||
            (out_dim & 31u) != 0u || (in_dim & 63u) != 0u) return false;
        if (tile_kind == TileKind::TILE272 || tile_kind == TileKind::TILE576) return false;
        if (tile.nbytes != 0u) {
            return tile.nbytes == tile_kind_nbytes(out_dim, in_dim, TileKind::TILE544);
        }
        return tile_kind == TileKind::TILE544;
    }

    bool aligned16() const noexcept {
        if (!is_q4_native() || w.buffer == nil) return false;
        return (w.offset & 15u) == 0u &&
               (s.offset & 1u)  == 0u &&
               (b.offset & 1u)  == 0u &&
               (in_dim & 31u)   == 0u;
    }

    static bool pair_aligned16(const MatRef& a, const MatRef& b) noexcept {
        return a.aligned16() && b.aligned16();
    }
};

using Q4MatRef = MatRef;

struct LinearExecConfig {
    std::string cache_tag = "tfc_lin";
    bool enable_metal4_nax = false;
    bool enable_smalln_fallback = false; // qmm_q4_g64_smalln_f16x from common_m30.metallib (N <= 64)
    bool enable_q4d_gemv1 = false;       // tfc_q4d_gemv from tfc_q4dec_m30.metallib (M == 1 store)
    bool enable_tile_q4 = false;         // Tile288 / Tile576 lane-interleaved Q4 kernels
    uint32_t q4d_g1_r = 1u;
    uint32_t q4d_g1_nsg = 4u;
    uint32_t imm_mask = 0u;
    bool tg_mult32 = false;
    std::vector<QuantKind> quant_kinds;  // Optional non-Q4 quant kinds to pre-specialize at init() time
};

class LinearExec {
public:
    LinearExec() = default;
    ~LinearExec() = default;

    // Probe Metal 4.0 NAX availability on `ctx` respecting MOMETAL_FORCE_METAL4 / MOMETAL_DISABLE_METAL4.
    static bool should_enable_metal4_nax(bool supports_metal4, bool /*supports_apple10*/,
                                         bool force_m4, bool disable_m4) noexcept {
        // Defect 55 (M0): Metal 4 NAX matmul is opt-in only until calibrated on M5+ hardware.
        return supports_metal4 && force_m4 && !disable_m4;
    }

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
    // Returns true if a trailing memory barrier was already emitted (split-K reduction path).
    bool encode_linear(id enc, const Q4MatRef& w,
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
    // For heterogeneous non-Q4 gate/up pairs (g.quant != u.quant), pass optional FP32 scratch buffers
    // of at least M * N * sizeof(float) bytes each.
    void encode_swiglu(id enc, const MatRef& g, const MatRef& u,
                       id x_buf, size_t x_off,
                       id y_buf,
                       uint32_t M, bool rows8 = false,
                       id scratch_gate_f32 = nil,
                       id scratch_up_f32 = nil) const;

    // Encode M=1 LM-head GEMV + optional softcap + per-threadgroup ArgmaxOut partials (ceil(V/8) entries)
    // for any non-Q4 native QuantKind.
    void encode_head_argmax1(id enc, const MatRef& w,
                             id x_buf, size_t x_off,
                             id logits_buf, id parts_buf,
                             bool skip_logits, float softcap = 0.0f) const;

    // Encode FastLmHead Stage-2 exact shortlist dot products for M in 1..256 across any QuantKind (0..19).
    void encode_s2_gather(id enc, const MatRef& w,
                          id x_buf, size_t x_off,
                          uint32_t M,
                          id cand_ids_u32, size_t cand_ids_off,
                          id out_vals_f32, size_t out_vals_off,
                          uint32_t K_sh, float softcap = 0.0f) const;

    // Encode Move 1 Zero-Wire Dynamic-INT8 FWHT ANE-Split matrix staging for any QuantKind (0..19).
    void encode_ane_stage_mat_i8(id enc, const MatRef& w,
                                 uint32_t row_start, uint32_t row_count,
                                 uint32_t col_start, uint32_t col_count,
                                 id dst_i8, uint32_t dst_stride_i8,
                                 id scale_f16,
                                 uint32_t fwht_blk, float fwht_scale) const;

    // Fused Gate + Up universal ANE staging (1 dispatch when homogeneous, 2 separate calls when mixed-quant).
    void encode_ane_stage_gateup_i8(id enc, const MatRef& gate, const MatRef& up,
                                    uint32_t row_start, uint32_t row_count,
                                    uint32_t col_start, uint32_t col_count,
                                    id dst_g_i8, uint32_t dst_g_stride_i8, id scale_g_f16,
                                    id dst_u_i8, uint32_t dst_u_stride_i8, id scale_u_f16,
                                    uint32_t fwht_blk, float fwht_scale) const;

    // Decoupled Tile576/544 SwiGLU prefix [0..I_gpu-1], Tile288/272 linear row-prefix [0..N_prefix-1],
    // and Tile288/272 Down col-prefix [0..I_gpu-1] for mixed-precision and GeGLU ANE-Split.
    bool encode_tile_swiglu_prefix(id enc, const MatRef& gate,
                                   id x_buf, size_t x_off,
                                   id mid_f16_buf,
                                   uint32_t M, uint32_t I_gpu) const;
    bool encode_tile_linear_row_prefix(id enc, const MatRef& w,
                                       id x_buf, size_t x_off,
                                       id y_buf, size_t y_off,
                                       uint32_t M, uint32_t N_prefix,
                                       bool add_res = false) const;
    bool encode_tile_down_prefix(id enc, const MatRef& down,
                                 id mid_f16_buf,
                                 id y_buf, size_t y_off,
                                 uint32_t M, uint32_t I_gpu,
                                 bool add_res = false) const;

    // Encode Tile576/544 + Tile288/272 horizontal MLP prefix [0..I_gpu-1] (M rows) using cached tiled PSOs.
    // Returns false if tiled TileQ4 pipelines are unavailable for (gate, down).
    bool encode_tile_mlp_prefix(id enc, const MatRef& gate, const MatRef& down,
                                id x_buf, size_t x_off,
                                id mid_f16_buf,
                                id y_buf, size_t y_off,
                                uint32_t M, uint32_t I_gpu,
                                bool add_res = false) const;

    id pso_linear(const Q4MatRef& w, int role) const;

    bool metal4_nax_active() const noexcept { return metal4_nax_active_; }
    size_t linear_shape_count() const noexcept { return lins_.size(); }
    size_t swiglu_shape_count() const noexcept { return sws_.size(); }
    size_t pso_count() const noexcept { return n_psos_; }

    // BF16 scale/bias FP16-overflow checks for 64-row tiled GEMMs (true if any |sc|>=2048, |bi|>=32768, non-finite, or unreadable).
    static bool check_raw_scale_overflow(const Q4MatRef& w) noexcept;
    static bool check_tile288_scale_overflow(const Q4MatRef& w) noexcept;
    static bool check_tile576_scale_overflow(const Q4MatRef& g) noexcept;
    static bool check_tile272_scale_overflow(const Q4MatRef& w) noexcept;
    static bool check_tile544_scale_overflow(const Q4MatRef& g) noexcept;

private:
    struct OvfCache;
    struct UnivCache;
    struct UnivPsoSet;
    struct LinSet {
        uint32_t n = 0;
        uint32_t k = 0;
        bool a16 = false;
        id pso[mi::LIN_COUNT] = {};
        id g1 = nil;
        id t288_gemv1 = nil;
        id t288_gemv1_p = nil;
        id t288_nb1 = nil;
        id t288_nb1_p = nil;
        id t288_nb1_p8 = nil;
        id t288_m9 = nil;
        id t288_m10 = nil;
        id t288_m9_p = nil;
        id t288_m10_p = nil;
        id t288_m9_p8 = nil;
        id t288_m10_p8 = nil;
        id t288_nb2 = nil;
        id t288_nb2_p = nil;
        id t288_nb2_p8 = nil;
        id t288_nb3 = nil;
        id t288_tiled = nil;
        id t272_gemv1 = nil;
        id t272_gemv1_p = nil;
        id t272_nb1 = nil;
        id t272_nb1_p = nil;
        id t272_nb1_p8 = nil;
        id t272_m9 = nil;
        id t272_m10 = nil;
        id t272_m9_p = nil;
        id t272_m10_p = nil;
        id t272_m9_p8 = nil;
        id t272_m10_p8 = nil;
        id t272_nb2 = nil;
        id t272_nb2_p = nil;
        id t272_nb2_p8 = nil;
        id t272_nb3 = nil;
        id t272_tiled = nil;
    };
    struct SwSet {
        uint32_t n = 0;
        uint32_t k = 0;
        id pso[mi::SW_COUNT] = {};
        id t576_gemv1 = nil;
        id t576_nb1 = nil;
        id t576_m9 = nil;
        id t576_m10 = nil;
        id t576_nb2 = nil;
        id t576_nb3 = nil;
        id t576_tiled = nil;
        id t544_gemv1 = nil;
        id t544_nb1 = nil;
        id t544_m9 = nil;
        id t544_m10 = nil;
        id t544_nb2 = nil;
        id t544_nb3 = nil;
        id t544_tiled = nil;
    };

    const LinSet* find_lin(uint32_t n, uint32_t k, bool a16) const noexcept;
    const LinSet* find_lin_tile(uint32_t n, uint32_t k) const noexcept;
    const SwSet*  find_sw(uint32_t n, uint32_t k) const noexcept;

    bool has_scale_ovf_raw(const Q4MatRef& w) const;
    bool has_scale_ovf_tile288(const Q4MatRef& w) const;
    bool has_scale_ovf_tile576(const Q4MatRef& g) const;
    bool has_scale_ovf_tile272(const Q4MatRef& w, uint32_t exp_base) const;
    bool has_scale_ovf_tile544(const Q4MatRef& g, uint32_t exp_pack) const;
    id   pso_linear_tiled_ovf(const Q4MatRef& w, bool add_res) const;
    id   pso_t288_tiled_ovf(const LinSet& s) const;
    id   pso_t272_tiled_ovf(const LinSet& s) const;
    id   pso_sw_tiled_ovf(const SwSet& s, bool a16) const;
    id   pso_t576_tiled_ovf(const SwSet& s) const;
    id   pso_t544_tiled_ovf(const SwSet& s) const;

    const UnivPsoSet& resolve_univ_psos(QuantKind qk, bool need_matmul = true) const;
    bool encode_universal_linear(id enc, const MatRef& w,
                                 id x_buf, size_t x_off,
                                 id y_buf, size_t y_off,
                                 uint32_t M, bool add_res,
                                 id buf_sk_part, uint32_t hidden_for_sk) const;
    void encode_universal_swiglu(id enc, const MatRef& g, const MatRef& u,
                                 id x_buf, size_t x_off,
                                 id y_buf, uint32_t M,
                                 id scratch_gate_f32, id scratch_up_f32) const;

    std::vector<LinSet> lins_;
    std::vector<SwSet>  sws_;
    std::shared_ptr<OvfCache> ovf_cache_;
    std::shared_ptr<UnivCache> univ_cache_;
    bool metal4_nax_active_ = false;
    bool lane_layout_ok_    = true;
    bool enable_q4d_gemv1_  = false;
    size_t n_psos_ = 0;

    id pso_smalln_       = nil;
    id pso_m4_tiled_     = nil;
    id pso_m4_tiled_a16_ = nil;
    id pso_m4_sw_        = nil;
    id pso_m4_sw_a16_    = nil;
};

} // namespace mi::blocks
