// Disk-backed MAP_SHARED Dynamic-Precision Cubic-246 + H_32 MoE weight cache (DynPrecMoeCache)
// and Metal compute encoder (DynPrecMoeEncoder) for sparse MoE decode & speculative verify (M=1..16).
//
// Mathematical & hardware layout (exact output-axis H_32 + column-wise Cubic-246 mirror of DynPrecCache):
//   - Routed Gate+Up stacked per expert as W_GU[E, 2*I, D] (for Qwen4-35B-A3B: [256, 1024, 2048] -> 2x 512-row blocks)
//   - Routed Down per expert as W_D[E, D, I]                (for Qwen4-35B-A3B: [256, 2048, 512]  -> 4x 512-row blocks)
//   - Output-axis H_32 preserves 100% of input/SwiGLU channel sparsity (4.8x-16x lower MSE than input-axis group-32
//     routing at matched bpw, and 1.70 GiB smaller cache: 22.68 GiB total across all 40 Qwen4 layers vs 24.38 GiB).
//   - Per-token GU column routing (L2/L4/L6) is computed ONCE per token m (~1.5 us, zero atomics) using the layer's
//     shared ColSensGU[D] and reused across both W_G & W_U and all K_top=8 experts of token m.
//   - Per-slot Down column routing (L2/L4/L6) exploits extreme SwiGLU sparsity (~50% 0-bit skipped, ~1.5-1.7 bpw!).
#pragma once

#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mi {

class MetalContext;

enum class DynPrecMode : uint8_t {
    Off  = 0,
    Hq   = 1,
    Q4   = 2,
    Fast = 3,
};

inline DynPrecMode parse_dyn_prec_mode(const std::string& s) noexcept {
    if (s == "hq" || s == "HQ") return DynPrecMode::Hq;
    if (s == "q4" || s == "Q4" || s == "on" || s == "1") return DynPrecMode::Q4;
    if (s == "fast" || s == "FAST") return DynPrecMode::Fast;
    return DynPrecMode::Off;
}

inline const char* dyn_prec_mode_name(DynPrecMode m) noexcept {
    switch (m) {
        case DynPrecMode::Hq:   return "hq";
        case DynPrecMode::Q4:   return "q4";
        case DynPrecMode::Fast: return "fast";
        default:                return "off";
    }
}

// GPU-side dynamic route state written deterministically by `dyn_moe_route_gu` / `dyn_moe_route_dn`.
struct DynMoeRouteState {
    uint32_t n_b2 = 0;
    uint32_t n_b4 = 0;
    uint32_t n_b6 = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(DynMoeRouteState) == 16, "DynMoeRouteState ABI mismatch");

enum class DynMoeLamMode : uint32_t {
    Relative = 0, // lam_eff = lam * mean_c(x[c]^2 * ColSens[c]) — scale-invariant across all layers/experts
    Absolute = 1, // lam_eff = lam (when per-layer Jacobian kl_alpha is calibrated)
    Force2b  = 2, // force all columns to 2-bit tier (diagnostics / parity testing)
    Force4b  = 3, // force all columns to 4-bit tier (diagnostics / parity testing)
    Force6b  = 4, // force all columns to 6-bit tier (diagnostics / parity testing)
};

// Constant parameter struct matching `DynMoeParams` in shaders/dyn_prec_moe.metal.
struct DynMoeParams {
    uint32_t M        = 1;
    uint32_t D        = 2048;
    uint32_t I        = 512;
    uint32_t K_top    = 8;
    uint32_t HC       = 4; // 0 = write Y only, skip H inject
    uint32_t sk       = 1; // L2-split-K factor (>= 1)
    uint32_t lam_mode = 0; // DynMoeLamMode
    float    lam      = 0.016f;
};
static_assert(sizeof(DynMoeParams) == 32, "DynMoeParams ABI mismatch");

// Calibrated self-normalizing relative rate-distortion lambda for Qwen4-35B-A3B MoE.
// Empirically verified on real L0/L20 Qwen4 MoE weights:
//   Hq   (0.006): ~3.22 bpw GU, ~2.32 bpw D -> ~2.97 bpw avg (1.52x DRAM cut, single-matrix cos >= 0.9975, beats Q4)
//   Q4   (0.016): ~2.47 bpw GU, ~1.69 bpw D -> ~2.26 bpw avg (2.00x DRAM cut, single-matrix cos >= 0.9937)
//   Fast (0.030): ~1.99 bpw GU, ~1.33 bpw D -> ~1.82 bpw avg (2.48x DRAM cut, single-matrix cos >= 0.9884)
inline float dyn_prec_moe_lambda_rel(DynPrecMode m) noexcept {
    switch (m) {
        case DynPrecMode::Hq:   return 0.006f;
        case DynPrecMode::Q4:   return 0.016f;
        case DynPrecMode::Fast: return 0.030f;
        default:                return 0.0f;
    }
}

struct DynPrecMoeSpec {
    uint32_t    layer_idx   = 0;
    std::string src_prefix; // e.g. "model.layers.0.mlp.switch_mlp"
    uint32_t    E           = 256;
    uint32_t    D           = 2048; // must be multiple of 512
    uint32_t    I           = 512;  // must be multiple of 512
    float       kl_alpha_gu = 1.0f; // multiplier baked into gu_col_sens (1.0 for relative lam_mode)
    float       kl_alpha_dn = 1.0f; // multiplier baked into dn_col_sens (1.0 for relative lam_mode)
    uint32_t    seed        = 0;    // base deterministic row-sign PRNG seed
};

struct DynPrecMoeLayerView {
    // Stacked Gate+Up: [E, (2*I)/512, D, 32] uint32 per plane; Sc [E, (2*I)/512, D] fp16; Rms [E, 2*I] fp16
    TensorView gu_w2;
    TensorView gu_w4;
    TensorView gu_w6;
    TensorView gu_sc;
    TensorView gu_rms;
    TensorView gu_col_sens; // [D] fp32 (layer-wide mean across all E experts & gate+up)

    // Down: [E, D/512, I, 32] uint32 per plane; Sc [E, D/512, I] fp16; Rms [E, D] fp16
    TensorView dn_w2;
    TensorView dn_w4;
    TensorView dn_w6;
    TensorView dn_sc;
    TensorView dn_rms;
    TensorView dn_col_sens; // [I] fp32 (layer-wide mean across all E experts)

    uint32_t E = 0;
    uint32_t D = 0;
    uint32_t I = 0;

    bool valid() const noexcept {
        return gu_w2.buffer != nil && dn_w2.buffer != nil && E > 0u && D > 0u && I > 0u;
    }
};

class DynPrecMoeCache {
public:
    DynPrecMoeCache() = default;
    ~DynPrecMoeCache();

    DynPrecMoeCache(const DynPrecMoeCache&) = delete;
    DynPrecMoeCache& operator=(const DynPrecMoeCache&) = delete;

    // Convenience helper to build the 40-layer Qwen4-35B-A3B spec vector.
    static std::vector<DynPrecMoeSpec> build_qwen4_specs(uint32_t num_layers = 40,
                                                         uint32_t E = 256,
                                                         uint32_t D = 2048,
                                                         uint32_t I = 512);

    // Opens a validated disk cache for (model_dir, specs), building it atomically on first use.
    bool open_or_build(id device, const std::string& model_dir,
                       const std::vector<DynPrecMoeSpec>& specs);

    void release();

    bool ready() const noexcept { return ready_; }
    size_t num_layers() const noexcept { return layers_.size(); }
    const DynPrecMoeLayerView& layer(size_t idx) const;
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    const std::string& cache_path() const noexcept { return cache_path_; }
    std::vector<id> mtl_buffers() const;

    // Pure CPU packer for one FP32 row-major matrix W[N, K] (N % 512 == 0, K % 32 == 0).
    // Output buffers must be pre-sized:
    //   out_w2, out_w4, out_w6: (N / 16) * K uint32s
    //   out_sc:                 (N / 512) * K uint16s (fp16)
    //   out_rms:                N uint16s (fp16, fused sn[r] * r_rms[r])
    //   out_col_e (optional):   K doubles — adds sum_{r=0..N-1} W[r, c]^2 into out_col_e[c]
    static void pack_cubic246_matrix_f32(const float* W, uint32_t N, uint32_t K, uint32_t seed,
                                         uint32_t* out_w2, uint32_t* out_w4, uint32_t* out_w6,
                                         uint16_t* out_sc, uint16_t* out_rms,
                                         double* accum_col_e = nullptr);

    // Pure CPU exact FP32 dequantizer for a single packed matrix (unit-test reference!).
    // `tier_per_col[c]` in {0=skip, 1=2b, 2=4b, 3=6b}. Writes reconstructed W_hat[N, K] FP32.
    static void dequant_cubic246_matrix_f32(const uint32_t* w2, const uint32_t* w4, const uint32_t* w6,
                                            const uint16_t* sc, const uint16_t* rms,
                                            const uint8_t* tier_per_col,
                                            uint32_t N, uint32_t K, float* out_W);

private:
    bool ready_ = false;
    std::string cache_path_;
    std::shared_ptr<MmapRegion> region_;
    size_t file_size_ = 0;
    size_t mapped_bytes_ = 0;
    std::vector<MappedSubRange> sub_ranges_;
    std::vector<DynPrecMoeLayerView> layers_;
};

// Self-contained Metal pipeline + scratch-buffer encoder for Qwen4 Dynamic-Precision MoE decode/verify (M=1..16).
// Drop-in replacement for the routed `f_gu` + `f_dn` stages inside qwen4_moe.mm::encode_inject().
class DynPrecMoeEncoder {
public:
    DynPrecMoeEncoder() = default;
    ~DynPrecMoeEncoder();

    DynPrecMoeEncoder(const DynPrecMoeEncoder&) = delete;
    DynPrecMoeEncoder& operator=(const DynPrecMoeEncoder&) = delete;

    // Compiles/loads `dyn_prec_moe` shaders (embedded metallib if present, else `shader_dir/dyn_prec_moe.metal`)
    // and allocates ~2.6 MiB of L2-resident scratch buffers sized for M <= max_m.
    bool init(MetalContext& ctx, const std::string& shader_dir,
              uint32_t D = 2048, uint32_t I = 512, uint32_t K_top = 8,
              uint32_t HC = 4, uint32_t max_m = 16);

    void release();
    bool ready() const noexcept { return ready_; }

    // Recommended L2-split-K factors for M4 Max (40 cores, ~256 simdgroups target).
    static uint32_t pick_sk_gu(uint32_t M, uint32_t K_top) noexcept;
    static uint32_t pick_sk_dn(uint32_t M, uint32_t K_top, uint32_t D) noexcept;

    // Records routed Gate+Up+SwiGLU + routed Down + Q4_G64 shared Down + weighted sum + optional HC inject:
    //   1. `dyn_moe_route_gu`    : per-token deterministic ascending L2/L4/L6 over D (shared across all K_top experts)
    //   2. `dyn_moe_gu_p1`+`p2`  : (or `dyn_moe_gu_fused` when use_fused_gu && M >= 4) -> MID[0 .. M*K_top)
    //   3. `dyn_moe_route_dn`    : per-slot deterministic ascending L2/L4/L6 over I (exploits SwiGLU sparsity)
    //   4. `dyn_moe_dn_p1`       : L2-Split-K Cubic-246 Down GEMV
    //   5. `dyn_moe_dn_p2_inject`: L2 reduce + H_32 inverse + slot-order sum + Q4 shared Down + Y & HC inject
    //
    // Contract matches qwen4_moe.mm::encode_inject() right after f_router + f_topk:
    //   - `x`      : half  [M, D]
    //   - `idx`    : uint  [M, K_top]
    //   - `wt`     : float [M, K_top]
    //   - `sg`     : float [M]               (set to 0.0f to disable shared expert)
    //   - `mid`    : half  [M*(K_top+1), I]  (slots [M*K_top..M*(K_top+1)) already hold shared expert SwiGLU!)
    //   - `sh_dn_*`: Q4_G64 shared_expert.down_proj TensorViews (w, s, b)
    //   - `y`      : float [M, D]            (written)
    //   - `h`      : float [M, HC, D]        (in-place += y * inject; ignored when inject_hc == false)
    //   - `inject` : float [M, HC]           (ignored when inject_hc == false)
    void encode_gu_dn_inject(id enc,
                             const DynPrecMoeLayerView& lv,
                             const TensorView& sh_dn_w,
                             const TensorView& sh_dn_s,
                             const TensorView& sh_dn_b,
                             id x, id idx, id wt, id sg, id mid,
                             id y, id h, id inject,
                             uint32_t M,
                             DynPrecMode mode,
                             bool inject_hc = true,
                             bool use_fused_gu = false,
                             DynMoeLamMode lam_mode = DynMoeLamMode::Relative,
                             float lam_override = -1.0f) const;

    // Diagnostic / unit-test accessors for scratch route state buffers.
    id scratch_st_gu() const noexcept { return st_gu_; }
    id scratch_st_dn() const noexcept { return st_dn_; }
    id scratch_l2_gu() const noexcept { return l2_gu_; }
    id scratch_l4_gu() const noexcept { return l4_gu_; }
    id scratch_l6_gu() const noexcept { return l6_gu_; }

private:
    bool ready_ = false;
    uint32_t D_ = 0, I_ = 0, K_top_ = 0, HC_ = 0, max_m_ = 0;
    uint32_t max_sk_gu_ = 0, max_sk_dn_ = 0;

    id pso_route_gu_    = nil;
    id pso_gu_p1_       = nil;
    id pso_gu_p2_       = nil;
    id pso_gu_fused_    = nil;
    id pso_route_dn_    = nil;
    id pso_dn_p1_       = nil;
    id pso_dn_p2_inj_   = nil;

    id st_gu_ = nil, l2_gu_ = nil, l4_gu_ = nil, l6_gu_ = nil, yp_gu_ = nil;
    id st_dn_ = nil, l2_dn_ = nil, l4_dn_ = nil, l6_dn_ = nil, yp_dn_ = nil;
};

} // namespace mi
