// Apple9 Zero-LUT QTIP-256st (L=8) Bitshift Trellis MoE Weight Cache (QtipMoeCache)
// and Runtime Metal 3.0 Compute Encoder (QtipMoeEncoder).
//
// Mathematical & hardware architecture (verified on Apple M4 Max):
//   - Offline re-encoding directly from on-disk Q4_G64 safetensors (ZERO BF16 download needed):
//       1. Single-stage K-axis Block-256 Walsh-Hadamard rotation (Q = blkdiag(H_256) * diag(s))
//          whitens routed expert weights to N(0,1) R-D optimality; fused in-register into M=1
//          kernels (0 extra dispatches!) and via zero-SMEM `qtip_fwht256_f16` (< 0.005 ms) for M>=2.
//       2. Per-row FP16 RMS scale (16/K bpw) + exact L=8 (256-state) V=2 bitshift trellis Viterbi
//          with Zero-LUT 1Mul + 0x3C00 Half2 BitTrick + Poly7-BT FP16 edges (0-diff CPU <-> GPU,
//          zero L1/TG LUT thrashing on real random Viterbi bitstreams, beating ndtri at R=2.0 & R=3.0!).
//       3. V4 32-lane SOA split layout per 256-weight K-block:
//            PAY  : [E, N/32, K/256, pay_u32, 32] uint32  (pay_u32 = 16/20/24/28 for R=2.0/2.5/3.0/3.5)
//            TAIL : [E, N/32, K/256, 32]          uint8   (1 byte final state -> 0 padding waste)
//            SCALE: [E, N]                        fp16
//   - Endpoint-protected Fisher-WF policies (40L Qwen4-35B-A3B-4bit; dense 1.33 GB + shared_expert exact Q4):
//       * FisherC (default): L0..1, L39 = NativeQ4; L2..3, L37..38 = R3.5 (or Q4); bulk L4..36 = R3.0 (3.05 bpw)
//                            -> -5.21 GB RAM (18.12 -> 12.91 GB), KL_inc = 0.0135
//       * FisherA (fast):    L0..1, L39 = NativeQ4; L2..3, L37..38 = R3.5 (or Q4); bulk L4..36 = R2.5 (2.55 bpw)
//                            -> -6.87 GB RAM (18.12 -> 11.25 GB)
//       * FisherE (simple):  L0..1, L39 = NativeQ4; bulk L2..38 = R3.0 (-5.41 GB, single-rate R3.0)
//   - Runtime Metal 3.0 kernels (loaded at runtime from shaders/qtip_moe.metal, ZERO embedded metallib bloat):
//       * V4 Zero-Branch Compile-Time-Constant-Shift 32-lane SOA + Zero-LUT Poly7-BT (V=2 across all rates)
//       * M=1 fused FWHT+gate_up+SwiGLU & fused FWHT+down+deterministic slot-order reduce (2 dispatches total!)
//       * M=2..16 hybrid GPU-bucketed indirect dispatch: cnt<=2 -> V4 SOA, cnt>=3 -> simdgroup_half8x8 MMA8
#pragma once

#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mi {

class MetalContext;

// Quantization rate per MoE layer (unified V=2 Zero-LUT Poly7-BT across all rates).
enum class QtipRate : uint8_t {
    NativeQ4 = 0,  // Keep native on-disk Q4_G64 (0 incremental error; used for endpoint L0..1, L39)
    R20      = 20, // R=2.0: B=4, V=2, pay_u32=16, 4096 edges (Zero-LUT Poly7-BT)
    R25      = 25, // R=2.5: B=5, V=2, pay_u32=20, 8192 edges (Zero-LUT Poly7-BT)
    R30      = 30, // R=3.0: B=6, V=2, pay_u32=24, 16384 edges (Zero-LUT Poly7-BT)
    R35      = 35, // R=3.5: B=7, V=2, pay_u32=28, 32768 edges (Zero-LUT Poly7-BT)
};

// High-level multi-layer Fisher-WF bit-allocation policies.
enum class QtipMoeMode : uint8_t {
    Off       = 0,
    FisherC   = 1, // Default: L0..1,39=Q4; L2..3,37..38=R3.5 (or Q4); bulk=R3.0 (-5.21 GB, KL_inc=0.0135)
    FisherA   = 2, // Fast:    L0..1,39=Q4; L2..3,37..38=R3.5 (or Q4); bulk=R2.5 (-6.87 GB)
    FisherE   = 3, // Simple:  L0..1,39=Q4; bulk=R3.0 (-5.41 GB, 1-rate R3.0 TG-LUT)
    Uniform20 = 4,
    Uniform25 = 5,
    Uniform30 = 6,
    Uniform35 = 7,
    Fisher2   = 8, // 16 GB Mac (uniform-per-layer): L0..1,39=Q4; L2..3,37..38=R2.5; bulk=R2.0 (~10.9 GB)
    Fisher16G = 9, // 16 GB Mac Wave-3 Fisher: L0..1,39=Q4; L2..3,37..38=(2.5/2.5/3.5); bulk=(2.0/2.0/3.0) (~11.6 GB)
    FisherW3  = 10,// Wave-3 Q4-equiv sweet spot: L0..1,39=Q4; L2..3,37..38=(2.5/3.0/3.5); bulk=(2.0/2.5/3.0) (~12.2 GB)
    FisherHQ  = 11,// 24 GB+ Mac Wave-3 HQ: L0..1,39=Q4; L2..3,37..38=(3.0/3.5/3.5); bulk=(2.5/3.0/3.5) (~14.4 GB)
};

inline QtipMoeMode parse_qtip_moe_mode(const std::string& s) noexcept {
    if (s == "fisher-c" || s == "fisher_c" || s == "balanced" || s == "default" || s == "on" || s == "1") {
        return QtipMoeMode::FisherC;
    }
    if (s == "fisher-a" || s == "fisher_a" || s == "fast") {
        return QtipMoeMode::FisherA;
    }
    if (s == "fisher-e" || s == "fisher_e" || s == "simple" || s == "simple30") {
        return QtipMoeMode::FisherE;
    }
    if (s == "fisher-2" || s == "fisher_2" || s == "compact") {
        return QtipMoeMode::Fisher2;
    }
    if (s == "fisher-16g" || s == "fisher_16g" || s == "16gb") {
        return QtipMoeMode::Fisher16G;
    }
    if (s == "fisher-w3" || s == "fisher_w3" || s == "w3" || s == "wave3") {
        return QtipMoeMode::FisherW3;
    }
    if (s == "fisher-hq" || s == "fisher_hq" || s == "hq") {
        return QtipMoeMode::FisherHQ;
    }
    if (s == "r20" || s == "2.0" || s == "uniform20") return QtipMoeMode::Uniform20;
    if (s == "r25" || s == "2.5" || s == "uniform25") return QtipMoeMode::Uniform25;
    if (s == "r30" || s == "3.0" || s == "uniform30") return QtipMoeMode::Uniform30;
    if (s == "r35" || s == "3.5" || s == "uniform35") return QtipMoeMode::Uniform35;
    return QtipMoeMode::Off;
}

inline const char* qtip_moe_mode_name(QtipMoeMode m) noexcept {
    switch (m) {
        case QtipMoeMode::FisherC:   return "fisher_c";
        case QtipMoeMode::FisherA:   return "fisher_a";
        case QtipMoeMode::FisherE:   return "fisher_e";
        case QtipMoeMode::Fisher2:   return "fisher_2";
        case QtipMoeMode::Fisher16G: return "fisher_16g";
        case QtipMoeMode::FisherW3:  return "fisher_w3";
        case QtipMoeMode::FisherHQ:  return "fisher_hq";
        case QtipMoeMode::Uniform20: return "r20";
        case QtipMoeMode::Uniform25: return "r25";
        case QtipMoeMode::Uniform30: return "r30";
        case QtipMoeMode::Uniform35: return "r35";
        default:                     return "off";
    }
}

inline const char* qtip_rate_name(QtipRate r) noexcept {
    switch (r) {
        case QtipRate::R20:      return "r20";
        case QtipRate::R25:      return "r25";
        case QtipRate::R30:      return "r30";
        case QtipRate::R35:      return "r35";
        case QtipRate::NativeQ4: return "q4";
    }
    return "q4";
}

// Returns trellis parameters for a QTIP rate (returns false for NativeQ4 / unknown).
inline bool qtip_rate_params(QtipRate r,
                             uint32_t& out_B,
                             uint32_t& out_V,
                             uint32_t& out_pay_u32,
                             uint32_t& out_n_edges) noexcept {
    constexpr uint32_t kL = 8u;
    switch (r) {
        case QtipRate::R20:
            out_B = 4u; out_V = 2u; out_pay_u32 = 16u; out_n_edges = 1u << (kL + 4u);
            return true;
        case QtipRate::R25:
            out_B = 5u; out_V = 2u; out_pay_u32 = 20u; out_n_edges = 1u << (kL + 5u);
            return true;
        case QtipRate::R30:
            out_B = 6u; out_V = 2u; out_pay_u32 = 24u; out_n_edges = 1u << (kL + 6u);
            return true;
        case QtipRate::R35:
            out_B = 7u; out_V = 2u; out_pay_u32 = 28u; out_n_edges = 1u << (kL + 7u);
            return true;
        default:
            out_B = 0u; out_V = 0u; out_pay_u32 = 0u; out_n_edges = 0u;
            return false;
    }
}

// Exact effective bits-per-weight for a projection of input width K (payload + 8/256 tail + 16/K fp16 row scale).
inline double qtip_effective_bpw(QtipRate r, uint32_t K) noexcept {
    if (r == QtipRate::NativeQ4) return 4.5;
    const double base_r = static_cast<double>(static_cast<uint8_t>(r)) * 0.1;
    return base_r + (8.0 / 256.0) + (K > 0u ? (16.0 / static_cast<double>(K)) : 0.0);
}

// Constant parameter structs matching shaders/qtip_moe.metal ABI.
struct QtipMoeParams {
    uint32_t E       = 256;
    uint32_t D       = 2048;
    uint32_t I       = 512;
    uint32_t M       = 1;
    uint32_t top_k   = 8;
    uint32_t HC      = 0;
    uint32_t seed_gu = 0;
    uint32_t seed_dn = 0;
};
static_assert(sizeof(QtipMoeParams) == 32, "QtipMoeParams ABI mismatch");

struct QtipMoeItem {
    uint32_t expert_id = 0;
    uint32_t slot_off  = 0;
    uint32_t tok_count = 0;
    uint32_t pad0      = 0;
};
static_assert(sizeof(QtipMoeItem) == 16, "QtipMoeItem ABI mismatch");

struct QtipFwhtParams {
    uint32_t num_rows = 0;
    uint32_t K        = 0;
    uint32_t seed     = 0;
    uint32_t pad0     = 0;
};
static_assert(sizeof(QtipFwhtParams) == 16, "QtipFwhtParams ABI mismatch");

struct QtipDequantParams {
    uint32_t N          = 0;
    uint32_t K          = 0;
    uint32_t expert_idx = 0;
    uint32_t pad0       = 0;
};
static_assert(sizeof(QtipDequantParams) == 16, "QtipDequantParams ABI mismatch");

// Specification for one MoE layer inside QtipMoeCache.
struct QtipMoeLayerSpec {
    uint32_t    layer_idx  = 0;
    std::string src_prefix;            // e.g. "model.layers.10.mlp.switch_mlp"
    uint32_t    E          = 256;
    uint32_t    D          = 2048;     // must be multiple of 256
    uint32_t    I          = 512;      // must be multiple of 256
    QtipRate    rate       = QtipRate::R30;      // gate_proj rate (and default for up/down when NativeQ4)
    QtipRate    rate_up    = QtipRate::NativeQ4; // optional independent up_proj rate (NativeQ4 => inherit `rate`)
    QtipRate    rate_down  = QtipRate::NativeQ4; // optional independent down_proj rate (NativeQ4 => inherit `rate`)
    uint32_t    seed_gu    = 0;        // deterministic Block-256 FWHT sign seed for X (shared by gate & up)
    uint32_t    seed_dn    = 0;        // deterministic Block-256 FWHT sign seed for MID (down input)

    QtipRate eff_rate_gate() const noexcept { return rate; }
    QtipRate eff_rate_up() const noexcept {
        return (rate == QtipRate::NativeQ4) ? QtipRate::NativeQ4
                                            : (rate_up == QtipRate::NativeQ4 ? rate : rate_up);
    }
    QtipRate eff_rate_down() const noexcept {
        return (rate == QtipRate::NativeQ4) ? QtipRate::NativeQ4
                                            : (rate_down == QtipRate::NativeQ4 ? rate : rate_down);
    }
};

// Zero-copy Metal view of one QTIP-256st projection [E, N, K].
struct QtipProjView {
    TensorView pay;    // [E, N/32, K/256, pay_u32, 32] uint32 (32-lane SOA)
    TensorView tail;   // [E, N/32, K/256, 32]          uint8  (1 byte/256w)
    TensorView scales; // [E, N]                        fp16
    uint32_t   N = 0;
    uint32_t   K = 0;

    bool valid() const noexcept {
        return pay.buffer != nil && tail.buffer != nil && scales.buffer != nil && N > 0u && K > 0u;
    }
};

// Zero-copy Metal view of one QTIP-256st MoE layer (valid() == false when kept as NativeQ4).
struct QtipMoeLayerView {
    QtipProjView gate; // [E, I, D]
    QtipProjView up;   // [E, I, D]
    QtipProjView down; // [E, D, I]
    uint32_t layer_idx = 0;
    uint32_t E         = 0;
    uint32_t D         = 0;
    uint32_t I         = 0;
    QtipRate rate      = QtipRate::NativeQ4; // gate_proj rate
    QtipRate rate_up   = QtipRate::NativeQ4; // NativeQ4 => inherit `rate`
    QtipRate rate_down = QtipRate::NativeQ4; // NativeQ4 => inherit `rate`
    uint32_t seed_gu   = 0;
    uint32_t seed_dn   = 0;

    QtipRate eff_rate_gate() const noexcept { return rate; }
    QtipRate eff_rate_up() const noexcept {
        return (rate == QtipRate::NativeQ4) ? QtipRate::NativeQ4
                                            : (rate_up == QtipRate::NativeQ4 ? rate : rate_up);
    }
    QtipRate eff_rate_down() const noexcept {
        return (rate == QtipRate::NativeQ4) ? QtipRate::NativeQ4
                                            : (rate_down == QtipRate::NativeQ4 ? rate : rate_down);
    }

    bool valid() const noexcept {
        return rate != QtipRate::NativeQ4 &&
               gate.valid() && up.valid() && down.valid() &&
               E > 0u && D > 0u && I > 0u;
    }
};

// Disk-backed 4096B-aligned MAP_SHARED QTIP-256st MoE weight cache.
class QtipMoeCache {
public:
    QtipMoeCache() = default;
    ~QtipMoeCache();

    QtipMoeCache(const QtipMoeCache&) = delete;
    QtipMoeCache& operator=(const QtipMoeCache&) = delete;

    // Convenience helper to construct the 40-layer Qwen4-35B-A3B Fisher-WF / uniform spec table.
    // When `use_q4_for_r35_tiers == true`, L2..3 & L37..38 stay NativeQ4 instead of R3.5.
    static std::vector<QtipMoeLayerSpec> build_qwen4_specs(QtipMoeMode mode,
                                                           uint32_t num_layers = 40,
                                                           uint32_t E = 256,
                                                           uint32_t D = 2048,
                                                           uint32_t I = 512,
                                                           bool use_q4_for_r35_tiers = false);

    // Opens a validated MAP_SHARED disk cache (`qtip_moe_<mode>_<sha16>.bin`) with <1 ms warm
    // `newBufferWithBytesNoCopy:` reopen, or builds it atomically (.tmp -> fsync -> rename) from
    // on-disk Q4_G64 (or native BF16 when `bf16_src_dir` is set) safetensors on first use.
    bool open_or_build(id device,
                       const std::string& model_dir,
                       const std::vector<QtipMoeLayerSpec>& specs,
                       QtipMoeMode mode = QtipMoeMode::FisherC,
                       const std::string& cache_dir_override = "",
                       MetalContext* ctx = nullptr,
                       const std::string& bf16_src_dir = "",
                       const std::string& hessian_path = "");

    // Opens a self-contained pre-encoded `<model_dir>/qtip_moe.bin` directly with 0 ms encode time
    // and no source-shard fingerprint check (validates header, geometry, and section bounds).
    bool open_standalone(id device,
                         const std::string& bin_path,
                         uint32_t expected_layers,
                         uint32_t expected_E,
                         uint32_t expected_D,
                         uint32_t expected_I);

    // Builds a portable, fingerprint-independent standalone `qtip_moe.bin` directly from BF16
    // (or Q4_G64) source safetensors into `out_bin_path`, optionally using calibrated Hessians for LDLQ.
    static bool export_standalone_bin(const std::string& src_dir,
                                      const std::vector<QtipMoeLayerSpec>& specs,
                                      QtipMoeMode mode,
                                      const std::string& out_bin_path,
                                      MetalContext* ctx = nullptr,
                                      const std::string& hessian_path = "");

    void release();

    bool ready() const noexcept { return ready_; }
    QtipMoeMode mode() const noexcept { return mode_; }
    size_t num_layers() const noexcept { return layers_.size(); }
    bool has_qtip_layer(size_t idx) const noexcept { return idx < layers_.size() && layers_[idx].valid(); }
    const QtipMoeLayerView& layer(size_t idx) const;
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    const std::string& cache_path() const noexcept { return cache_path_; }
    double last_open_ms() const noexcept { return last_open_ms_; }
    bool last_open_was_hit() const noexcept { return last_open_was_hit_; }

    // Underlying NoCopy MTLBuffers for MTLResidencySet registration.
    std::vector<id> mtl_buffers() const;

    // ------------------------------------------------------------------------
    // Pure CPU Reference & Offline Encoding Primitives (also used by tests)
    // ------------------------------------------------------------------------

    // Builds the exact bit-identical Zero-LUT 1Mul + 0x3C00 Half2 BitTrick + Poly7-BT FP16 codebook
    // for `rate` (size is `n_edges * 2` uint16s, interleaved `half2`, 0 bit diffs vs GPU `qtip_poly7_bt`).
    static void build_codebook_f16(QtipRate rate, std::vector<uint16_t>& out_lut_f16);

    // Deterministic +/-1 sign for Block-256 FWHT column `col` (matches GPU `qtip_sign` bit-for-bit).
    static float fwht_sign(uint32_t seed, uint32_t col) noexcept;

    // Applies `out[r, :] = blkdiag(H_256) * (sign(seed, :) * in[r, :])` for `num_rows` rows of width K (K % 256 == 0).
    static void fwht256_rows_f32(const float* in, float* out, uint32_t num_rows, uint32_t K, uint32_t seed);

    // Inverse Block-256 FWHT: `out[r, :] = sign(seed, :) * (blkdiag(H_256) * in[r, :])`.
    static void ifwht256_rows_f32(const float* in, float* out, uint32_t num_rows, uint32_t K, uint32_t seed);

    // Encodes one FP32 matrix W[N, K] (N % 32 == 0, K % 256 == 0) into V4 32-lane SOA PAY + TAIL + FP16 SCALES
    // using exact L=8 Viterbi with FP16 Micro-LUT edges. If `apply_fwht == true`, applies Block-256 FWHT first.
    // Optionally writes the exact reconstructed rotated-domain matrix into `out_W_rot_hat`.
    static void encode_matrix_f32(const float* W_raw,
                                  uint32_t N,
                                  uint32_t K,
                                  QtipRate rate,
                                  uint32_t fwht_seed,
                                  bool apply_fwht,
                                  std::vector<uint32_t>& out_pay,
                                  std::vector<uint8_t>& out_tail,
                                  std::vector<uint16_t>& out_scales,
                                  std::vector<float>* out_W_rot_hat = nullptr);

    // Exact bit-accurate CPU decoder of V4 SOA PAY + TAIL + FP16 SCALES into rotated-domain FP32 W_rot[N, K].
    static void decode_matrix_f32(const uint32_t* pay,
                                  const uint8_t* tail,
                                  const uint16_t* scales,
                                  uint32_t N,
                                  uint32_t K,
                                  QtipRate rate,
                                  float* out_W_rot_hat);

    // Decodes and applies inverse Block-256 FWHT to recover weight-space W_hat[N, K].
    static void decode_matrix_unrotated_f32(const uint32_t* pay,
                                            const uint8_t* tail,
                                            const uint16_t* scales,
                                            uint32_t N,
                                            uint32_t K,
                                            QtipRate rate,
                                            uint32_t fwht_seed,
                                            float* out_W_hat);

private:
    bool ready_ = false;
    bool last_open_was_hit_ = false;
    QtipMoeMode mode_ = QtipMoeMode::Off;
    double last_open_ms_ = 0.0;
    std::string cache_path_;
    std::shared_ptr<MmapRegion> region_;
    size_t file_size_ = 0;
    size_t mapped_bytes_ = 0;
    std::vector<MappedSubRange> sub_ranges_;
    std::vector<QtipMoeLayerView> layers_;
};

// Runtime Metal 3.0 QTIP-256st MoE compute encoder (loads shaders/qtip_moe.metal at runtime).
class QtipMoeEncoder {
public:
    QtipMoeEncoder() = default;
    ~QtipMoeEncoder();

    QtipMoeEncoder(const QtipMoeEncoder&) = delete;
    QtipMoeEncoder& operator=(const QtipMoeEncoder&) = delete;

    // Compiles/loads `shader_dir/qtip_moe.metal` at runtime (ZERO embedded metallib bloat,
    // ZERO LUT buffer overhead) and allocates L2-resident scratch buffers for M <= max_m.
    bool init(MetalContext& ctx,
              const std::string& shader_dir,
              uint32_t E = 256,
              uint32_t D = 2048,
              uint32_t I = 512,
              uint32_t top_k = 8,
              uint32_t HC = 4,
              uint32_t max_m = 512);

    void release();
    bool ready() const noexcept { return ready_; }

    // Drop-in routed MoE forward matching Qwen4's qwen4_moe.mm inputs:
    //   - `x_buf`          : half  [M, D]
    //   - `expert_ids`     : uint  [M, top_k]
    //   - `expert_weights` : float [M, top_k]
    //   - `out_buf`        : float [M, D] (written)
    // Automatically selects M=1 fused 2-dispatch path (in-register FWHT) or M=2..max_m hybrid SOA+MMA8+MMA16 path.
    // Supports non-zero byte offsets on x_buf / expert_ids / expert_weights / out_buf for zero-copy slicing.
    void encode_moe(id enc,
                    const QtipMoeLayerView& lv,
                    id x_buf,
                    id expert_ids,
                    id expert_weights,
                    uint32_t M,
                    id out_buf,
                    size_t x_offset = 0u,
                    size_t ids_offset = 0u,
                    size_t wts_offset = 0u,
                    size_t out_offset = 0u) const;

    // Full Qwen4 decode/verify/prefill drop-in matching `qwen4_moe.mm::encode_inject`:
    //   - When `sh_out_h == nil`: routed QTIP gate_up+SwiGLU -> mid_buf[0..M*top_k), plus fused Q4 shared down.
    //   - When `sh_out_h != nil`: uses precomputed half[M, D] shared output (from tiled MMA dnt64 or ANE PACK_SH)
    //     and internal `mid_`, skipping scalar Q4 shared-down GEMV (supports zero-copy chunk offsets!).
    void encode_gu_dn_inject(id enc,
                             const QtipMoeLayerView& lv,
                             const TensorView& sh_dn_w,
                             const TensorView& sh_dn_s,
                             const TensorView& sh_dn_b,
                             id x_buf,
                             id expert_ids,
                             id expert_weights,
                             id sg_buf,
                             id mid_buf,
                             id out_buf,
                             id h_buf,
                             id inject_buf,
                             uint32_t M,
                             bool inject_hc = true,
                             id sh_out_h = nil,
                             size_t sh_out_offset = 0u,
                             size_t x_offset = 0u,
                             size_t ids_offset = 0u,
                             size_t wts_offset = 0u,
                             size_t sg_offset = 0u,
                             size_t out_offset = 0u) const;

    // In-place add of external shared-expert output (half[M, D], e.g. ANE PACK_SH) scaled by sg_buf[M] into out_buf.
    void encode_add_shared(id enc,
                           id out_buf,
                           id sh_out_h,
                           size_t sh_out_offset,
                           id sg_buf,
                           uint32_t M) const;

    // Standalone Block-256 FWHT utility kernel (`qtip_fwht256_f16`).
    void encode_fwht256(id enc,
                        id x_in_f16,
                        id x_out_f16,
                        uint32_t num_rows,
                        uint32_t K,
                        uint32_t seed,
                        size_t x_in_offset = 0u) const;

    // Standalone exact GPU weight-decode verification kernel (writes rotated-domain FP32 [N, K]).
    void encode_dequant_verify(id enc,
                               const QtipProjView& pv,
                               QtipRate rate,
                               uint32_t expert_idx,
                               id out_f32) const;

    // All GPU buffers owned by the encoder (L2-resident scratch buffers) for MTLResidencySet.
    std::vector<id> mtl_buffers() const;
    std::vector<id> scratch_buffers() const;

    // Diagnostic / unit-test buffer accessor.
    id bucket_counts_buffer() const noexcept { return bucket_counts_; }

private:
    static int rate_slot(QtipRate rate) noexcept;

    bool ready_ = false;
    uint32_t E_ = 0, D_ = 0, I_ = 0, top_k_ = 0, HC_ = 0, max_m_ = 0;

    // Pipelines indexed by rate slot: 0=R20, 1=R25, 2=R30, 3=R35 (GU indexed by [rs_gate][rs_up]).
    id pso_fwht256_            = nil;
    id pso_bucket_sort_        = nil;
    id pso_reduce_weighted_    = nil;
    id pso_reduce_inject_      = nil;
    id pso_reduce_sh_buf_      = nil;
    id pso_add_shared_         = nil;
    id pso_m1_gu_[4][4]        = {};
    id pso_m1_dn_[4]           = {};
    id pso_m1_dn_inject_[4]    = {};
    id pso_moe_gu_sparse_[4][4]  = {};
    id pso_moe_gu_dense_[4][4]   = {};
    id pso_moe_gu_dense16_[4][4] = {};
    id pso_moe_dn_sparse_[4]   = {};
    id pso_moe_dn_dense_[4]    = {};
    id pso_moe_dn_dense16_[4]  = {};
    id pso_dequant_[4]         = {};

    // L2-resident scratch buffers.
    id x_rot_                  = nil; // half  [max_m, D]
    id mid_                    = nil; // half  [max_m * top_k, I]
    id mid_rot_                = nil; // half  [max_m * top_k, I]
    id slots_out_              = nil; // float [max_m * top_k, D]
    id sorted_slots_           = nil; // uint  [max_m * top_k]
    id items_sparse_           = nil; // QtipMoeItem [max_items]
    id items_dense_            = nil; // QtipMoeItem [max_items]
    id items_dense16_          = nil; // QtipMoeItem [max_items]
    id dispatch_args_          = nil; // 6 x uint4 indirect dispatch args (96 bytes)
    id bucket_counts_          = nil; // uint  [4] ({n_sparse, n_dense8, total_slots, n_dense16})
};

} // namespace mi
