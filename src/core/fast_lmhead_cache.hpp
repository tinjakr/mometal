// ============================================================================
// fast_lmhead_cache.hpp — Zero-Calibration Two-Stage `WtOnly_L+0.2W` +
// Folded Hadamard + `Q2_0x3C00` / `Q4_G64` Metal 3.0 `FastLmHead` Engine
//
// Core module (`namespace mi`):
//   1. `FastLmHeadCache` — Zero-calibration Apple AMX cache builder (< 1.4s
//      Qwen3.8-27B, < 0.5s Qwen4-35B-A3B) + atomic `.tmp -> rename` disk cache
//      (`lmhead_svd_<mode>_<sha16>.bin`, 4096B page-aligned, SHA-256 verified,
//      single `mmap(MAP_SHARED)` + `newBufferWithBytesNoCopy:` zero-copy load).
//   2. `FastLmHeadEncoder` — Runtime-loaded Metal 3.0 GPU pipeline (ZERO
//      embedded metallib bloat; zero CPU sync; supports M = 1..256):
//        * Stage-0: FP16 GEMV (M=1) / Split-K 32x32 FP16 MMA (M=2..256).
//        * Stage-1: Q2_0x3C00 (2.25 bpw Apple9 0x3C00 magic unpack) or Q4_G64
//                   (4.50 bpw), SLC-hot (35.8 MB for Q2 r=512 / Q4 r=256).
//        * Top-K:   100% deterministic zero-atomic-contention 10-bit order-
//                   preserving FP16 radix selection.
//        * Stage-2: Bit-exact native Q4_G64 OR Tile288/Tile272 refinement:
//                     - M = 1..4:   Per-token gather (`s2_gather_per_tok`).
//                     - M = 5..256: 2-bucket hybrid row-inverted
//                                   (`s2_row_inv_sparse_fast` FP32 acc +
//                                    `s2_row_inv_vhot_mma64` indexed 64x64 MMA)
//                                   via indirect dispatch (zero CPU sync).
//        * Tail-Z:  Zero-extra-DRAM `EmpSigMGF` residual-tail log(Z_tail)
//                   estimation for T > 0 sampling, SMC & `verify_wide_dag_btv`.
// ============================================================================
#pragma once

#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mi {

// ----------------------------------------------------------------------------
// 1. Modes, Formats, and CLI/Env Parsing
// ----------------------------------------------------------------------------

enum class FastLmHeadMode : uint8_t {
    Off   = 0, // Native brute-force Q4_G64 / Tile288 lm_head
    SlcQ2 = 1, // RECOMMENDED DEFAULT: r=512 Q2_0x3C00 + Folded Hadamard (35.8 MB U_r, SLC-hot)
    SlcQ4 = 2, // Max-Speed M=1..256:  r=256 Q4_G64    + Folded Hadamard (35.8 MB U_r, SLC-hot)
    HqQ2  = 3, // Max-Fidelity T=1.0:  r=1024 Q2_0x3C00 + Folded Hadamard (71.5 MB U_r, K=4096 100%)
    HqQ4  = 4, // Reference Q4 r=512:  r=512 Q4_G64    + Folded Hadamard (71.5 MB U_r)
};

enum class FastLmHeadStage1Format : uint32_t {
    Q4_G64    = 0, // 4.50 bpw (uint32 W[V, r/8], bf16 S[V, r/64], bf16 B[V, r/64])
    Q2_0x3C00 = 1, // 2.25 bpw (uint32 W[V, r/16], fp16 S[V, r/64], Apple9 0x3C00 magic unpack)
};

enum class FastLmHeadTailMode : uint8_t {
    Truncated    = 0, // Greedy argmax / top-K truncated softmax (T=0.0, T<=0.6)
    EmpSigMGF    = 1, // Zero-DRAM empirical-sigma Gaussian MGF tail-Z correction (T=1.0)
    RareFallback = 2, // EmpSigMGF + caller exact full-vocab fallback on ~0.1%-0.5% tail draws
};

inline FastLmHeadMode parse_fast_lmhead_mode(const std::string& s) noexcept {
    if (s == "slc_q2" || s == "q2" || s == "on" || s == "1" || s == "auto") return FastLmHeadMode::SlcQ2;
    if (s == "slc_q4" || s == "q4" || s == "fast" || s == "2")              return FastLmHeadMode::SlcQ4;
    if (s == "hq_q2"  || s == "hq" || s == "r1024" || s == "3")             return FastLmHeadMode::HqQ2;
    if (s == "hq_q4"  || s == "r512_q4" || s == "4")                        return FastLmHeadMode::HqQ4;
    return FastLmHeadMode::Off;
}

inline const char* fast_lmhead_mode_name(FastLmHeadMode m) noexcept {
    switch (m) {
        case FastLmHeadMode::SlcQ2: return "slc_q2_r512";
        case FastLmHeadMode::SlcQ4: return "slc_q4_r256";
        case FastLmHeadMode::HqQ2:  return "hq_q2_r1024";
        case FastLmHeadMode::HqQ4:  return "hq_q4_r512";
        default:                    return "off";
    }
}

inline uint32_t fast_lmhead_rank(FastLmHeadMode m) noexcept {
    switch (m) {
        case FastLmHeadMode::SlcQ4: return 256u;
        case FastLmHeadMode::SlcQ2: return 512u;
        case FastLmHeadMode::HqQ4:  return 512u;
        case FastLmHeadMode::HqQ2:  return 1024u;
        default:                    return 0u;
    }
}

inline FastLmHeadStage1Format fast_lmhead_format(FastLmHeadMode m) noexcept {
    return (m == FastLmHeadMode::SlcQ2 || m == FastLmHeadMode::HqQ2)
               ? FastLmHeadStage1Format::Q2_0x3C00
               : FastLmHeadStage1Format::Q4_G64;
}

inline uint32_t fast_lmhead_default_k(FastLmHeadMode m, uint32_t D) noexcept {
    // Qwen4 (D=2048): r=512 covers 25% of full space -> K=4096 hits 100.0% real / 99.8% OOD.
    // Qwen3.8 (D=5120): HqQ2 (r=1024) hits 100.0% at K=4096; SlcQ2/SlcQ4 use K=8192 for 100.0%.
    if (D <= 2048u) return 4096u;
    return (m == FastLmHeadMode::HqQ2) ? 4096u : 8192u;
}

// ----------------------------------------------------------------------------
// 2. On-Disk Binary Cache ABI (`lmhead_svd_<mode>_<sha16>.bin`)
//    All payload tensors are 4096-byte page-aligned so a single `mmap(MAP_SHARED)`
//    + `newBufferWithBytesNoCopy:` binds directly to Metal 3.0 with ZERO copy.
// ----------------------------------------------------------------------------

static constexpr char     kFastLmHeadMagic[8] = {'M','M','L','M','H','0','0','1'};
static constexpr uint32_t kFastLmHeadVersion  = 1u;
static constexpr uint32_t kFastLmHeadPageSize = 4096u;
static constexpr uint32_t kFastLmHeadMaxM     = 256u;

enum FastLmHeadFlags : uint32_t {
    kFastLmHeadFlagHadamardFolded = 1u << 0, // V_r = H_r @ Q_r (signed FWHT folded offline)
    kFastLmHeadFlagWeightOnlyCov  = 1u << 1, // Basis built from Sigma_L + alpha_w * C_W (zero cal)
    kFastLmHeadFlagRowCentered    = 1u << 2, // U_r = (W_lm - w_mean) @ V_r^T (rank-1 mean removed)
};

struct alignas(64) FastLmHeadFileHeader {
    char     magic[8];          // "MMLMH001"
    uint32_t version;           // 1
    uint32_t format;            // FastLmHeadStage1Format (0=Q4_G64, 1=Q2_0x3C00)
    uint32_t flags;             // FastLmHeadFlags bitmask
    uint32_t V;                 // Vocab size (e.g. 248320)
    uint32_t D;                 // Hidden dim (5120 for Qwen3.8, 2048 for Qwen4)
    uint32_t r;                 // Subspace rank (power of 2, multiple of 64; e.g. 256/512/1024)
    uint32_t group_size;        // 64
    uint32_t hadamard_seed;     // 42 (deterministic splitmix64 Rademacher sign pattern)
    float    alpha_w;           // 0.20f (weight on trace-normalized W_lm Gram C_W)
    float    captured_trace;    // Diagnostic: fraction of Sigma trace captured by top-r
    uint32_t header_bytes;      // 4096 (first tensor starts at byte offset 4096)
    uint32_t reserved0;

    // 4096-byte page-aligned offsets & exact byte sizes inside the file:
    uint64_t off_vr;            // FP16 V_r [r, D] (row-major; 2.6-10.5 MB)
    uint64_t sz_vr;
    uint64_t off_u_w;           // Packed U_r weights: Q4 [V, r/8] u32 or Q2 [V, r/16] u32
    uint64_t sz_u_w;
    uint64_t off_u_s;           // Scales: Q4 [V, r/64] bf16 or Q2 [V, r/64] fp16
    uint64_t sz_u_s;
    uint64_t off_u_b;           // Biases: Q4 [V, r/64] bf16 (0 if Q2_0x3C00)
    uint64_t sz_u_b;
    uint64_t total_file_bytes;  // Exact page-rounded file size

    uint8_t  fingerprint[32];   // SHA-256(shards + spec + hyperparams)
    uint8_t  reserved1[32];     // Pad to exact 192 bytes (3 cachelines)
};
static_assert(sizeof(FastLmHeadFileHeader) == 192u, "FastLmHeadFileHeader ABI must be 192 bytes");

// ----------------------------------------------------------------------------
// 3. Metal 3.0 Shader ABI Structs (Bit-Identical to `shaders/fast_lmhead.metal`)
// ----------------------------------------------------------------------------

struct alignas(16) FastLmHeadQmmParams {
    uint32_t M     = 0;
    uint32_t N     = 0;
    uint32_t K     = 0;
    uint32_t extra = 0; // Stage0: K_SPLIT; Stage1: mode; Stage2 raw: aligned16; Stage2 tile: (is272<<8)|exp_base
};
static_assert(sizeof(FastLmHeadQmmParams) == 16u, "FastLmHeadQmmParams ABI must be 16 bytes");

struct alignas(16) FastLmHeadTopkParams {
    uint32_t M        = 0;
    uint32_t V        = 0;
    uint32_t K        = 0;
    uint32_t words    = 0;    // ceil(M / 32), in [1..8] for M <= 256
    uint32_t vhot_thr = 8u;   // popcount >= vhot_thr -> Bucket B (Indexed 64x64 FP16 MMA)
    uint32_t n_tg_x   = 16u;  // Threadgroups along V for hist10 / compact / mask / tailz (<= 32)
    float    inv_T    = 1.0f; // 1.0f / temperature for EmpSigMGF tail-Z
    uint32_t flags    = 0u;   // bit0: use_row_inv (counters[2+m] vs K); bit1: write_counts
};
static_assert(sizeof(FastLmHeadTopkParams) == 32u, "FastLmHeadTopkParams ABI must be 32 bytes");

// 48-byte 16B-aligned row entry for 2-Bucket Row-Inverted Stage-2 (supports M = 1..256!).
struct alignas(16) FastLmHeadActiveRow {
    uint32_t row  = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
    uint32_t m[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}; // 256-bit active-token bitmask
};
static_assert(sizeof(FastLmHeadActiveRow) == 48u, "FastLmHeadActiveRow must match Metal 48B layout");

struct alignas(8) FastLmHeadArgmaxOut {
    uint32_t idx = 0;
    float    val = 0.0f;
};
static_assert(sizeof(FastLmHeadArgmaxOut) == 8u, "FastLmHeadArgmaxOut ABI must be 8 bytes");

// Per-token output metadata for EmpSigMGF + Rare-Fallback exact T>0 sampling.
struct alignas(16) FastLmHeadTailZMeta {
    float lse_shortlist = 0.0f; // Exact logsumexp(z_S / T) over Stage-2 top-K shortlist S
    float lse_tail_est  = 0.0f; // Stage-1 lse(z_hat_{V\S} / T) + c_m/T + 0.5 * sigma_emp^2 / T^2
    float sigma_emp     = 0.0f; // Empirical residual std from shortlist bottom half
    float p_tail        = 0.0f; // Estimated tail probability = exp(lse_tail_est - lse_total)
};
static_assert(sizeof(FastLmHeadTailZMeta) == 16u, "FastLmHeadTailZMeta ABI must be 16 bytes");

// ----------------------------------------------------------------------------
// 4. Model Specification & Weight Views (Qwen3.8 Dense + Qwen4 MoE + Synthetic)
// ----------------------------------------------------------------------------

struct FastLmHeadSpec {
    std::string model_tag;            // "qwen38_27b" or "qwen4_35b_a3b"
    std::string lm_head_prefix;       // "language_model.lm_head" or "lm_head"
    std::string final_norm_key;       // "language_model.model.norm.weight" or "model.hyper_connection_mixer.hc_norm.weight"
    std::string last_o_proj_prefix;   // "language_model.model.layers.63.self_attn.o_proj" or "model.layers.39.self_attn.o_proj"
    std::string last_down_prefix;     // Dense down_proj OR MoE shared_expert.down_proj
    std::string last_moe_down_prefix; // Empty for dense; "model.layers.39.mlp.switch_mlp.down_proj" for Qwen4 MoE

    uint32_t V                = 248320u;
    uint32_t D                = 5120u;
    uint32_t o_proj_in_dim    = 6144u;
    uint32_t down_in_dim      = 17408u;
    uint32_t moe_num_sample   = 0u;     // 0 for dense; 64 sampled routed experts for Qwen4 (< 0.05s)
    uint32_t moe_expert_dim   = 0u;     // 512 for Qwen4
    uint32_t moe_top_k        = 8u;     // Active experts per token (8 for Qwen4)
    uint32_t hc_num_streams   = 1u;     // 1 for Qwen3.8; 4 for Qwen4 HyperConnection mixer
    float    alpha_w          = 0.20f;  // Weight on trace-normalized W_lm Gram C_W
    uint32_t hadamard_seed    = 42u;
    uint32_t rank_override    = 0u;     // Optional power-of-2 rank override (0 = default from FastLmHeadMode)

    static FastLmHeadSpec for_qwen38(uint32_t V = 248320u, uint32_t D = 5120u) {
        FastLmHeadSpec s;
        s.model_tag          = "qwen38_27b";
        s.lm_head_prefix     = "language_model.lm_head";
        s.final_norm_key     = "language_model.model.norm.weight";
        s.last_o_proj_prefix = "language_model.model.layers.63.self_attn.o_proj";
        s.last_down_prefix   = "language_model.model.layers.63.mlp.down_proj";
        s.V = V; s.D = D; s.o_proj_in_dim = 6144u; s.down_in_dim = 17408u;
        return s;
    }

    static FastLmHeadSpec for_qwen4(uint32_t V = 248320u, uint32_t D = 2048u) {
        FastLmHeadSpec s;
        s.model_tag            = "qwen4_35b_a3b";
        s.lm_head_prefix       = "lm_head";
        s.final_norm_key       = "model.hyper_connection_mixer.hc_norm.weight";
        s.last_o_proj_prefix   = "model.layers.39.self_attn.o_proj";
        s.last_down_prefix     = "model.layers.39.mlp.shared_expert.down_proj";
        s.last_moe_down_prefix = "model.layers.39.mlp.switch_mlp.down_proj";
        s.V = V; s.D = D; s.o_proj_in_dim = 4096u; s.down_in_dim = 512u;
        s.moe_num_sample = 64u; s.moe_expert_dim = 512u; s.moe_top_k = 8u; s.hc_num_streams = 4u;
        return s;
    }
};

// Zero-copy Metal view into the MAP_SHARED `lmhead_svd_*.bin` disk cache.
struct FastLmHeadView {
    TensorView Vr;   // [r, D] FP16 (Hadamard-folded projection matrix)
    TensorView U_w;  // [V, r/8] uint32 (Q4) or [V, r/16] uint32 (Q2_0x3C00)
    TensorView U_s;  // [V, r/64] uint16 (BF16 for Q4, FP16 for Q2)
    TensorView U_b;  // [V, r/64] uint16 (BF16 for Q4; empty/nil for Q2)

    uint32_t               V      = 0;
    uint32_t               D      = 0;
    uint32_t               r      = 0;
    FastLmHeadStage1Format format = FastLmHeadStage1Format::Q2_0x3C00;

    bool valid() const noexcept {
        return Vr.buffer != nil && U_w.buffer != nil && U_s.buffer != nil &&
               (format == FastLmHeadStage1Format::Q2_0x3C00 || U_b.buffer != nil) &&
               V > 0u && D > 0u && r > 0u;
    }

    size_t stage1_weight_bytes() const noexcept {
        return U_w.nbytes + U_s.nbytes + U_b.nbytes;
    }
};

// Native lm_head weight descriptor for Stage-2 exact refinement.
// Supports EITHER raw safetensors Q4_G64 (`W, S, B`, aligned or unaligned!) OR
// lane-interleaved `Tile288` / `Tile272` (`tile`, e.g. `lm_head_.tile` in Qwen3.8 / Qwen4).
struct NativeLmHeadView {
    TensorView W;             // [V, D/8] uint32 (raw safetensors Q4)
    TensorView S;             // [V, D/64] uint16 BF16
    TensorView B;             // [V, D/64] uint16 BF16
    TensorView tile;          // Optional Tile288 / Tile272 buffer (lm_head_.tile)
    uint32_t   V             = 0;
    uint32_t   D             = 0;
    bool       tile_is_272   = false;
    uint16_t   tile_exp_base = 0;
    bool       prefer_tile   = false; // true -> use `tile` when valid even if W/S/B are also set

    bool has_raw() const noexcept {
        return W.valid() && S.valid() && B.valid() && V > 0u && D > 0u;
    }
    bool has_tile() const noexcept {
        return tile.valid() && V > 0u && D > 0u;
    }
    bool use_tile() const noexcept {
        return has_tile() && (prefer_tile || !has_raw());
    }
    bool valid() const noexcept {
        return has_raw() || has_tile();
    }
};
using NativeQ4LmHeadView = NativeLmHeadView;

// ----------------------------------------------------------------------------
// 5. Cache Manager (`FastLmHeadCache`) & GPU Encoder (`FastLmHeadEncoder`)
// ----------------------------------------------------------------------------

// Universal multi-quant builder spec (works for GGUF, BF16/F16/F32, FP8, MLX-Q8/Q6/Q4, Tile288).
using FastLmHeadRowReader = std::function<bool(uint32_t row_start, uint32_t row_count, float* dst_f32)>;

struct FastLmHeadUniversalSpec {
    std::string model_tag;
    std::string fingerprint_salt;
    uint32_t    V             = 0u;
    uint32_t    D             = 0u;
    uint32_t    rank_override = 0u;
    float       alpha_w       = 0.20f;
    uint32_t    hadamard_seed = 42u;
    std::vector<float>  final_norm_gamma; // length D (empty -> ones)
    FastLmHeadRowReader lm_head_reader;   // reads [row_start..row_start+row_count, D] into float

    struct CovMat {
        uint32_t out_dim = 0u; // must equal D
        uint32_t in_dim  = 0u;
        float    weight  = 1.0f;
        FastLmHeadRowReader reader; // reads [row_start..row_start+row_count, in_dim] into float
    };
    std::vector<CovMat> cov_mats;
};

struct FastLmHeadMmapOwner;

class FastLmHeadCache {
public:
    FastLmHeadCache() = default;
    ~FastLmHeadCache();

    FastLmHeadCache(const FastLmHeadCache&) = delete;
    FastLmHeadCache& operator=(const FastLmHeadCache&) = delete;

    // Opens a validated MAP_SHARED cache for (model_dir, spec, mode), or builds it
    // atomically via Apple AMX (`cblas_ssyrk` + q=2 HMT rEig + FWHT + multi-threaded pack)
    // in ~0.37s-1.35s on first use.
    bool open_or_build(id device,
                       const std::string& model_dir,
                       const FastLmHeadSpec& spec,
                       FastLmHeadMode mode,
                       const std::string& cache_dir_override = "");

    // Universal multi-quant variant driven by arbitrary FP32 row readers (GGUF, BF16/F16/F32,
    // FP8, MLX-Q8/Q6, Tile288, etc.). Uses identical AMX SVD + Folded FWHT + atomic disk cache.
    bool open_or_build_universal(id device,
                                 const FastLmHeadUniversalSpec& spec,
                                 FastLmHeadMode mode,
                                 const std::string& cache_dir_override = "");

    void release();

    bool                        ready()        const noexcept { return ready_; }
    const FastLmHeadView&       view()         const noexcept { return view_; }
    const FastLmHeadFileHeader& header()       const noexcept { return header_; }
    size_t                      mapped_bytes() const noexcept { return mapped_bytes_; }
    const std::string&          cache_path()   const noexcept { return cache_path_; }
    double                      last_build_s() const noexcept { return last_build_s_; }
    std::vector<id>             mtl_buffers()  const;

    // Pure CPU helpers exposed for unit testing and offline tooling.
    static void fwht_left_rows(float* M, uint32_t r, uint32_t D, uint32_t seed = 42u) noexcept;
    static void pack_q2_0x3c00(const float* U, uint32_t rows, uint32_t r,
                               uint32_t* W_out, uint16_t* S_out,
                               const float* c_mu = nullptr, uint32_t nthr = 0u);
    static void pack_q4_g64(const float* U, uint32_t rows, uint32_t r,
                            uint32_t* W_out, uint16_t* S_out, uint16_t* B_out,
                            const float* c_mu = nullptr, uint32_t nthr = 0u);

private:
    bool                                 ready_        = false;
    FastLmHeadFileHeader                 header_{};
    FastLmHeadView                       view_{};
    size_t                               mapped_bytes_ = 0;
    std::string                          cache_path_;
    double                               last_build_s_ = 0.0;
    id                                   mtl_buffer_   = nil;
    std::shared_ptr<FastLmHeadMmapOwner> owner_;
};

// Zero-CPU-sync Metal 3.0 command encoder for greedy argmax AND top-K sampling / SMC / Wide-DAG.
class FastLmHeadEncoder {
public:
    FastLmHeadEncoder() = default;
    ~FastLmHeadEncoder();

    FastLmHeadEncoder(const FastLmHeadEncoder&) = delete;
    FastLmHeadEncoder& operator=(const FastLmHeadEncoder&) = delete;

    // Loads `shaders/fast_lmhead.metal` (or precompiled `.metallib`) at runtime and allocates
    // reusable GPU scratch buffers for up to `max_M` (1..256), `max_V`, `max_D`, `max_r`, `max_K`.
    bool init(id device,
              const std::string& shader_or_metallib_path,
              uint32_t max_V = 248320u,
              uint32_t max_D = 5120u,
              uint32_t max_M = 128u,
              uint32_t max_r = 1024u,
              uint32_t max_K = 8192u);

    // Alternative initializer using an already-compiled `id<MTLLibrary>`.
    bool init_with_library(id device,
                           id mtl_library,
                           uint32_t max_V = 248320u,
                           uint32_t max_D = 5120u,
                           uint32_t max_M = 128u,
                           uint32_t max_r = 1024u,
                           uint32_t max_K = 8192u);

    void release();

    bool     ready() const noexcept { return ready_; }
    uint32_t max_V() const noexcept { return max_V_; }
    uint32_t max_D() const noexcept { return max_D_; }
    uint32_t max_M() const noexcept { return max_M_; }
    uint32_t max_r() const noexcept { return max_r_; }
    uint32_t max_K() const noexcept { return max_K_; }

    // Residency buffer accessor for `MTLResidencySet` pinning.
    std::vector<id> scratch_buffers() const;

    // ------------------------------------------------------------------------
    // API 1: Zero-CPU-sync Greedy Argmax (+ optional max logit) for M in 1..256
    // ------------------------------------------------------------------------
    void encode_argmax(id enc,
                       const FastLmHeadView& stage1,
                       id x_buf, size_t x_off,
                       uint32_t M,
                       const TensorView& native_w,
                       const TensorView& native_s,
                       const TensorView& native_b,
                       id out_argmax_u32_buf, size_t out_argmax_off = 0,
                       id out_max_val_f32_buf = nil, size_t out_max_val_off = 0,
                       uint32_t K_sh = 0u,
                       bool x_is_f32 = false) const;

    // NativeLmHeadView overload (supports raw Q4 OR Tile288 / Tile272!).
    void encode_argmax(id enc,
                       const FastLmHeadView& stage1,
                       const NativeLmHeadView& native_head,
                       id x_buf, size_t x_off,
                       uint32_t M,
                       id out_argmax_u32_buf, size_t out_argmax_off = 0,
                       id out_max_val_f32_buf = nil, size_t out_max_val_off = 0,
                       uint32_t K_sh = 0u,
                       bool x_is_f32 = false) const;

    // Universal Stage-2 callback overload: runs Stage-0 + Stage-1 + 10-bit Top-K shortlist compaction,
    // invokes `s2_cb(enc, x_f16_buf, x_f16_off, cand_ids_buf, cand_vals_buf, M, K_sh)` to evaluate
    // exact shortlisted dot products in any QuantKind, then reduces final argmax on GPU.
    using Stage2Callback = std::function<void(id enc, id x_f16_buf, size_t x_f16_off,
                                              id cand_ids_buf, id cand_vals_buf,
                                              uint32_t M, uint32_t K_sh)>;
    void encode_argmax_custom_s2(id enc,
                                 const FastLmHeadView& stage1,
                                 id x_buf, size_t x_off,
                                 uint32_t M,
                                 const Stage2Callback& s2_cb,
                                 id out_argmax_u32_buf, size_t out_argmax_off = 0,
                                 id out_max_val_f32_buf = nil, size_t out_max_val_off = 0,
                                 uint32_t K_sh = 0u,
                                 bool x_is_f32 = false) const;

    // ------------------------------------------------------------------------
    // API 2: Zero-CPU-sync Exact Stage-2 Shortlist Logits + EmpSigMGF Tail-Z
    //        (for T > 0 sampling, Feynman-Kac SMC & `verify_wide_dag_btv`)
    // ------------------------------------------------------------------------
    void encode_shortlist_logits(id enc,
                                 const FastLmHeadView& stage1,
                                 const NativeLmHeadView& native_head,
                                 id x_buf, size_t x_off,
                                 uint32_t M,
                                 uint32_t K_sh,
                                 id out_ids_u32_buf, size_t out_ids_off,
                                 id out_vals_f32_buf, size_t out_vals_off,
                                 id out_tail_lse_f32_buf = nil, size_t out_tail_lse_off = 0,
                                 FastLmHeadTailMode tail_mode = FastLmHeadTailMode::EmpSigMGF,
                                 float temperature = 1.0f,
                                 id out_tail_meta_buf = nil, size_t out_tail_meta_off = 0,
                                 id out_argmax_u32_buf = nil, size_t out_argmax_off = 0,
                                 id out_max_val_f32_buf = nil, size_t out_max_val_off = 0,
                                 id out_counts_u32_buf = nil, size_t out_counts_off = 0,
                                 bool x_is_f32 = false) const;

    // Raw Q4 (native_w, native_s, native_b) overload for convenience.
    void encode_shortlist_logits(id enc,
                                 const FastLmHeadView& stage1,
                                 id x_buf, size_t x_off,
                                 uint32_t M,
                                 uint32_t K_sh,
                                 const TensorView& native_w,
                                 const TensorView& native_s,
                                 const TensorView& native_b,
                                 id out_ids_u32_buf, size_t out_ids_off,
                                 id out_vals_f32_buf, size_t out_vals_off,
                                 id out_tail_lse_f32_buf = nil, size_t out_tail_lse_off = 0,
                                 FastLmHeadTailMode tail_mode = FastLmHeadTailMode::EmpSigMGF,
                                 float temperature = 1.0f,
                                 id out_tail_meta_buf = nil, size_t out_tail_meta_off = 0,
                                 id out_argmax_u32_buf = nil, size_t out_argmax_off = 0,
                                 id out_max_val_f32_buf = nil, size_t out_max_val_off = 0,
                                 id out_counts_u32_buf = nil, size_t out_counts_off = 0,
                                 bool x_is_f32 = false) const;

private:
    void encode_core(id enc,
                     const FastLmHeadView& stage1,
                     const NativeLmHeadView& native_head,
                     id x_buf, size_t x_off,
                     uint32_t M,
                     uint32_t K_sh,
                     id out_ids_u32_buf, size_t out_ids_off,
                     id out_vals_f32_buf, size_t out_vals_off,
                     id out_argmax_u32_buf, size_t out_argmax_off,
                     id out_max_val_f32_buf, size_t out_max_val_off,
                     id out_counts_u32_buf, size_t out_counts_off,
                     FastLmHeadTailMode tail_mode,
                     float temperature,
                     id out_tail_lse_f32_buf, size_t out_tail_lse_off,
                     id out_tail_meta_buf, size_t out_tail_meta_off,
                     bool x_is_f32) const;

    bool     ready_ = false;
    uint32_t max_V_ = 0;
    uint32_t max_D_ = 0;
    uint32_t max_M_ = 0;
    uint32_t max_r_ = 0;
    uint32_t max_K_ = 0;

    // Metal compute pipeline states
    id pso_cast_f32_to_f16_ = nil;
    id pso_s0_m1_           = nil;
    id pso_s0_mma_splitk_   = nil;
    id pso_s0_splitk_red_   = nil;
    id pso_s1_q4_m1_        = nil;
    id pso_s1_q4_m8_        = nil;
    id pso_s1_q4_m16_       = nil;
    id pso_s1_q4_t64_       = nil;
    id pso_s1_q2_m1_        = nil;
    id pso_s1_q2_m16_       = nil;
    id pso_s1_q2_t64_       = nil;
    id pso_tk_zero_         = nil;
    id pso_tk_hist10_       = nil;
    id pso_tk_find_cut_     = nil;
    id pso_tk_compact_      = nil;
    id pso_tk_mask_         = nil;
    id pso_act_compact_     = nil;
    id pso_fin_indirect_    = nil;
    id pso_s2_gather_raw_   = nil;
    id pso_s2_sparse_raw_   = nil;
    id pso_s2_vhot_raw_     = nil;
    id pso_s2_gather_tile_  = nil;
    id pso_s2_sparse_tile_  = nil;
    id pso_s2_vhot_tile_    = nil;
    id pso_reduce_argmax2_  = nil;
    id pso_s2_argmax_       = nil;
    id pso_tailz_s1_lse_    = nil;
    id pso_tailz_finalize_  = nil;

    // Reusable GPU scratch buffers
    id buf_x_f16_      = nil; // [max_M, max_D] FP16 (for optional FP32 x conversion)
    id buf_C_f16_      = nil; // [max_M, max_r] FP16 Stage-0 output
    id buf_C_part_     = nil; // [8, max_M, max_r] FP32 Stage-0 Split-K partials
    id buf_Z_hat_      = nil; // [max_M, max_V] FP16 Stage-1 approximate logits
    id buf_tg_hist_    = nil; // [max(256, max_M * 16), 1024] uint16 per-TG 10-bit histograms
    id buf_g_hist_     = nil; // [max_M, 1024] uint32 merged 10-bit histograms
    id buf_cut_meta_   = nil; // [max_M, 4] uint32 (cut_b, quota, mid_b, h_cut)
    id buf_tg_plan_    = nil; // [max(256, max_M * 16)] uint2 (out_run, take_eq)
    id buf_row_mask_   = nil; // [max_V, ceil(max_M/32)] uint32 active-token mask per vocab row
    id buf_counters_   = nil; // [2 + max_M] uint32 (n_sparse, n_vhot, per-token emitted count)
    id buf_active_sp_  = nil; // [max_V] FastLmHeadActiveRow (Bucket A)
    id buf_active_hot_ = nil; // [max_V] FastLmHeadActiveRow (Bucket B)
    id buf_ind_sp_     = nil; // Indirect dispatch args for Bucket A
    id buf_ind_hot_    = nil; // Indirect dispatch args for Bucket B
    id buf_parts_      = nil; // [max_M, ceil(max_K/4)] FastLmHeadArgmaxOut
    id buf_cids_       = nil; // [max_M, max_K] uint32 internal shortlist IDs (for encode_argmax)
    id buf_cvals_      = nil; // [max_M, max_K] float32 internal shortlist logits (for encode_argmax)
    id buf_tail_parts_ = nil; // [max(256, max_M * 16)] float4 Stage-1 tail LSE partials
    id buf_dummy_out_  = nil; // [max_M] FastLmHeadTailZMeta fallback sink for optional outputs
};

} // namespace mi
