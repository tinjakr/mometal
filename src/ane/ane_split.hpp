// Lossless Horizontal Dense-ANE MLP Split engine (AneSplitEngine).
// Splits each dense SwiGLU MLP intermediate dimension `I` into:
//   - `I_gpu = I - I_ane` channels -> exact GPU matmul / TileQ4
//   - `I_ane`             channels -> stateless weight-free ANE FWHT-W8A8 bundle (dynamic INT8 IOSurface staging)
// Runs GPU and ANE concurrently on the exact same layer via 1-deep MTLSharedEvent fork-join,
// with zero persistent weight cache and <0.5s hardware-agnostic roofline auto-calibration.
#pragma once

#include "ane_runtime.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mi {

// Exact orthonormal block Walsh-Hadamard transforms (H_B / sqrt(B), or custom scale when > 0):
// - Contiguous blocks of width `blk` (used for GPU input X and W_gate/W_up rows).
// - Strided blocks of width `blk` across `G = n / blk` groups (c = b * G + g; matches ANE reshape [1, B, G, S] + conv).
void fwht_block_contig_f32(float* x, uint32_t n, uint32_t blk, float scale = 0.0f) noexcept;
void fwht_block_strided_f32(float* x, uint32_t n, uint32_t blk, float scale = 0.0f) noexcept;

enum class AneSplitWideSchedule : uint8_t {
    GpuOnly = 0,
    OneHalf = 1,
    TwoHalf = 2,
};

enum class AneMlpAct : uint8_t {
    SwiGLU = 0,
    GeGLU  = 1,
};

struct AneDynWeightBranch {
    AneIoPlane wg{}; // [1, 1, H, I_b] int8
    AneIoPlane sg{}; // [1, 1, 1, I_b] fp16
    AneIoPlane wu{}; // [1, 1, H, I_b] int8
    AneIoPlane su{}; // [1, 1, 1, I_b] fp16
    AneIoPlane wd{}; // [1, 1, I_b, H] int8
    AneIoPlane sd{}; // [1, 1, 1, H]   fp16
};

struct AneDynWeightSlot {
    AneDynWeightBranch br[4]{};
};

struct AneSplitCalResult {
    int    ane_inter    = 0;
    double gpu_full_ms  = 0.0;
    double gpu_stage_ms = 0.0;
    double ane_probe_ms = 0.0;
    double cal_ms       = 0.0;
    bool   from_cache   = false;
};

class AneSplitEngine {
private:
    struct SyncState {
        std::mutex ev_sig_mtx[2];
        std::atomic<bool> faulted{false};
        std::atomic<bool> cancelled{false};
        std::atomic<uint64_t> generation{1};
        std::atomic<uint64_t> offload_calls{0};
        std::atomic<uint64_t> offload_tokens{0};
    };

public:
    AneSplitEngine(MetalContext& ctx,
                   int num_layers,
                   int hidden_size,
                   int intermediate_size,
                   int ane_inter,
                   int block_rows = 256,
                   AneMlpAct act = AneMlpAct::SwiGLU);
    ~AneSplitEngine();

    AneSplitEngine(const AneSplitEngine&) = delete;
    AneSplitEngine& operator=(const AneSplitEngine&) = delete;

    void start_warmup_async();
    void wait_warmup();
    void abandon() noexcept;

    bool ready() const noexcept {
        return ready_ && sync_ &&
               !sync_->faulted.load(std::memory_order_acquire) &&
               !sync_->cancelled.load(std::memory_order_acquire);
    }
    bool use_fwht() const noexcept { return use_fwht_; }
    int num_branches() const noexcept { return num_branches_; }
    int branch_inter() const noexcept { return ane_inter_ / std::max(1, num_branches_); }
    int fwht_in_block() const noexcept { return fwht_in_block_; }
    int fwht_act_block() const noexcept { return fwht_act_block_; }
    float fwht_act_inv_scale() const noexcept { return act_inv_scale_; }
    uint64_t estimated_wired_bytes() const noexcept;
    AneMlpAct act() const noexcept { return act_; }
    const char* format_name() const noexcept {
        if (act_ == AneMlpAct::GeGLU) {
            if (use_fwht_) {
                if (num_branches_ == 4) return "Dyn-GeGLU-FWHT-W8A8-4b";
                if (num_branches_ == 3) return "Dyn-GeGLU-FWHT-W8A8-3b";
                if (num_branches_ == 2) return "Dyn-GeGLU-FWHT-W8A8-2b";
                return "Dyn-GeGLU-FWHT-W8A8";
            }
            if (num_branches_ == 4) return "Dyn-GeGLU-W8A8-4b";
            if (num_branches_ == 3) return "Dyn-GeGLU-W8A8-3b";
            if (num_branches_ == 2) return "Dyn-GeGLU-W8A8-2b";
            return "Dyn-GeGLU-W8A8";
        }
        if (use_fwht_) {
            if (num_branches_ == 4) return "Dyn-FWHT-W8A8-4b";
            if (num_branches_ == 3) return "Dyn-FWHT-W8A8-3b";
            if (num_branches_ == 2) return "Dyn-FWHT-W8A8-2b";
            return "Dyn-FWHT-W8A8";
        }
        if (num_branches_ == 4) return "Dyn-W8A8-4b";
        if (num_branches_ == 3) return "Dyn-W8A8-3b";
        if (num_branches_ == 2) return "Dyn-W8A8-2b";
        return "Dyn-W8A8";
    }
    int intermediate_size() const noexcept { return intermediate_size_; }
    int ane_inter() const noexcept { return ane_inter_; }
    int gpu_inter() const noexcept { return intermediate_size_ - ane_inter_; }
    int block_rows() const noexcept { return block_rows_; }
    bool has_wide_prefill() const noexcept { return wide_ready_.load(std::memory_order_acquire); }
    int wide_block_rows() const noexcept { return has_wide_prefill() ? wide_block_rows_ : 0; }

    // Choose GpuOnly vs 1-Half vs 2-Half ANE-Split schedule for a Wide-DAG / 1D-chain verify of `m` nodes.
    // Fixed-shape ANE conv4d bundles ([1, H, 1, block_rows]) always pay the full `block_rows` compute cost
    // per dispatch (~425 ms for 1H, ~848 ms for 2H at rows=256 on M4 Max):
    // - 1-Half beats GPU only when m >= max(blk>=64 ? 32 : 16, 0.45 * block_rows) (e.g. m>=115 at rows=256,
    //   m>=57 at rows=128, m>=32 at rows=64) and m <= block_rows.
    // - 2-Half pays 2 * block_rows ANE work, so it ONLY wins over 1-Half when block_rows < m <= 2 * block_rows
    //   (requires buf_hidden_alt_). Below the 1-Half threshold, Wide-DAG stays on GPU with zero regression.
    AneSplitWideSchedule choose_wide_schedule(uint32_t m, bool has_alt_buf) const noexcept;
    static uint32_t split_wide_half_a(uint32_t m, uint32_t block_rows) noexcept;
    static int balanced_ane_inter_for_rows(int m, int intermediate_size) noexcept;

    // Hardware-agnostic <0.5s roofline auto-calibration for dynamic-INT8 ANE-Split.
    // Probes a single stateless dynamic ANE bundle at f0 (~0.70*I for 1-half, ~0.75*I for 2-half),
    // caches hardware-intrinsic `ane_probe_ms` per (chip|osversion|H|probe_i|rows|branches|act_blk|flags),
    // and always solves the O(1) closed-form GPU||ANE balance point live against caller GPU timings.
    static AneSplitCalResult calibrate_optimal_ane_inter(
        MetalContext& ctx,
        int hidden_size,
        int intermediate_size,
        int block_rows,
        const std::string& quant_key,
        double gpu_full_mlp_ms,
        const std::string& cache_file_override = "",
        double gpu_non_mlp_ms = 0.0,
        double gpu_stage_full_ms = 0.0,
        AneMlpAct act = AneMlpAct::SwiGLU);

    // Zero-copy IOSurface Metal buffers for slot 0 or 1 (2-half ping-pong):
    // in is [1, B, Rsub, H] INT8, xm is [1, B, Rsub, 1] FP16, out is [1, B, Rsub, H] FP16.
    // Pass wide=true when using the dual-shape 512-row stateless prefill model (shares w_slots_).
    id input_mtl_buffer(int slot = 0, bool wide = false) const noexcept {
        return (wide ? in_io_wide_[slot & 1] : in_io_[slot & 1]).mtl_buffer;
    }
    id xm_mtl_buffer(int slot = 0, bool wide = false) const noexcept {
        return (wide ? xm_io_wide_[slot & 1] : xm_io_[slot & 1]).mtl_buffer;
    }
    id output_mtl_buffer(int slot = 0, bool wide = false) const noexcept {
        return (wide ? out_io_wide_[slot & 1] : out_io_[slot & 1]).mtl_buffer;
    }
    size_t input_row_stride_bytes(int slot = 0, bool wide = false) const noexcept {
        return (wide ? in_io_wide_[slot & 1] : in_io_[slot & 1]).bytes_per_row;
    }
    size_t xm_row_stride_elems(int slot = 0, bool wide = false) const noexcept {
        return (wide ? xm_io_wide_[slot & 1] : xm_io_[slot & 1]).bytes_per_row / sizeof(uint16_t);
    }
    size_t output_row_stride_elems(int slot = 0, bool wide = false) const noexcept {
        return (wide ? out_io_wide_[slot & 1] : out_io_[slot & 1]).bytes_per_row / sizeof(uint16_t);
    }
    const AneDynWeightSlot& weight_slot(int w_slot) const noexcept { return w_slots_[w_slot & 1]; }

    // Monotonic MTLSharedEvent per slot for 1-half fork-join or 2-half GPU || ANE ping-pong
    id shared_event(int slot = 0) const noexcept { return shared_ev_[slot & 1]; }
    void alloc_event_pair(uint64_t& wait_val, uint64_t& signal_val, int slot = 0) noexcept {
        auto& ctr = ev_counter_[slot & 1];
        wait_val   = ++ctr;
        signal_val = ++ctr;
    }

    // Registers an MTLSharedEventListener callback that executes `layer` on ANE for `slot` once the GPU
    // signals `wait_val`, and monotonically advances `shared_event(slot)` to `signal_val` upon completion.
    // In dynamic-weights mode, `w_slot` (0 or 1) selects the double-buffered weight staging IOSurface set,
    // and `wide` selects the dual-shape 512-row prefill model when available.
    void schedule_layer_event(int layer, uint64_t wait_val, uint64_t signal_val, int active_tokens,
                              int slot = 0, int w_slot = 0, bool wide = false);

    // Counters for eval-ppl / telemetry
    uint64_t offload_calls() const noexcept {
        return sync_ ? sync_->offload_calls.load(std::memory_order_relaxed) : 0ull;
    }
    uint64_t offload_tokens() const noexcept {
        return sync_ ? sync_->offload_tokens.load(std::memory_order_relaxed) : 0ull;
    }
    void reset_offload_counters() noexcept {
        if (sync_) {
            sync_->offload_calls.store(0, std::memory_order_relaxed);
            sync_->offload_tokens.store(0, std::memory_order_relaxed);
        }
    }

private:
    MetalContext& ctx_;
    int num_layers_ = 0;
    int hidden_size_ = 0;
    int intermediate_size_ = 0;
    int ane_inter_ = 0;
    int block_rows_ = 256;
    int wide_block_rows_ = 0;
    AneMlpAct act_ = AneMlpAct::SwiGLU;
    bool use_fwht_ = false;
    int num_branches_ = 1;
    int fwht_in_block_ = 0;
    int fwht_act_block_ = 0;
    float act_inv_scale_ = 1.0f;
    uint64_t dyn_wired_bytes_ = 0ull;
    std::string cache_dir_;
    bool ready_ = false;
    std::atomic<bool> wide_ready_{false};
    std::shared_ptr<SyncState> sync_ = std::make_shared<SyncState>();

    id dyn_model_ = nil;                             // single stateless MLModel* (block_rows_)
    id dyn_model_wide_ = nil;                        // optional 512-row stateless MLModel* sharing w_slots_

    AneIoPlane in_io_[2]{};
    AneIoPlane xm_io_[2]{};
    AneIoPlane out_io_[2]{};
    AneIoPlane in_io_wide_[2]{};
    AneIoPlane xm_io_wide_[2]{};
    AneIoPlane out_io_wide_[2]{};
    AneDynWeightSlot w_slots_[2]{};
    id dyn_provider_[2][2] = {{nil, nil}, {nil, nil}};      // [io_slot][w_slot] (primary)
    id dyn_provider_wide_[2][2] = {{nil, nil}, {nil, nil}}; // [io_slot][w_slot] (wide 512)
    id pred_opts_[2] = {nil, nil};                          // MLPredictionOptions* (primary)
    id pred_opts_wide_[2] = {nil, nil};                     // MLPredictionOptions* (wide 512)
    id shared_ev_[2] = {nil, nil};  // id<MTLSharedEvent>
    id ev_queue_  = nil;            // dispatch_queue_t (serial USER_INTERACTIVE)
    id ev_listener_ = nil;          // MTLSharedEventListener*
    uint64_t ev_counter_[2] = {0, 0};

    std::thread warmup_thread_;
    bool warmup_started_ = false;
    std::mutex warmup_mtx_;

    bool init_dynamic();
    void run_warmup();
};

} // namespace mi
