// Qwen4 input projections on the Neural Engine (prefill): one CoreML pack per decoder layer, built by
// mi::build_ane_linear_packs (mi::qwen4_ane_linear_packs: "L<i>_in" holds Gated DeltaNet in_proj_qkv + in_proj_z, or
// attention q_proj + k_proj + v_proj), run on IOSurface-backed buffers that the GPU reads and writes as MTLBuffers. The
// packs are a separate copy of these weights; the GPU keeps its own MLX 4-bit weights for everything else and for decode.
//
// Layout: a pack's input and output are FP16 planes [channel][token] of rows() tokens with a row stride (stride(), in
// elements). A prefill chunk in flight owns a slot; a chunk of up to subs() * rows() tokens uses sub-blocks 0..n-1.
//
// Ordering: per slot, the GPU raises gpu_event(slot) once a pack's input is written (encodeSignalEvent); submit() has a
// listener queue the pack's sub-blocks on the ANE when that value is reached, and raises ane_event(slot) to `signal` when
// all of them are done (also on error, so the GPU never waits forever; check take_error() afterwards). A slot's packs run
// one after another, so its two events only grow.
#pragma once

#import <Metal/Metal.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4m {

class AneProj {
public:
    enum Plane { IN_X = 0, OUT_GDN = 1, OUT_ATTN = 2, OUT_D = 3, IN_OUT = 4, PLANES = 5 };
    enum PackKind { PACK_IN = 0, PACK_SH = 1, PACK_OUT = 2 };
    static constexpr int kSlots = 3;

    // Loads the packs <dir>/L<i>_in_<fmt>.mlmodelc (plus optional L<i>_sh and L<i>_out when present and their planes are
    // sized) of the is_attn.size() layers (CoreML, CPU and Neural Engine), creates the IO planes for chunks of up to
    // max_chunk tokens and runs every pack once. channels[p] is the channel count of plane p: D, GDN in-proj (C + Hv Dv),
    // attention in-proj (2 Hq Dh + 2 Hkv Dh [+ (IH + 1) ID]), D (output of L_sh / L_out), and core_out dim (input of L_out).
    AneProj(id<MTLDevice> dev, const std::string& dir, const std::string& fmt, const std::vector<bool>& is_attn,
            const uint32_t channels[PLANES], int max_chunk, bool skip_bundle_check = false,
            const std::atomic<bool>* cancel = nullptr);
    ~AneProj();
    AneProj(const AneProj&) = delete;
    AneProj& operator=(const AneProj&) = delete;

    int rows() const { return rows_; }
    int subs() const { return subs_; }
    double load_ms() const { return load_ms_; }
    bool has_sh() const { return has_sh_; }
    bool has_out() const { return has_out_; }
    uint32_t plane_channels(Plane p) const { return channels_[p]; }
    // The MTLBuffer over plane p of (slot, sub), and its row stride in FP16 elements.
    id buffer(Plane p, int slot, int sub) const;
    std::vector<id> all_buffers() const;
    uint32_t stride(Plane p) const { return stride_[p]; }

    id gpu_event(int slot) const;
    id ane_event(int slot) const;
    // Next values of the slot's events (counters kept here, so values grow across forward calls).
    uint64_t next_gpu_value(int slot) { return ++gpu_val_[slot]; }
    uint64_t next_ane_value(int slot) { return ++ane_val_[slot]; }

    // Runs layer's pack of `kind` on sub-blocks 0..n_subs-1 of `slot` once gpu_event(slot) >= wait, then sets
    // ane_event(slot) to `signal`.
    void submit(int layer, int slot, int n_subs, uint64_t wait, uint64_t signal, PackKind kind = PACK_IN);
    // The first error since the last call ("" if none).
    std::string take_error();
    // Releases every GPU wait on the ane events (after a failure, so command buffers can finish).
    void release_waits();
    // After a prefill call stopped part-way (its command buffers ended or waited for): raises the gpu events to the last
    // values handed out, so the packs queued for command buffers that were never committed run now instead of during a
    // later call, waits until no pack is running (up to 30 s), releases the GPU waits and clears the error.
    void abandon();
    // Lightweight synchronous ping of layer 0 on slot 0 sub 0 to keep the ANE awake between turns.
    void ping();

    // Genuine forward-path CoreML ANE prediction counters (never incremented by warm-up or ping).
    uint64_t offload_calls() const noexcept;
    uint64_t offload_tokens() const noexcept;
    void reset_offload_counters() noexcept;

    // Defects #31, #32 (M1): deadline, poison state, and circuit breaker.
    enum class FaultMode { None = 0, PredictionError = 1, HangTimeout = 2, ForceStuckInFlight = 3 };
    static constexpr uint32_t kCircuitBreakerLimit = 2u;

    bool is_usable() const noexcept;
    bool is_poisoned() const noexcept;
    bool circuit_open() const noexcept;
    uint32_t fault_count() const noexcept;
    uint64_t wait_deadline_ms() const noexcept;
    void record_fault(bool fatal_poison = false) noexcept;
    void set_wait_deadline_ms(uint64_t ms) noexcept;
    void set_abandon_deadline_ms(uint64_t ms) noexcept;
    void set_fault_mode(FaultMode mode, int trigger_after_calls = 0) noexcept;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    int rows_ = 256, subs_ = 2;
    bool has_sh_ = false, has_out_ = false;
    double load_ms_ = 0.0;
    uint32_t channels_[PLANES] = {};
    uint32_t stride_[PLANES] = {};
    uint64_t gpu_val_[kSlots] = {}, ane_val_[kSlots] = {};
};

}  // namespace q4m
