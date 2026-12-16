// Unified Metal step submission layer extracted from Qwen4 driver (NORTH_STAR 4.3, M3 Slice 0).
// Owns command-buffer creation, serial/concurrent encoder selection, streaming commit cuts,
// shared-event/status completion waits, RAII unwind safety, and CPU encode / first-commit timing.
#pragma once

#include "core/compute_pass.hpp"
#include "core/metal_ctx.hpp"

#import <Metal/Metal.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace mi::exec {

enum class WaitMode : uint8_t {
    Blocking = 0,         // [cb waitUntilCompleted]
    StatusSpin = 1,       // CompletionSync::wait(cb, true)
    SharedEventSpin = 2,  // MTLSharedEvent signaledValue spin (~21-25 us wake) with 25ms fallback
};

struct CutPolicy {
    uint16_t first_after_visit = 0;  // 0 = disabled; >0 = commit_point() after this many visits
    uint16_t every_n_visits = 0;     // 0 = single command buffer; >0 = commit_point() every N visits
    bool unretained = true;          // use commandBufferWithUnretainedReferences
    bool serial = true;              // MTLDispatchTypeSerial vs MTLDispatchTypeConcurrent
    WaitMode wait_mode = WaitMode::StatusSpin;
};

struct StepTiming {
    double cpu_encode_ms = 0.0;
    double time_to_first_commit_ms = 0.0;
    double gpu_ms = 0.0;
    uint32_t command_buffers = 0;
};

class StepRunner {
public:
    StepRunner() = default;
    ~StepRunner() { unwind_active(); }

    StepRunner(const StepRunner&) = delete;
    StepRunner& operator=(const StepRunner&) = delete;

    void init(MetalContext& ctx) {
        ctx_ = &ctx;
        if (shared_ev_ == nil && ctx.device() != nil) {
            shared_ev_ = [(id<MTLDevice>)ctx.device() newSharedEvent];
        }
        committed_.reserve(32);
    }

    id<MTLComputeCommandEncoder> begin(MetalContext& ctx, const CutPolicy& policy,
                                       std::function<void()> before_first_commit = nullptr) {
        if (ctx_ != &ctx || shared_ev_ == nil) init(ctx);
        unwind_active();
        policy_ = policy;
        before_first_commit_ = std::move(before_first_commit);
        first_commit_ = true;
        committed_.clear();
        timing_ = StepTiming{};
        t_begin_ = std::chrono::steady_clock::now();

        cb_ = new_cb();
        enc_ = new_enc(enc_type());
        return enc_;
    }

    id<MTLComputeCommandEncoder> encoder() const noexcept { return enc_; }
    id<MTLCommandBuffer> command_buffer() const noexcept { return cb_; }
    const CutPolicy& policy() const noexcept { return policy_; }

    id<MTLComputeCommandEncoder> reopen_encoder(MTLDispatchType dispatch_type) {
        if (enc_ != nil) {
            [enc_ endEncoding];
            enc_ = nil;
        }
        enc_ = new_enc(dispatch_type);
        return enc_;
    }

    id<MTLComputeCommandEncoder> commit_point() {
        end_enc();
        run_before_first_commit();
        committed_.reserve(committed_.size() + 1u);
        [cb_ commit];
        committed_.push_back(cb_);
        cb_ = nil;
        cb_ = new_cb();
        enc_ = new_enc(enc_type());
        return enc_;
    }

    // Convenience visit-count cut trigger matching CutPolicy.
    id<MTLComputeCommandEncoder> maybe_cut_after_visit(uint32_t completed_visits, uint32_t total_visits) {
        if (completed_visits == 0u || completed_visits >= total_visits) return enc_;
        const bool hit_first = (policy_.first_after_visit > 0u && completed_visits == policy_.first_after_visit);
        const bool hit_stride = (policy_.every_n_visits > 0u && (completed_visits % policy_.every_n_visits) == 0u);
        if (hit_first || hit_stride) {
            return commit_point();
        }
        return enc_;
    }

    // Profiling cut: commits current CB synchronously and accumulates its exact GPU duration.
    id<MTLComputeCommandEncoder> profile_cut(const char* check_label, double* stage_ms, double* total_gpu_ms) {
        end_enc();
        run_before_first_commit();
        [cb_ commit];
        [cb_ waitUntilCompleted];
        MetalContext::check_command_buffer(cb_, check_label);
        const double ms = (cb_.GPUEndTime > cb_.GPUStartTime)
            ? ((cb_.GPUEndTime - cb_.GPUStartTime) * 1000.0) : 0.0;
        if (stage_ms != nullptr) *stage_ms += ms;
        if (total_gpu_ms != nullptr) *total_gpu_ms += ms;
        cb_ = nil;
        cb_ = new_cb();
        enc_ = new_enc(enc_type());
        return enc_;
    }

    uint64_t submit() {
        end_enc();
        run_before_first_commit();
        committed_.reserve(committed_.size() + 1u);
        const uint64_t ticket = ++ticket_;
        const bool use_ev = (policy_.wait_mode == WaitMode::SharedEventSpin) &&
                            (shared_ev_ != nil) && !CompletionSync::power_save_enabled();
        if (use_ev) {
            [cb_ encodeSignalEvent:shared_ev_ value:ticket];
        }
        timing_.cpu_encode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_begin_).count();
        [cb_ commit];
        committed_.push_back(cb_);
        cb_ = nil;
        timing_.command_buffers = static_cast<uint32_t>(committed_.size());
        return ticket;
    }

    StepTiming wait(uint64_t ticket, const char* check_label, bool span_gpu_time = false,
                    const std::function<void()>& on_error = nullptr) {
        if (committed_.empty()) return timing_;
        struct CommittedClearGuard {
            std::vector<id<MTLCommandBuffer>>& cbs;
            ~CommittedClearGuard() { cbs.clear(); }
        } clear_guard{committed_};

        id<MTLCommandBuffer> last_cb = committed_.back();
        wait_cb(last_cb, ticket);

        bool any_err = false;
        for (id<MTLCommandBuffer> c : committed_) {
            if (c != nil && c.status < MTLCommandBufferStatusCompleted) {
                [c waitUntilCompleted];
            }
            if (c == nil || c.error != nil || c.status != MTLCommandBufferStatusCompleted) {
                any_err = true;
            }
        }
        if (any_err) {
            if (on_error) on_error();
            for (id<MTLCommandBuffer> c : committed_) {
                MetalContext::check_command_buffer(c, check_label);
            }
        }

        double gpu_ms = 0.0;
        if (span_gpu_time) {
            const double s0 = committed_.front().GPUStartTime;
            const double e1 = last_cb.GPUEndTime;
            if (e1 > s0 && s0 > 0.0) {
                gpu_ms = (e1 - s0) * 1000.0;
            }
        } else {
            for (id<MTLCommandBuffer> c : committed_) {
                if (c.GPUEndTime > c.GPUStartTime) {
                    gpu_ms += (c.GPUEndTime - c.GPUStartTime) * 1000.0;
                }
            }
        }
        if (gpu_ms <= 0.0) {
            gpu_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_begin_).count();
        }
        timing_.gpu_ms = gpu_ms;
        return timing_;
    }

    // RAII safety cleanup when an exception unwinds before submit()/wait().
    void unwind_active() noexcept {
        if (enc_ != nil) {
            [enc_ endEncoding];
            enc_ = nil;
        }
        if (cb_ != nil) {
            if (cb_.status >= MTLCommandBufferStatusCommitted) {
                [cb_ waitUntilCompleted];
            }
            cb_ = nil;
        }
        for (id<MTLCommandBuffer> c : committed_) {
            if (c != nil) [c waitUntilCompleted];
        }
        committed_.clear();
    }

private:
    inline MTLDispatchType enc_type() const noexcept {
        return policy_.serial ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
    }

    inline id<MTLCommandBuffer> new_cb() {
        return (id<MTLCommandBuffer>)(policy_.unretained
            ? ctx_->new_unretained_command_buffer()
            : ctx_->new_command_buffer());
    }

    inline id<MTLComputeCommandEncoder> new_enc(MTLDispatchType dispatch_type) {
        if (cb_ == nil) {
            throw std::runtime_error("StepRunner: cannot create compute encoder with nil MTLCommandBuffer");
        }
        id<MTLComputeCommandEncoder> enc = [cb_ computeCommandEncoderWithDispatchType:dispatch_type];
        if (enc == nil) {
            throw std::runtime_error("StepRunner: failed to allocate MTLComputeCommandEncoder");
        }
        return enc;
    }

    inline void end_enc() {
        if (enc_ != nil) {
            [enc_ endEncoding];
            enc_ = nil;
        }
    }

    inline void run_before_first_commit() {
        if (!first_commit_) return;
        first_commit_ = false;
        timing_.time_to_first_commit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_begin_).count();
        if (before_first_commit_) before_first_commit_();
    }

    inline void wait_cb(id<MTLCommandBuffer> cb, uint64_t ticket) {
        if (cb == nil) return;
        if (policy_.wait_mode == WaitMode::Blocking || CompletionSync::power_save_enabled()) {
            [cb waitUntilCompleted];
            return;
        }
        if (policy_.wait_mode == WaitMode::SharedEventSpin && shared_ev_ != nil) {
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            while (shared_ev_.signaledValue < ticket && [cb status] < MTLCommandBufferStatusCompleted) {
#if defined(__aarch64__)
                __builtin_arm_yield();
#endif
                if ((++spins & 4095u) == 0u) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (ms >= 25) {
                        [cb waitUntilCompleted];
                        return;
                    }
                }
            }
            // Guarantee Metal status visibility before reading GPU timestamps / error.
            if ([cb status] < MTLCommandBufferStatusCompleted) {
                [cb waitUntilCompleted];
            }
            return;
        }
        CompletionSync::wait(cb, /*low_latency_spin=*/true);
    }

    MetalContext* ctx_ = nullptr;
    id<MTLSharedEvent> shared_ev_ = nil;
    uint64_t ticket_ = 0;
    CutPolicy policy_{};
    std::function<void()> before_first_commit_;
    bool first_commit_ = true;
    std::chrono::steady_clock::time_point t_begin_{};
    StepTiming timing_{};
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> enc_ = nil;
    std::vector<id<MTLCommandBuffer>> committed_;
};

} // namespace mi::exec
