// Metal compute encoder wrapper + low-jitter CompletionSync for Apple Silicon M=1 decode.
// Uses standard ObjC message dispatch so checked-layer proxies intercept every call (NORTH_STAR 5.2).
#pragma once

#include "options.hpp"

#import <Metal/Metal.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

#include "metal_bind.hpp"

namespace mi {

class ComputePass {
public:
    explicit ComputePass(id<MTLComputeCommandEncoder> enc, bool concurrent = true)
        : enc_(enc), concurrent_(concurrent) {
        if (enc_ == nil) {
            throw std::invalid_argument("ComputePass: null MTLComputeCommandEncoder");
        }
    }

    id<MTLComputeCommandEncoder> raw() const noexcept { return enc_; }
    bool is_concurrent() const noexcept { return concurrent_; }

    inline void set_pipeline(id<MTLComputePipelineState> pso) noexcept {
        if (pso == last_pso_) return;
        last_pso_ = pso;
        [enc_ setComputePipelineState:pso];
    }

    inline void bind_buffers(std::initializer_list<BufferBinding> items, NSUInteger start_index = 0) noexcept {
        constexpr size_t kMax = 24;
        const size_t n = items.size();
        if (n == 0) return;
        if (n <= kMax) {
            __unsafe_unretained id<MTLBuffer> bufs[kMax];
            NSUInteger offs[kMax];
            size_t i = 0;
            for (const BufferBinding& b : items) {
                bufs[i] = (id<MTLBuffer>)b.buffer;
                offs[i] = static_cast<NSUInteger>(b.offset);
                ++i;
            }
            [enc_ setBuffers:bufs offsets:offs withRange:NSMakeRange(start_index, n)];
        } else {
            ::bind_buffers(enc_, items, start_index);
        }
    }

    template <typename T>
    inline void set_bytes(const T& val, NSUInteger index) noexcept {
        [enc_ setBytes:&val length:sizeof(T) atIndex:index];
    }

    inline void set_bytes_raw(const void* ptr, NSUInteger len, NSUInteger index) noexcept {
        [enc_ setBytes:ptr length:len atIndex:index];
    }

    inline void dispatch(MTLSize grid, MTLSize tg) noexcept {
        [enc_ dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    inline void barrier() noexcept {
        if (concurrent_) {
            [enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

private:
    id<MTLComputeCommandEncoder> enc_ = nil;
    id<MTLComputePipelineState> last_pso_ = nil;
    bool concurrent_ = true;
};

// Low-jitter command-buffer completion wait: polls status with __builtin_arm_yield() for fast
// M=1 decode (<15ms) or delegates to waitUntilCompleted when MOMETAL_POWER_SAVE_WAIT=1 is set.
// Safe to call on already-committed MTLCommandBuffers (never calls addCompletedHandler: post-commit).
class CompletionSync {
public:
    static bool power_save_enabled() noexcept {
        try {
            return options::get_bool(options::OptionId::PowerSaveWait, false);
        } catch (...) {
            return false;
        }
    }

    static void wait(id<MTLCommandBuffer> cb, bool low_latency_spin = false) {
        if (cb == nil) return;
        if (!low_latency_spin || power_save_enabled()) {
            [cb waitUntilCompleted];
            return;
        }
        const auto t_start = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        while ([cb status] < MTLCommandBufferStatusCompleted) {
#if defined(__aarch64__)
            __builtin_arm_yield();
#endif
            if ((++spins & 4095u) == 0u) {
                // Spin up to 25 ms for fast decode/verify steps; hand back the P-core on long prefills.
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (elapsed_ms >= 25) {
                    [cb waitUntilCompleted];
                    return;
                }
            }
        }
    }
};

} // namespace mi
