#pragma once

#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace mi::checked_metal {

struct TapeSummary {
    uint64_t command_buffers = 0;
    uint64_t dispatches = 0;
    uint64_t barriers = 0;
    uint64_t binds = 0;
    uint64_t blits = 0;
    uint64_t violations = 0;
    std::string kernel_seq_sha256;
};

struct DispatchRecord {
    uint64_t cb_index = 0;
    std::string kernel;
    std::string fc_hash;
    uint32_t grid[3] = {0, 0, 0};
    uint32_t tg[3] = {0, 0, 0};
    uint32_t binds = 0;
    uint32_t param_bytes = 0;
    bool concurrent = false;
};

struct CommandBufferRecord {
    uint64_t index = 0;
    bool retained = true;
    bool concurrent = false;
    uint32_t dispatches = 0;
    uint32_t barriers = 0;
    uint32_t blits = 0;
    double encode_us = 0.0;
    bool fault_injected = false;
};

// Runtime activation (off by default in release builds; enabled via --checked, MOMETAL_CHECKED=1,
// or programmatic set_enabled(true) in tests). When disabled, MetalContext returns the raw queue.
bool is_enabled() noexcept;
void set_enabled(bool on) noexcept;
void set_abort_on_violation(bool on) noexcept;

// Dispatch tape controls.
void reset_tape();
TapeSummary snapshot_summary();
std::vector<std::string> snapshot_violations();
void clear_violations();
bool write_tape_json(const std::string& path);

// Fault injection: make the k-th committed command buffer (1-based) fail with MTLCommandBufferStatusError.
// Pass 0 to disable.
void inject_fault_on_commit(uint64_t commit_seq_1based, const std::string& reason = "injected command buffer fault");
void clear_fault_injection();
uint64_t total_commits() noexcept;

#ifdef __OBJC__
// Wrap a raw MTLCommandQueue with the checked proxy layer. Never called when !is_enabled().
id<MTLCommandQueue> wrap_queue(id<MTLCommandQueue> raw_queue);

// True if obj is a checked-layer proxy (used to verify zero proxies on the release dispatch path).
bool is_proxy(id obj) noexcept;

// Record reflected binding metadata and function-constant hash for a pipeline state.
void register_pipeline(id<MTLComputePipelineState> pso,
                       const std::string& kernel_name,
                       const std::string& fc_hash,
                       MTLComputePipelineReflection* reflection);

// Verify that buf is not referenced by any in-flight command buffer before purgeable transitions.
void check_not_in_flight(id buf, const char* op_name);

// Fill a scratch buffer with quiet NaN floats (0x7FC00000) to expose uninitialized reads under checks.
void poison_scratch_f32(id<MTLBuffer> buf, id<MTLCommandQueue> q = nil);
#endif

} // namespace mi::checked_metal
