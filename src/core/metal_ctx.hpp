#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
#error "metal_ctx.hpp requires Objective-C++ (.mm); do not include from pure C++ (.cpp) to prevent ARC id ODR UB"
#endif

namespace mi {

enum class GpuTier : int {
    UNKNOWN = 0,
    APPLE7  = 7,  // M1 family
    APPLE8  = 8,  // M2 family
    APPLE9  = 9,  // M3 / M4 family
    APPLE10 = 10  // M5+ family
};

// Optional MTLComputePipelineDescriptor hints.
// - tg_size_multiple_of_exec_width: set only when every dispatch uses a threadgroup size divisible by 32.
// - max_total_threads_per_tg: a value > 0 sets maxTotalThreadsPerThreadgroup.
// - immutable_buffer_mask: bit i = 1 marks buffer(i) as MTLMutabilityImmutable (read-only weights / constant params).
struct PipelineHints {
    bool tg_size_multiple_of_exec_width = false;
    uint32_t max_total_threads_per_tg = 0;
    uint32_t immutable_buffer_mask = 0;

    static constexpr PipelineHints immutable_buffers(uint32_t mask,
                                                     bool tg_mult32 = false,
                                                     uint32_t max_tg = 0) {
        return PipelineHints{tg_mult32, max_tg, mask};
    }

    // Preset for Q4_g64 / Q8_g64 weight kernels with read-only (W, S, B) at buffer(0..2).
    static constexpr PipelineHints q4_weights(bool tg_mult32 = false, uint32_t max_tg = 0) {
        return PipelineHints{tg_mult32, max_tg, 0x7u};
    }

    bool is_default() const {
        return !tg_size_multiple_of_exec_width && max_total_threads_per_tg == 0u && immutable_buffer_mask == 0u;
    }
};

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    id device() const { return device_; }
    id queue() const { return queue_; }

    // Command-buffer helpers that throw if Metal returns nil or the buffer does not complete without error.
    id new_command_buffer(bool retained_references = true) const;
    id new_unretained_command_buffer() const { return new_command_buffer(/*retained_references=*/false); }
    static void check_command_buffer(id cb, const char* label = nullptr);

    std::string device_name() const;
    uint64_t recommended_max_working_set_size() const;
    GpuTier gpu_tier() const { return gpu_tier_; }
    int estimated_gpu_cores() const { return est_gpu_cores_; }
    double estimated_bandwidth_gbs() const { return est_bw_gbs_; }
    bool supports_apple9() const { return supports_apple9_; }
    bool supports_apple10() const { return supports_apple10_; }
    bool supports_metal4() const { return supports_metal4_; }
    bool is_apple10_m5() const { return gpu_tier_ == GpuTier::APPLE10; }

    // Loads the precompiled .metallib (or embedded .incbin .metallib) if present and not older than its sources,
    // else compiles the .metal source. Honors MOMETAL_SHADER_OVERRIDE_DIR for live shader development.
    void load_shader_file(const std::string& tag, const std::string& path);

    // Loads an embedded offline-compiled .metallib (e.g. "tfc_ops_m30.metallib") backed by a process-wide
    // flock()-safe MTLBinaryArchive. Honors MOMETAL_SHADER_OVERRIDE_DIR and MOMETAL_STRICT_MATH=1, and falls
    // back to compiling the corresponding .metal source when offline .metallib blobs are absent.
    static id load_embedded_library(id dev, const std::string& filename);

    // Returns true when `dev` supports Metal 4.0 NAX (macOS 26+ Apple9/Apple10) and NAX is enabled
    // (Apple10/M5 by default, or MOMETAL_FORCE_METAL4=1; disabled when MOMETAL_DISABLE_METAL4=1).
    static bool device_metal4_nax_active(id dev);

    // Loads an embedded offline-compiled Metal 4.0 .metallib (e.g. "m4_matmul_m40.metallib") backed by
    // GlobalShaderCache + flock()-safe MTLBinaryArchive, falling back to MTLLanguageVersion4_0 source compile
    // when MOMETAL_STRICT_MATH / MOMETAL_SHADER_OVERRIDE_DIR is set or the embedded blob is absent.
    // Does not throw: returns nil when Metal 4 is unsupported or loading fails.
    static id load_embedded_metal4_library(id dev, const std::string& filename);

    // Compiles in-memory Metal 3.0 source under `tag` and opens/creates an on-disk MTLBinaryArchive keyed by
    // (GPU, macOS build, tag, math mode, source SHA-256). Safe to call from worker threads.
    void load_shader_source(const std::string& tag, const std::string& source);

    // Metal 4.0 shader loader (macOS 26.0+ and Apple9 or Apple10). Does not throw: returns false when
    // Metal 4 is unsupported, the shader is missing or the compile fails, so the caller can fall back to Metal 3.
    bool load_library_metal4(const std::string& tag, const std::string& path);

    // Returns a previously loaded MTLLibrary under `tag`, or nil if not loaded.
    id library(const std::string& tag) const;

    // Returns the cached compute pipeline state, or creates it through the library's MTLBinaryArchive.
    // A kernel with function constants is specialized with their defaults.
    id pipeline(const std::string& tag, const std::string& func_name, PipelineHints hints = {});

    // Pipeline state specialized with uint32 and optional bool [[function_constant(index)]] values.
    // cache_key is unused.
    id pipeline_u32_constants(const std::string& tag, const std::string& func_name,
                              const std::string& cache_key,
                              const std::vector<std::pair<uint32_t, uint32_t>>& consts,
                              const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
                              PipelineHints hints = {});

    // Writes archives that gained pipelines to disk (flock()-safe temporary file, then rename). Also called by ~MetalContext.
    void flush_pso_cache();
    size_t pso_archive_hits() const { return pso_archive_hits_.load(std::memory_order_relaxed); }
    size_t pso_archive_misses() const { return pso_archive_misses_.load(std::memory_order_relaxed); }

    // Process-wide cached runtime-source compiler & pipeline factory backed by flock()-safe MTLBinaryArchive.
    // Used by generated shader modules and standalone device tests that hold only an id<MTLDevice>.
    static id compile_source_cached(id dev, const std::string& domain_tag, const std::string& source,
                                    bool allow_metal31_on_apple9 = false);
    static id pipeline_cached(id dev, const std::string& domain_tag, id lib, const std::string& func_name,
                              PipelineHints hints = {});
    static id pipeline_fc_cached(id dev, const std::string& domain_tag, id lib, const std::string& func_name,
                                 const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
                                 const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
                                 PipelineHints hints = {});
    static size_t global_pso_archive_hits() noexcept;
    static size_t global_pso_archive_misses() noexcept;
    static void flush_global_pso_cache();

    // Queue-level MTLResidencySet (macOS 15+). When it is unavailable, add and remove do nothing.
    // Indirect-address allocations (KV slabs, slab tables, scratch heaps) pass required=true;
    // direct-bound weight buffers pass required=false and obey MemoryGovernor::residency_cap_bytes.
    bool supports_residency_set() const { return residency_set_ != nil; }
    id residency_set() const { return residency_set_; }
    void add_resident_allocations(const std::vector<id>& allocs, bool commit_now = true, bool required = true);
    void remove_resident_allocations(const std::vector<id>& allocs, bool commit_now = true);
    size_t resident_bytes() const;
    size_t residency_cap_bytes() const;

    // GPU buffer allocation
    id alloc_private(size_t bytes);
    id alloc_shared(size_t bytes);
    id alloc_shared_uninit(size_t bytes);
    id alloc_shared_copy(const void* data, size_t bytes);

private:
    struct BinaryArchiveState;

    id create_pipeline_from_function(const std::string& tag, const std::string& key,
                                     id fn, const PipelineHints& hints);

    id device_ = nil;
    id queue_ = nil;
    id residency_set_ = nil;
    GpuTier gpu_tier_ = GpuTier::UNKNOWN;
    int est_gpu_cores_ = 16;
    double est_bw_gbs_ = 200.0;
    bool supports_apple9_ = false;
    bool supports_apple10_ = false;
    bool supports_metal4_ = false;
    std::string os_build_;
    std::string gpu_slug_;
    mutable std::mutex mtx_;
    mutable std::mutex residency_mtx_;
    std::unordered_map<uintptr_t, size_t> resident_alloc_sizes_;
    size_t resident_bytes_ = 0;
    bool residency_cap_warned_ = false;
    std::unordered_map<std::string, id> libraries_;
    std::unordered_map<std::string, id> pipelines_;
    std::unordered_map<std::string, std::shared_ptr<BinaryArchiveState>> archives_;
    std::atomic<size_t> pso_archive_hits_{0};
    std::atomic<size_t> pso_archive_misses_{0};
};

} // namespace mi
