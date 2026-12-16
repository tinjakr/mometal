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

struct LaneProbeResult {
    bool probed = false;
    bool passed = false;
    bool forced_fail = false;
    bool from_cache = false;
    bool layout_free_fallback = false;
    uint32_t mismatches = 0;
    std::string layout_id;    // "apple_sg8x8_v1" or "layout_free"
    std::string shader_hash;  // 16-hex SHA-256 of lane probe + linear shader library
    std::string detail;
};

struct NaxKatResult {
    bool attempted = false;
    bool passed = false;
    bool forced_fail = false;
    bool emulated = false;    // true when !supports_apple10() (non-M5+ hardware)
    bool active = false;      // true only when passed && !forced_fail
    std::string detail;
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
    bool supports_apple10() const { return supports_apple10_; }
    bool supports_metal4() const { return supports_metal4_; }

    // Lane-layout known-answer probe (M1 gate LANE). Runs at startup and caches by (gpu, os, shader_hash).
    // When forced_fail is true or the hardware probe detects any mismatch, supports_register_direct_lane()
    // returns false and execution drops to the layout-free fail-safe tier (or refuses cleanly).
    const LaneProbeResult& lane_probe() const noexcept { return lane_probe_; }
    bool supports_register_direct_lane() const noexcept { return lane_probe_.passed && !lane_probe_.forced_fail; }
    LaneProbeResult run_lane_probe(bool force_fail = false, bool bypass_cache = false);

    // Deterministic 16-hex hash of the embedded linear shader library + repack lane LUT (for tile-cache keys).
    static std::string embedded_linear_shader_hash();

    // Metal 4 NAX known-answer test hook & result (M1 gate NAX-KAT).
    void set_force_nax_kat_fail(bool force_fail) noexcept { force_nax_kat_fail_ = force_fail; }
    bool force_nax_kat_fail() const noexcept { return force_nax_kat_fail_; }
    const NaxKatResult& nax_kat_result() const noexcept { return nax_kat_result_; }
    void set_nax_kat_result(const NaxKatResult& r) { nax_kat_result_ = r; }

    // Loads the precompiled .metallib (or embedded .incbin .metallib) if present and not older than its sources,
    // else compiles the .metal source. Honors MOMETAL_SHADER_OVERRIDE_DIR for live shader development.
    void load_shader_file(const std::string& tag, const std::string& path);

    // Loads an embedded or companion precompiled .metallib (e.g. "tfc_ops_m30.metallib",
    // "universal_linear_m30.metallib") backed by a process-wide flock()-safe MTLBinaryArchive.
    // Honors MOMETAL_SHADER_OVERRIDE_DIR, checks precompiled companion .metallib files on disk
    // before falling back to compiling the corresponding .metal source.
    static id load_embedded_library(id dev, const std::string& filename);

    // Metal 4.0 shader loader (macOS 26.0+ and Apple9 or Apple10). Does not throw: returns false when
    // Metal 4 is unsupported, the shader is missing or the compile fails, so the caller can fall back to Metal 3.
    bool load_library_metal4(const std::string& tag, const std::string& path);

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

    // Process-wide cached runtime-source compiler & pipeline factory backed by flock()-safe MTLBinaryArchive.
    // Used by shader source fallback and standalone device tests that hold only an id<MTLDevice>.
    static id compile_source_cached(id dev, const std::string& domain_tag, const std::string& source,
                                    bool allow_metal31_on_apple9 = false);
    static id pipeline_cached(id dev, const std::string& domain_tag, id lib, const std::string& func_name,
                              PipelineHints hints = {});
    static id pipeline_fc_cached(id dev, const std::string& domain_tag, id lib, const std::string& func_name,
                                 const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
                                 const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
                                 PipelineHints hints = {});
    static void flush_global_pso_cache();

    // True when Metal Shader Validation (MTL_SHADER_VALIDATION=1) is active in this process.
    static bool shader_validation_enabled() noexcept;

    // True for the >16 KiB threadgroup-memory kernels whose instrumented TG memory would
    // exceed Apple Silicon's 32 KiB hardware limit under Metal Shader Validation.
    static bool is_validation_exempt_kernel(const char* fn_name) noexcept;

    // Queue-level MTLResidencySet (macOS 15+). When it is unavailable, add and remove do nothing.
    // Indirect-address allocations (KV slabs, slab tables, scratch heaps) pass required=true;
    // direct-bound weight buffers pass required=false and obey MemoryGovernor::residency_cap_bytes.
    bool supports_residency_set() const { return residency_set_ != nil; }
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
    LaneProbeResult lane_probe_{};
    bool force_nax_kat_fail_ = false;
    NaxKatResult nax_kat_result_{};
    std::string os_build_;
    std::string gpu_slug_;
    mutable std::mutex mtx_;
    mutable std::mutex residency_mtx_;
    std::unordered_map<uintptr_t, size_t> resident_alloc_sizes_;
    size_t resident_bytes_ = 0;
    bool residency_cap_warned_ = false;
    bool residency_dirty_ = false;
    std::unordered_map<std::string, id> libraries_;
    std::unordered_map<std::string, id> pipelines_;
    std::unordered_map<std::string, std::shared_ptr<BinaryArchiveState>> archives_;
};

} // namespace mi
