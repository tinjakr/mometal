// System-wide Unified Memory Governor for Apple Silicon (16 GiB - 512 GiB Macs).
// Tracks Mach VM phys_footprint / swap / HOST_VM_INFO64, subscribes to DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
// enforces RAM-tier staging/snapshot/residency budgets, and provides F_NOCACHE UBC hygiene helpers.
#pragma once

#include "vm_stats.hpp"
#include "options.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace mi {

enum class MemoryPressureLevel : uint8_t {
    NORMAL   = 0,
    WARN     = 1,
    CRITICAL = 2,
};

// Sets F_NOCACHE on large sequential file descriptors so checkpoint/pack writes and scans
// never evict hot MAP_SHARED safetensors or model.hwx weight pages from macOS UBC.
inline void set_fd_nocache(int fd) noexcept {
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (fd >= 0) {
        (void)::fcntl(fd, F_NOCACHE, 1);
    }
#else
    (void)fd;
#endif
}

struct RamTierBudgets {
    uint64_t effective_ram_bytes = 0;
    size_t   micache_staging_bytes = 64ull << 20;  // 16 MiB (<=24 GiB) or 64 MiB (>24 GiB)
    size_t   snapshot_dirty_cap_bytes = 512ull << 20; // 128 / 256 / 512 / 960 MiB by tier
    size_t   residency_cap_bytes = 0;              // <= 0.72 * recommended_max_working_set
    size_t   prefetch_cap_bytes = 0;               // <= 0.65 * live available RAM
};

class MemoryGovernor {
public:
    using ShedCallback = std::function<size_t(MemoryPressureLevel)>;

    static MemoryGovernor& instance() {
        static MemoryGovernor* g = new MemoryGovernor();
        return *g;
    }

    // Allows CI/tests to simulate 16/24/36/48 GiB Macs via MOMETAL_SIMULATE_RAM_GB (TestHook, compiled out of release).
    static uint64_t effective_total_ram_bytes() noexcept {
        try {
            if (auto sim = options::get_double(options::OptionId::SimulateRamGb)) {
                if (std::isfinite(*sim) && *sim >= 8.0 && *sim <= 1024.0) {
                    const uint64_t gb = static_cast<uint64_t>(*sim);
                    if (gb >= 8ull && gb <= 1024ull) {
                        return gb << 30u;
                    }
                }
            }
        } catch (...) {}
        const auto snap = vm::capture_snapshot();
        return snap.total_ram_bytes > 0 ? snap.total_ram_bytes : (32ull << 30u);
    }

    static RamTierBudgets compute_budgets(uint64_t recommended_max_ws = 0) noexcept {
        const auto snap = vm::capture_snapshot();
        const uint64_t ram = effective_total_ram_bytes();
        const uint64_t ram_gb = ram >> 30u;

        RamTierBudgets b{};
        b.effective_ram_bytes = ram;
        b.micache_staging_bytes = (ram_gb <= 24ull) ? (16ull << 20u) : (64ull << 20u);
        if (ram_gb <= 16ull) {
            // Defect #62 (NORTH_STAR.md 4.6): 16 GiB machines get a bounded 128 MiB RAM snapshot tier
            // so prefix reuse works there too (evicted immediately under WARN/CRITICAL pressure).
            b.snapshot_dirty_cap_bytes = 128ull << 20u;
        } else if (ram_gb <= 24ull) {
            b.snapshot_dirty_cap_bytes = 256ull << 20u;
        } else if (ram_gb <= 48ull) {
            b.snapshot_dirty_cap_bytes = 512ull << 20u;
        } else {
            b.snapshot_dirty_cap_bytes = 960ull << 20u;
        }

        const uint64_t ws = (recommended_max_ws > 0) ? recommended_max_ws : (ram * 2u / 3u);
        b.residency_cap_bytes = static_cast<size_t>((ws * 72ull) / 100ull);
        const uint64_t avail = (snap.available_ram_bytes > 0) ? std::min(snap.available_ram_bytes, ram) : (ram / 2u);
        b.prefetch_cap_bytes = static_cast<size_t>((avail * 65ull) / 100ull);
        return b;
    }

    MemoryPressureLevel pressure() const noexcept {
        return static_cast<MemoryPressureLevel>(pressure_.load(std::memory_order_acquire));
    }

    // Registers an eviction/shedding callback (returns bytes reclaimed). Returns registration token ID.
    uint64_t register_shedder(ShedCallback cb) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t id = ++next_id_;
        shedders_.push_back({id, std::move(cb)});
        return id;
    }

    void unregister_shedder(uint64_t id) {
        std::unique_lock<std::mutex> lk(mtx_);
        shedders_.erase(
            std::remove_if(shedders_.begin(), shedders_.end(), [id](const Entry& e) { return e.id == id; }),
            shedders_.end());
        // Wait for any in-flight trigger_shed() invocation on an async GCD queue to finish before
        // returning to the caller's destructor (prevents UAF on raw-`this` shedder captures).
        shed_cv_.wait(lk, [this]() { return active_sheds_ == 0u; });
    }

    // Proactively runs registered shedders if live available RAM is below `bytes_needed + reserve`.
    size_t ensure_headroom(size_t bytes_needed, MemoryPressureLevel min_level = MemoryPressureLevel::WARN) {
        const auto snap = vm::capture_snapshot();
        const uint64_t ram = effective_total_ram_bytes();
        const uint64_t reserve = std::min<uint64_t>(ram / 8u, 2ull << 30u);
        const bool tight = (snap.available_ram_bytes > 0) &&
                           (snap.available_ram_bytes < static_cast<uint64_t>(bytes_needed) + reserve);
        const MemoryPressureLevel cur = pressure();
        if (!tight && cur == MemoryPressureLevel::NORMAL) return 0;
        const MemoryPressureLevel lvl = (cur == MemoryPressureLevel::CRITICAL) ? MemoryPressureLevel::CRITICAL : min_level;
        return trigger_shed(lvl);
    }

    // Registers an idle engine-thread wake callback invoked whenever memory pressure changes (Defect #17).
    using WakeCallback = std::function<void(MemoryPressureLevel)>;

    uint64_t register_wake_hook(WakeCallback cb) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t id = ++next_id_;
        wake_hooks_.push_back({id, std::move(cb)});
        return id;
    }

    void unregister_wake_hook(uint64_t id) {
        std::unique_lock<std::mutex> lk(mtx_);
        wake_hooks_.erase(
            std::remove_if(wake_hooks_.begin(), wake_hooks_.end(), [id](const WakeEntry& e) { return e.id == id; }),
            wake_hooks_.end());
        shed_cv_.wait(lk, [this]() { return active_sheds_ == 0u; });
    }

    // Updates pressure level, triggers shedders, and wakes idle engine threads (used by GCD handler and tests).
    size_t notify_pressure_level(MemoryPressureLevel lvl) {
        pressure_.store(static_cast<uint8_t>(lvl), std::memory_order_release);
        size_t freed = 0;
        if (lvl != MemoryPressureLevel::NORMAL) {
            freed = trigger_shed(lvl);
        } else {
            notify_wake_hooks(lvl);
        }
        return freed;
    }

    size_t trigger_shed(MemoryPressureLevel lvl) {
        std::vector<ShedCallback> cbs;
        std::vector<WakeCallback> wakes;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cbs.reserve(shedders_.size());
            for (const auto& e : shedders_) cbs.push_back(e.cb);
            wakes.reserve(wake_hooks_.size());
            for (const auto& w : wake_hooks_) wakes.push_back(w.cb);
            ++active_sheds_;
        }
        struct ActiveGuard {
            MemoryGovernor* self;
            ~ActiveGuard() {
                std::lock_guard<std::mutex> lk(self->mtx_);
                --self->active_sheds_;
                if (self->active_sheds_ == 0u) self->shed_cv_.notify_all();
            }
        } guard{this};
        size_t freed = 0;
        for (const auto& cb : cbs) {
            if (cb) freed += cb(lvl);
        }
        for (const auto& w : wakes) {
            if (w) w(lvl);
        }
        return freed;
    }

private:
    struct Entry {
        uint64_t id;
        ShedCallback cb;
    };
    struct WakeEntry {
        uint64_t id;
        WakeCallback cb;
    };

    void notify_wake_hooks(MemoryPressureLevel lvl) {
        std::vector<WakeCallback> wakes;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            wakes.reserve(wake_hooks_.size());
            for (const auto& w : wake_hooks_) wakes.push_back(w.cb);
            ++active_sheds_;
        }
        struct ActiveGuard {
            MemoryGovernor* self;
            ~ActiveGuard() {
                std::lock_guard<std::mutex> lk(self->mtx_);
                --self->active_sheds_;
                if (self->active_sheds_ == 0u) self->shed_cv_.notify_all();
            }
        } guard{this};
        for (const auto& w : wakes) {
            if (w) w(lvl);
        }
    }

    MemoryGovernor() {
#if defined(__APPLE__)
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
        pressure_src_ = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            q);
        if (pressure_src_) {
            dispatch_source_set_event_handler(pressure_src_, ^{
                const unsigned long flags = dispatch_source_get_data(pressure_src_);
                MemoryPressureLevel lvl = MemoryPressureLevel::NORMAL;
                if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) lvl = MemoryPressureLevel::CRITICAL;
                else if (flags & DISPATCH_MEMORYPRESSURE_WARN) lvl = MemoryPressureLevel::WARN;
                (void)notify_pressure_level(lvl);
            });
            dispatch_resume(pressure_src_);
        }
#endif
    }

    std::atomic<uint8_t> pressure_{0};
    std::mutex mtx_;
    std::condition_variable shed_cv_;
    size_t active_sheds_ = 0;
    uint64_t next_id_ = 0;
    std::vector<Entry> shedders_;
    std::vector<WakeEntry> wake_hooks_;
#if defined(__APPLE__)
    dispatch_source_t pressure_src_ = nullptr;
#endif
};

} // namespace mi
