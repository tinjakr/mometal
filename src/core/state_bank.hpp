#pragma once

#include "memory_governor.hpp"
#include "radix_kv.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "hal/checked_metal.hpp"
#endif

namespace mi {

// Compile-time invariants locking the 32-slab 1M-token RadixKvPool schedule across host and MSL shaders.
static_assert(RadixKvPool::MAX_SLABS == 32u, "RadixKvPool::MAX_SLABS must be 32 (lockstep with MSL KvSlabTable)");

constexpr uint32_t kv_slab_schedule_total_pages() noexcept {
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < RadixKvPool::MAX_SLABS; ++i) {
        sum += RadixKvPool::SLAB_SCHEDULE[i];
    }
    return sum;
}

constexpr uint32_t kv_slab_schedule_max_pages() noexcept {
    uint32_t mx = 0u;
    for (uint32_t i = 0u; i < RadixKvPool::MAX_SLABS; ++i) {
        if (RadixKvPool::SLAB_SCHEDULE[i] > mx) mx = RadixKvPool::SLAB_SCHEDULE[i];
    }
    return mx;
}

// Fast-math Metal sincos() degrades and returns (0, 0) above ~6.59e6 rad.
// Locking the context cap to 1,048,576 tokens keeps a 6.3x safety margin across all RoPE kernels.
static constexpr uint32_t kMaxRopePosition = 1048576u;

static_assert(kv_slab_schedule_total_pages() * RadixKvPool::PAGE_TOK == kMaxRopePosition,
              "32-slab KV schedule must total exactly 1,048,576 tokens (1M)");
static_assert(kMaxRopePosition <= 1048576u,
              "kMaxRopePosition must stay <= 1,048,576 tokens for fast-math Metal sincos() safety");
static_assert(kv_slab_schedule_max_pages() <= 1536u,
              "Max single KV slab must stay <= 1536 pages (49,152 tokens) to avoid 2.5 GiB allocation spikes");

inline void validate_max_seq_len(int max_seq_len, const char* context = "mometal") {
    if (max_seq_len <= 0 || static_cast<uint64_t>(max_seq_len) > kMaxRopePosition) {
        throw std::invalid_argument(
            std::string(context ? context : "mometal") + ": max_seq_len=" + std::to_string(max_seq_len) +
            " outside valid range [1, " + std::to_string(kMaxRopePosition) +
            "] (RoPE fast-math sincos safety cap)");
    }
}

namespace state_bank {

// Computes the maximum RAM snapshot ring size permitted by the unified MemoryGovernor budget.
// Returns 0 when hard_cap == 0, the snapshot dirty cap is 0 or smaller than slot_bytes,
// or under CRITICAL pressure.
inline size_t max_snapshot_slots(uint64_t recommended_max_ws, size_t slot_bytes, size_t hard_cap) noexcept {
    if (hard_cap == 0u) return 0u;
    const auto budgets = MemoryGovernor::compute_budgets(recommended_max_ws);
    if (budgets.snapshot_dirty_cap_bytes == 0u ||
        MemoryGovernor::instance().pressure() >= MemoryPressureLevel::CRITICAL) {
        return 0u;
    }
    if (slot_bytes == 0u) return hard_cap;
    const size_t fit = budgets.snapshot_dirty_cap_bytes / slot_bytes;
    if (fit == 0u) return 0u;
    return std::min<size_t>(fit, hard_cap);
}

// Selects a target slot index in a snapshot ring:
//   1. Oldest invalidated slot first,
//   2. Appends a fresh slot up to `max_slots`,
//   3. Evicts the LRU slot of lowest `pin_priority`.
template <typename Slot, typename IsValidFn>
inline size_t select_capture_slot(std::vector<Slot>& ring, size_t max_slots, IsValidFn&& is_valid) {
    if (max_slots == 0u) {
        throw std::invalid_argument("state_bank::select_capture_slot: max_slots must be > 0");
    }
    size_t target = ring.size();
    for (size_t i = 0; i < ring.size(); ++i) {
        if (!is_valid(ring[i])) {
            if (target == ring.size() || ring[i].last_used_seq < ring[target].last_used_seq) {
                target = i;
            }
        }
    }
    if (target != ring.size()) return target;
    if (ring.size() < max_slots) {
        ring.emplace_back();
        return ring.size() - 1u;
    }
    target = 0u;
    for (size_t i = 1u; i < ring.size(); ++i) {
        const auto& cur = ring[i];
        const auto& best = ring[target];
        if (cur.pin_priority < best.pin_priority ||
            (cur.pin_priority == best.pin_priority && cur.last_used_seq < best.last_used_seq)) {
            target = i;
        }
    }
    return target;
}

// Selects the best victim snapshot to evict when reclaiming KV pages: prefers snapshots holding
// exclusive (refcnt == 1) pages, then lowest pin_priority, then oldest last_used_seq.
template <typename Slot, typename IsValidFn, typename HasExclusiveFn>
inline size_t select_kv_eviction_victim(const std::vector<Slot>& ring,
                                        IsValidFn&& is_valid,
                                        HasExclusiveFn&& has_exclusive) {
    size_t victim = ring.size();
    bool victim_excl = false;
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto& s = ring[i];
        if (!is_valid(s)) continue;
        const bool excl = has_exclusive(s);
        if (victim == ring.size() ||
            (excl && !victim_excl) ||
            (excl == victim_excl &&
             (s.pin_priority < ring[victim].pin_priority ||
              (s.pin_priority == ring[victim].pin_priority &&
               s.last_used_seq < ring[victim].last_used_seq)))) {
            victim = i;
            victim_excl = excl;
        }
    }
    return victim;
}

// Checks multimodal span integrity: a prefix of length `prefix_pos` must not terminate inside
// an image-token run, and must contain exactly `expected_images` image-token runs.
inline bool prefix_image_spans_match(const std::vector<int>& target_tokens,
                                     int prefix_pos,
                                     int image_token_id,
                                     size_t expected_images) noexcept {
    if (image_token_id < 0) return true;
    if (prefix_pos <= 0 || static_cast<size_t>(prefix_pos) >= target_tokens.size()) return false;
    if (target_tokens[static_cast<size_t>(prefix_pos) - 1u] == image_token_id &&
        target_tokens[static_cast<size_t>(prefix_pos)] == image_token_id) {
        return false;
    }
    size_t spans = 0u;
    for (int k = 0; k < prefix_pos; ++k) {
        if (target_tokens[static_cast<size_t>(k)] == image_token_id &&
            (k == 0 || target_tokens[static_cast<size_t>(k - 1)] != image_token_id)) {
            ++spans;
        }
    }
    return spans == expected_images;
}

// Orders candidate restore slot indices by longest prefix first, breaking ties by most-recently-used.
template <typename Slot>
inline void sort_restore_candidates(const std::vector<Slot>& ring, std::vector<size_t>& cands) {
    std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
        const auto& sa = ring[a];
        const auto& sb = ring[b];
        if (sa.position != sb.position) return sa.position > sb.position;
        return sa.last_used_seq > sb.last_used_seq;
    });
}

#ifdef __OBJC__
// Mark an idle RAM snapshot's GPU state buffer Volatile after its capture blit finishes so macOS
// can reclaim its backing pages under memory pressure instead of swapping active model weights.
inline void mark_buffer_volatile(id buf) noexcept {
    if (buf == nil) return;
    mi::checked_metal::check_not_in_flight(buf, "mark_buffer_volatile");
    [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateVolatile];
}

// Transition a snapshot buffer back to NonVolatile before restoring from it.
// Returns false if macOS already purged the buffer (MTLPurgeableStateEmpty), signaling that the
// snapshot must be discarded and the caller should fall back to disk/prefill.
inline bool pin_buffer_nonvolatile(id buf) noexcept {
    if (buf == nil) return true;
    MTLPurgeableState prev = [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateNonVolatile];
    return prev != MTLPurgeableStateEmpty;
}

// Explicitly discard and release a snapshot's GPU state buffer on eviction.
inline void discard_and_release_buffer(__strong id& buf) noexcept {
    if (buf == nil) return;
    mi::checked_metal::check_not_in_flight(buf, "discard_and_release_buffer");
    [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateEmpty];
    buf = nil;
}

// Non-blocking poll of an async capture CB. If the CB finished with an error, calls `on_invalidate()`.
// Returns true if the slot remains valid (in-flight or completed cleanly).
template <typename InvalidateFn>
inline bool poll_capture_cb(__strong id& save_cb, InvalidateFn&& on_invalidate) {
    if (save_cb == nil) return true;
    id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)save_cb;
    if (scb.status < MTLCommandBufferStatusCompleted) return true;
    const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
    save_cb = nil;
    if (!ok) {
        on_invalidate();
        return false;
    }
    return true;
}

// Waits for a candidate's capture CB (if still in flight) and pins its GPU buffer NonVolatile.
// Calls `on_invalidate()` and returns false if either the capture failed or macOS purged the buffer.
template <typename InvalidateFn>
inline bool wait_and_pin_candidate(__strong id& save_cb, __strong id& state_buf, InvalidateFn&& on_invalidate) {
    if (save_cb != nil) {
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)save_cb;
        [scb waitUntilCompleted];
        const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
        save_cb = nil;
        if (!ok) {
            on_invalidate();
            return false;
        }
    }
    if (state_buf != nil && !pin_buffer_nonvolatile(state_buf)) {
        on_invalidate();
        return false;
    }
    return true;
}
#endif

} // namespace state_bank

} // namespace mi
