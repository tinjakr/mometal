// Concurrency-aware interval-coloring PlacementArena backed by a single MTLHeapTypePlacement.
// Replaces per-model manual heap-offset math and brings 55-70% scratch aliasing to all models.
// Set MOMETAL_NO_HEAP_ALIASING=1 to allocate standalone private buffers for hazard debugging.
#pragma once

#include "options.hpp"

#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace mi {

class PlacementArena {
public:
    PlacementArena() = default;

    // Declare a temporary buffer live during bitmask `live_phases` (non-zero).
    // Two buffers with (a.live_phases & b.live_phases) == 0 may alias the exact same physical heap bytes.
    uint32_t declare(std::string name, size_t bytes, uint64_t live_phases, size_t alignment = 256u) {
        if (finalized_) throw std::logic_error("PlacementArena::declare called after finalize()");
        if (live_phases == 0ull) live_phases = ~0ull;
        const size_t aligned = normalize_alignment(alignment);
        const uint32_t id = static_cast<uint32_t>(descs_.size());
        descs_.push_back(SlotDesc{
            std::move(name),
            std::max<size_t>(bytes, 16u),
            aligned,
            live_phases,
            0u,
            nil,
        });
        return id;
    }

    void finalize(id<MTLDevice> dev, bool untracked = false) {
        if (finalized_) return;
        if (dev == nil) throw std::invalid_argument("PlacementArena::finalize: null MTLDevice");

        const bool disable_aliasing = options::get_bool(options::OptionId::NoHeapAliasing, false);
        const MTLResourceOptions opts =
            MTLResourceStorageModePrivate |
            (untracked ? MTLResourceHazardTrackingModeUntracked : MTLResourceHazardTrackingModeTracked);

        naive_bytes_ = 0;
        for (const auto& d : descs_) naive_bytes_ += align_up(d.bytes, d.alignment);

        if (descs_.empty()) {
            finalized_ = true;
            return;
        }

        struct FinalizeGuard {
            PlacementArena* self;
            bool committed = false;
            ~FinalizeGuard() {
                if (!committed) self->reset();
            }
        } guard{this, false};

        if (disable_aliasing) {
            for (auto& d : descs_) {
                d.buf = [dev newBufferWithLength:d.bytes options:opts];
                if (d.buf == nil) {
                    throw std::runtime_error("PlacementArena: failed standalone alloc for " + d.name);
                }
            }
            heap_bytes_ = naive_bytes_;
            finalized_ = true;
            guard.committed = true;
            return;
        }

        // Greedy largest-first interval-graph packing over non-overlapping live_phases masks.
        std::vector<uint32_t> order(descs_.size());
        for (uint32_t i = 0; i < descs_.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return descs_[a].bytes > descs_[b].bytes;
        });

        struct Placed {
            size_t begin;
            size_t end;
            uint64_t live_phases;
        };
        std::vector<Placed> placed;
        placed.reserve(descs_.size());

        size_t total_size = 0;
        for (uint32_t idx : order) {
            auto& d = descs_[idx];
            const MTLSizeAndAlign sa = [dev heapBufferSizeAndAlignWithLength:d.bytes options:opts];
            const size_t sz = std::max<size_t>(sa.size, d.bytes);
            const size_t al = normalize_alignment(std::max<size_t>(sa.align, d.alignment));

            // Candidate offsets: 0 and the aligned end of every conflicting already-placed buffer.
            std::vector<size_t> cands;
            cands.reserve(placed.size() + 1);
            cands.push_back(0u);
            for (const auto& p : placed) {
                if ((p.live_phases & d.live_phases) != 0ull) {
                    cands.push_back(align_up(p.end, al));
                }
            }
            std::sort(cands.begin(), cands.end());
            cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

            size_t best_off = 0;
            bool found = false;
            for (size_t off : cands) {
                const size_t end = off + sz;
                bool conflict = false;
                for (const auto& p : placed) {
                    if ((p.live_phases & d.live_phases) == 0ull) continue;
                    if (off < p.end && p.begin < end) {
                        conflict = true;
                        break;
                    }
                }
                if (!conflict) {
                    best_off = off;
                    found = true;
                    break;
                }
            }
            if (!found) best_off = align_up(total_size, al);

            d.heap_offset = best_off;
            placed.push_back(Placed{best_off, best_off + sz, d.live_phases});
            total_size = std::max(total_size, best_off + sz);
        }

        const size_t heap_sz = std::max<size_t>(align_up(total_size, 16384u), 16384u);
        MTLHeapDescriptor* hdesc = [MTLHeapDescriptor new];
        hdesc.type = MTLHeapTypePlacement;
        hdesc.storageMode = MTLStorageModePrivate;
        hdesc.hazardTrackingMode = untracked ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
        hdesc.size = heap_sz;

        heap_ = [dev newHeapWithDescriptor:hdesc];
        if (heap_ == nil) {
            throw std::runtime_error("PlacementArena: failed to allocate MTLHeap of " + std::to_string(heap_sz) + " bytes");
        }
        heap_bytes_ = heap_sz;

        for (auto& d : descs_) {
            d.buf = [heap_ newBufferWithLength:d.bytes options:opts offset:d.heap_offset];
            if (d.buf == nil) {
                throw std::runtime_error("PlacementArena: failed sub-buffer for " + d.name);
            }
        }
        finalized_ = true;
        guard.committed = true;
    }

    id<MTLBuffer> buffer(uint32_t handle) const {
        if (!finalized_ || handle >= descs_.size()) {
            throw std::out_of_range("PlacementArena::buffer invalid handle");
        }
        return descs_[handle].buf;
    }

    size_t offset(uint32_t handle) const {
        if (handle >= descs_.size()) throw std::out_of_range("PlacementArena::offset invalid handle");
        return descs_[handle].heap_offset;
    }

    id<MTLHeap> heap() const noexcept { return heap_; }
    size_t heap_bytes() const noexcept { return heap_bytes_; }
    size_t naive_bytes() const noexcept { return naive_bytes_; }
    bool finalized() const noexcept { return finalized_; }

    void reset() {
        descs_.clear();
        heap_ = nil;
        heap_bytes_ = 0;
        naive_bytes_ = 0;
        finalized_ = false;
    }

private:
    struct SlotDesc {
        std::string name;
        size_t bytes = 0;
        size_t alignment = 256;
        uint64_t live_phases = 0;
        size_t heap_offset = 0;
        id<MTLBuffer> buf = nil;
    };

    static size_t normalize_alignment(size_t a) {
        if (a <= 256u) return 256u;
        if ((a & (a - 1u)) == 0u) return a;
        constexpr size_t kMaxPow2 = size_t(1) << (sizeof(size_t) * 8u - 1u);
        if (a > kMaxPow2) {
            throw std::invalid_argument("PlacementArena: alignment too large");
        }
        size_t p = 256u;
        while (p < a) p <<= 1u;
        return p;
    }

    static size_t align_up(size_t v, size_t a) noexcept {
        if (a <= 1u) return v;
        if ((a & (a - 1u)) == 0u) return (v + a - 1u) & ~(a - 1u);
        return ((v + a - 1u) / a) * a;
    }

    std::vector<SlotDesc> descs_;
    id<MTLHeap> heap_ = nil;
    size_t heap_bytes_ = 0;
    size_t naive_bytes_ = 0;
    bool finalized_ = false;
};

} // namespace mi
