// Shared Unified Memory Byte Budget Ledger, Admission Reservation, Fit Table, and
// Grid-Aligned ANE Engagement Planner (NORTH_STAR.md 4.6, 4.8; Defects #16, #17, #30, #60, #62).
#pragma once

#include "memory_governor.hpp"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

struct ByteBudgetTerms {
    uint64_t total_ram_bytes = 0;
    uint64_t wired_limit_bytes = 0;
    uint64_t os_reserve_bytes = 0;
    uint64_t unwired_map_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t ane_pack_bytes = 0;
    uint64_t ane_charged_bytes = 0;     // 1.35x ane_pack_bytes (NORTH_STAR.md 4.6)
    uint64_t fixed_cost_bytes = 0;      // weight_bytes + ane_charged_bytes
    uint64_t user_cap_bytes = 0;        // 0 = unset
    uint64_t wired_term_bytes = 0;      // max(0, wired_limit - fixed_cost)
    uint64_t ram_term_bytes = 0;        // max(0, total_ram - os_reserve - unwired_map - fixed_cost)
    uint64_t effective_budget_bytes = 0;

    static ByteBudgetTerms compute(uint64_t total_ram,
                                   uint64_t wired_limit,
                                   uint64_t weight_bytes,
                                   uint64_t ane_pack_bytes = 0,
                                   uint64_t unwired_map_bytes = 0,
                                   uint64_t user_cap_bytes = 0) noexcept {
        ByteBudgetTerms t{};
        t.total_ram_bytes = total_ram;
        t.wired_limit_bytes = (wired_limit > 0) ? wired_limit : ((total_ram * 3ull) / 4ull);
        // Reserve 3 GiB (or 20% of RAM, capped at 6 GiB) for macOS kernel & desktop.
        const uint64_t os_pct = total_ram / 5ull;
        t.os_reserve_bytes = std::clamp<uint64_t>(os_pct, 3ull << 30u, 6ull << 30u);
        if (total_ram <= (8ull << 30u)) t.os_reserve_bytes = total_ram / 4ull;
        t.unwired_map_bytes = unwired_map_bytes;
        t.weight_bytes = weight_bytes;
        t.ane_pack_bytes = ane_pack_bytes;
        // Neural Engine packs charged at 1.35x their on-disk/mapped bytes (measured 1.02..1.29x).
        t.ane_charged_bytes = (ane_pack_bytes * 135ull + 99ull) / 100ull;
        t.fixed_cost_bytes = t.weight_bytes + t.ane_charged_bytes;
        t.user_cap_bytes = user_cap_bytes;

        t.wired_term_bytes = (t.wired_limit_bytes > t.fixed_cost_bytes)
            ? (t.wired_limit_bytes - t.fixed_cost_bytes) : 0ull;
        const uint64_t ram_overhead = t.os_reserve_bytes + t.unwired_map_bytes + t.fixed_cost_bytes;
        t.ram_term_bytes = (t.total_ram_bytes > ram_overhead)
            ? (t.total_ram_bytes - ram_overhead) : 0ull;

        uint64_t eff = std::min(t.wired_term_bytes, t.ram_term_bytes);
        if (t.user_cap_bytes > 0) {
            eff = std::min(eff, t.user_cap_bytes);
        }
        t.effective_budget_bytes = eff;
        return t;
    }
};

// Shared byte-budget ledger enforcing S3 (NORTH_STAR.md 4.6, Defect #16):
//   - Hard byte cap on KV slabs + snapshots + per-sequence state (no allow_over_cap escape hatch).
//   - Admission reservation per sequence for bounded state + min(prompt + max_tokens, ctx_limit) KV.
//   - Dynamic budget reduction under kernel memory pressure (WARN -> 75%, CRITICAL -> 50%).
//   - Largest single slab <= budget / 16 (floor 4 MiB).
class StateByteLedger {
public:
    explicit StateByteLedger(uint64_t base_budget_bytes = 0) noexcept
        : base_budget_bytes_(base_budget_bytes) {}

    void set_base_budget(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        base_budget_bytes_ = bytes;
    }

    uint64_t base_budget() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return base_budget_bytes_;
    }

    void set_pressure(MemoryPressureLevel lvl) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        pressure_ = lvl;
    }

    MemoryPressureLevel pressure() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return pressure_;
    }

    uint64_t effective_budget() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return effective_budget_locked();
    }

    uint64_t max_slab_bytes() const noexcept {
        const uint64_t b = effective_budget();
        if (b == 0) return 0;
        return std::max<uint64_t>(4ull << 20u, b / 16ull);
    }

    // Reserve bytes for a sequence at admission. Fails (returns false) if base/effective budget would overflow.
    bool try_reserve(uint64_t seq_key, uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t cap = effective_budget_locked();
        if (cap == 0) return true; // budget disabled / unbounded mock
        auto it = reservations_.find(seq_key);
        const uint64_t prev = (it != reservations_.end()) ? it->second : 0ull;
        const uint64_t base_reserved = (reserved_bytes_ >= prev) ? (reserved_bytes_ - prev) : 0ull;
        if (base_reserved > cap || bytes > cap - base_reserved) return false;
        try {
            if (it != reservations_.end()) {
                it->second = bytes;
            } else {
                reservations_.emplace(seq_key, bytes);
            }
        } catch (const std::bad_alloc&) {
            return false;
        }
        reserved_bytes_ = base_reserved + bytes;
        return true;
    }

    void release_reservation(uint64_t seq_key) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = reservations_.find(seq_key);
        if (it != reservations_.end()) {
            reserved_bytes_ = (reserved_bytes_ >= it->second) ? (reserved_bytes_ - it->second) : 0ull;
            reservations_.erase(it);
        }
    }

    // Hard byte check before allocating a new KV slab, snapshot, or state buffer (S3).
    bool try_charge_allocation(uint64_t delta_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t cap = effective_budget_locked();
        if (cap > 0 && (allocated_bytes_ > cap || delta_bytes > cap - allocated_bytes_)) {
            return false;
        }
        if (delta_bytes > UINT64_MAX - allocated_bytes_) {
            return false;
        }
        allocated_bytes_ += delta_bytes;
        if (allocated_bytes_ > peak_allocated_bytes_) {
            peak_allocated_bytes_ = allocated_bytes_;
        }
        return true;
    }

    void release_allocation(uint64_t delta_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        allocated_bytes_ = (allocated_bytes_ >= delta_bytes) ? (allocated_bytes_ - delta_bytes) : 0ull;
    }

    void set_allocated_bytes(uint64_t exact_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        allocated_bytes_ = exact_bytes;
        if (allocated_bytes_ > peak_allocated_bytes_) {
            peak_allocated_bytes_ = allocated_bytes_;
        }
    }

    uint64_t allocated_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return allocated_bytes_;
    }

    uint64_t peak_allocated_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return peak_allocated_bytes_;
    }

    uint64_t reserved_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return reserved_bytes_;
    }

private:
    uint64_t effective_budget_locked() const noexcept {
        if (base_budget_bytes_ == 0) return 0;
        if (pressure_ == MemoryPressureLevel::CRITICAL) return base_budget_bytes_ / 2ull;
        if (pressure_ == MemoryPressureLevel::WARN) return (base_budget_bytes_ * 3ull) / 4ull;
        return base_budget_bytes_;
    }

    mutable std::mutex mtx_;
    uint64_t base_budget_bytes_ = 0;
    uint64_t allocated_bytes_ = 0;
    uint64_t peak_allocated_bytes_ = 0;
    uint64_t reserved_bytes_ = 0;
    MemoryPressureLevel pressure_ = MemoryPressureLevel::NORMAL;
    std::unordered_map<uint64_t, uint64_t> reservations_;
};

// Reference model fit estimation shared by `mometal doctor` and MEM-BUDGET gate (NORTH_STAR.md 4.6).
struct ReferenceModelFit {
    std::string name;
    std::string arch;
    uint64_t weight_bytes = 0;
    uint64_t ane_pack_bytes = 0;
    uint64_t fixed_state_bytes = 0; // per-sequence recurrent/conv state
    uint64_t kv_bytes_per_tok = 0;  // KV8 bytes/token
    bool fits = false;
    int max_context_tokens = 0;
    uint64_t state_budget_bytes = 0;
};

inline std::vector<ReferenceModelFit> compute_reference_fit_table(
    uint64_t total_ram_bytes,
    uint64_t wired_limit_bytes = 0,
    uint64_t user_cap_bytes = 0
) {
    struct Spec {
        const char* name;
        const char* arch;
        uint64_t weight_mib;
        uint64_t ane_mib;
        uint64_t state_mib;
        uint64_t kv_bpt;
        int hard_ctx_cap;
    };
    static constexpr Spec kSpecs[] = {
        {"LFM3-1.7B (Q4 + KV8)",      "lfm3",     1150,    0,   16,  16384,  32768},
        {"Inkling2-Mini (Q4 + KV8)",  "inkling2", 4200,    0,   64,  24576,  32768},
        {"Qwen3.8-27B (Q4 + KV8)",    "qwen38",  16400,    0,  224,  36864, 131072},
        {"Qwen4-35B-A3B (Q4 + KV8)",  "qwen4",   20800, 1200,  192,  21800, 262144},
    };
    std::vector<ReferenceModelFit> out;
    out.reserve(sizeof(kSpecs) / sizeof(kSpecs[0]));
    for (const auto& s : kSpecs) {
        ReferenceModelFit r{};
        r.name = s.name;
        r.arch = s.arch;
        r.weight_bytes = s.weight_mib << 20u;
        r.ane_pack_bytes = s.ane_mib << 20u;
        r.fixed_state_bytes = s.state_mib << 20u;
        r.kv_bytes_per_tok = s.kv_bpt;
        const auto terms = ByteBudgetTerms::compute(
            total_ram_bytes, wired_limit_bytes, r.weight_bytes, r.ane_pack_bytes, 0, user_cap_bytes);
        r.state_budget_bytes = terms.effective_budget_bytes;
        if (terms.effective_budget_bytes > r.fixed_state_bytes + (4096ull * r.kv_bytes_per_tok)) {
            r.fits = true;
            const uint64_t avail_kv = terms.effective_budget_bytes - r.fixed_state_bytes;
            const uint64_t raw_tok = avail_kv / std::max<uint64_t>(1ull, r.kv_bytes_per_tok);
            // Round down to clean 1024-token multiples, clamped to model's practical cap.
            const uint64_t rounded = (raw_tok / 1024ull) * 1024ull;
            r.max_context_tokens = static_cast<int>(std::min<uint64_t>(rounded, static_cast<uint64_t>(s.hard_ctx_cap)));
        }
        out.push_back(std::move(r));
    }
    return out;
}

// Pure, deterministic Neural Engine span engagement planner (Defect #60, NORTH_STAR.md 4.8).
// Guarantees that ANE routing depends ONLY on fixed grid alignment (`grid_chunk`) and whether
// the span reaches `ane_min`, NEVER on how many tokens remain in the caller's buffer beyond
// the current grid tile. Thus whole-prompt prefill, fixed-grid chunked prefill, and post-cache-hit
// prefill route the exact same tokens through ANE with identical sub-chunk splits.
struct AneSpanPlan {
    int span = 0;
    int n_ane_chunks = 0;
    uint32_t ane_chunks[3] = {0u, 0u, 0u};
};

// Helper: split `span` tokens across 3 ANE slots (L_in + L_sh + L_out), keeping slot 0 & 1
// aligned to `ane_rows` sub-blocks when `span > 2 * ane_rows` so total CoreML ANE sub-block
// dispatches stay minimal (`ceil(span / ane_rows)`).
inline bool split_qwen4_ane_3slot(int span, int max_per_chunk, int ane_rows,
                                  uint32_t out_chunks[3]) noexcept {
    if (span < 3 || max_per_chunk < 1 || span > 3 * max_per_chunk) return false;
    int m0 = 0, m1 = 0, m2 = 0;
    if (ane_rows > 0 && span > 2 * ane_rows) {
        const int max_sub = std::max(1, max_per_chunk / ane_rows);
        const int max_c = std::min(max_per_chunk, max_sub * ane_rows);
        if (span > 3 * max_c) {
            m0 = (span + 2) / 3;
            m1 = (span - m0 + 1) / 2;
            m2 = span - m0 - m1;
        } else {
            const int total_sub = (span + ane_rows - 1) / ane_rows;
            const int s0 = std::min(max_sub, (total_sub + 2) / 3);
            const int s1 = std::min(max_sub, (total_sub - s0 + 1) / 2);
            m0 = std::min(max_c, std::min(span - 2, s0 * ane_rows));
            m1 = std::min(max_c, std::min(span - m0 - 1, s1 * ane_rows));
            m2 = span - m0 - m1;
        }
    } else {
        m0 = (span + 2) / 3;
        m1 = (span - m0 + 1) / 2;
        m2 = span - m0 - m1;
    }
    if (m0 <= 0 || m1 <= 0 || m2 <= 0 ||
        m0 > max_per_chunk || m1 > max_per_chunk || m2 > max_per_chunk) {
        return false;
    }
    out_chunks[0] = static_cast<uint32_t>(m0);
    out_chunks[1] = static_cast<uint32_t>(m1);
    out_chunks[2] = static_cast<uint32_t>(m2);
    return true;
}

inline AneSpanPlan plan_qwen4_ane_span(int abs_pos, int rem, int grid_chunk, int ane_min, bool use_ane,
                                       bool has_out = false, int ane_rows = 0) noexcept {
    AneSpanPlan p{};
    if (rem <= 0) return p;
    const int g = std::max(1, grid_chunk);
    // Align to the next fixed grid boundary so a partial pre-grid prefix finishes on GPU first,
    // then every subsequent full grid tile starts at `abs_pos % g == 0`.
    const int offset_in_grid = (abs_pos >= 0) ? (abs_pos % g) : 0;
    const int to_grid_end = g - offset_in_grid;
    const int span = std::min(rem, to_grid_end);
    p.span = span;
    if (use_ane && offset_in_grid == 0 && span >= ane_min && span >= (has_out ? 3 : 2)) {
        if (has_out) {
            uint32_t mc[3] = {0u, 0u, 0u};
            if (split_qwen4_ane_3slot(span, span, ane_rows, mc)) {
                p.n_ane_chunks = 3;
                p.ane_chunks[0] = mc[0];
                p.ane_chunks[1] = mc[1];
                p.ane_chunks[2] = mc[2];
            }
        } else {
            const int ma = (span + 1) / 2;
            const int mb = span - ma;
            p.n_ane_chunks = 2;
            p.ane_chunks[0] = static_cast<uint32_t>(ma);
            p.ane_chunks[1] = static_cast<uint32_t>(mb);
        }
    }
    return p;
}

// Unaligned ANE span planner for low-latency incremental turns (e.g. visual streaming turns and
// arbitrary-offset long prefills). Uses 3-slot overlapped ANE (L_in + L_sh + L_out) when `has_out`
// is true, or 2-slot ANE (L_in + L_sh) otherwise, whenever `rem >= ane_min`.
inline AneSpanPlan plan_qwen4_ane_span_unaligned(int rem, int max_span, int ane_min,
                                                 int ane_rows, int ane_subs,
                                                 bool has_out, bool use_ane) noexcept {
    AneSpanPlan p{};
    if (rem <= 0) return p;
    const int cap = std::max(1, max_span);
    const int rows = std::max(1, ane_rows);
    const int max_per_chunk = rows * std::max(1, ane_subs);
    const int eff_min = std::max(has_out ? 3 : 2, ane_min);
    if (!use_ane || rem < eff_min) {
        p.span = std::min(rem, cap);
        return p;
    }
    if (has_out) {
        const int span = std::min(rem, std::min(cap, 3 * max_per_chunk));
        p.span = span;
        uint32_t mc[3] = {0u, 0u, 0u};
        if (split_qwen4_ane_3slot(span, max_per_chunk, rows, mc)) {
            p.n_ane_chunks = 3;
            p.ane_chunks[0] = mc[0];
            p.ane_chunks[1] = mc[1];
            p.ane_chunks[2] = mc[2];
        }
        return p;
    }
    const int span = std::min(rem, std::min(cap, 2 * max_per_chunk));
    const int ma = (span + 1) / 2;
    const int mb = span - ma;
    p.span = span;
    if (ma > 0 && mb > 0 && ma <= max_per_chunk) {
        p.n_ane_chunks = 2;
        p.ane_chunks[0] = static_cast<uint32_t>(ma);
        p.ane_chunks[1] = static_cast<uint32_t>(mb);
    }
    return p;
}

} // namespace mi
