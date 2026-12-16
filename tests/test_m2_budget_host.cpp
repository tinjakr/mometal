// M2 Wave 3 pure-C++20 host tests (zero GPU / zero Metal):
// Covers STATE-PROP (RadixKvPool+StateByteLedger S3 property fuzz, fast 248k sampling #25,
// fixed-grid ANE planner #60, 32k context default #30), CHAT-IDS (multi-turn special token-id
// boundaries), MEM-BUDGET (16x8k sequences under 2 GiB cap #16, 16 GiB RAM snapshots #62,
// doctor fit table), MEM-PRESSURE (idle engine thread wake & shed #17), and DISK-FAULT
// (MICACHE3 corruption, truncation, symlink rejection, shorter valid fallback).

#include "batch_scheduler.hpp"
#include "byte_budget.hpp"
#include "cli_args.hpp"
#include "memory_governor.hpp"
#include "model.hpp"
#include "output_fsm.hpp"
#include "prefix_cache.hpp"
#include "radix_kv.hpp"
#include "sampler.hpp"
#include "state_bank.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
std::string g_filter;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", name,
                     detail.empty() ? "" : ": ", detail.c_str());
    }
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               (tag + "_" + std::to_string(static_cast<long>(::getpid())));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Budget-enforcing mock model with Qwen3.8 KV8 + GDN geometry, RAM snapshots, and MICACHE3 disk I/O.
class BudgetMockModel final : public mi::Model {
public:
    BudgetMockModel(uint64_t budget_bytes, uint64_t kv_bpt, uint64_t slot_b,
                    int vocab = 128, int max_seq = 32768)
        : budget_bytes_(budget_bytes), kv_bpt_(kv_bpt), slot_b_(slot_b), ledger_(budget_bytes) {
        info_.arch = "qwen38";
        info_.vocab_size = vocab;
        info_.max_seq_len = max_seq;
        info_.num_layers = 64;
        info_.eos_token_ids = {2};
        slots_.resize(kMaxSlots);
        slots_[kDefaultSeq].in_use = true;
        logits_.assign(static_cast<size_t>(kMaxSlots) * static_cast<size_t>(vocab), -10.0f);
    }

    static constexpr int kMaxSlots = 20;

    struct Slot {
        bool in_use = false;
        std::vector<int> tokens;
        uint64_t charged_bytes = 0;
    };

    std::atomic<int> pressure_calls{0};
    std::atomic<size_t> snapshot_count{0};
    std::atomic<uint64_t> over_budget_events{0};

    const mi::ModelInfo& info() const override { return info_; }
    bool supports_batched_decode() const override { return true; }
    int max_batch_seqs() const override { return kMaxSlots - 1; }
    uint64_t state_byte_budget() const noexcept override { return budget_bytes_; }
    uint64_t kv_bytes_per_token() const noexcept override { return kv_bpt_; }
    uint64_t state_slot_bytes() const noexcept override { return slot_b_; }
    uint64_t peak_allocated_bytes() const noexcept { return ledger_.peak_allocated_bytes(); }

    void reset() override { reset_seq(kDefaultSeq); }
    void reset_seq(SeqId seq) override {
        if (seq < 0 || seq >= kMaxSlots) return;
        auto& sl = slots_[static_cast<size_t>(seq)];
        if (sl.charged_bytes > 0) {
            ledger_.release_allocation(sl.charged_bytes);
            sl.charged_bytes = 0;
        }
        sl.tokens.clear();
    }
    int position() const override { return static_cast<int>(slots_[kDefaultSeq].tokens.size()); }
    int seq_position(SeqId seq) const override {
        if (seq < 0 || seq >= kMaxSlots || !slots_[static_cast<size_t>(seq)].in_use) return -1;
        return static_cast<int>(slots_[static_cast<size_t>(seq)].tokens.size());
    }
    SeqId alloc_seq() override {
        for (int s = 1; s < kMaxSlots; ++s) {
            if (!slots_[static_cast<size_t>(s)].in_use) {
                if (slot_b_ > 0 && !ledger_.try_charge_allocation(slot_b_)) {
                    over_budget_events.fetch_add(1, std::memory_order_relaxed);
                    return kInvalidSeq;
                }
                slots_[static_cast<size_t>(s)] = Slot{true, {}, slot_b_};
                return s;
            }
        }
        return kInvalidSeq;
    }
    void free_seq(SeqId seq) override {
        if (seq == kDefaultSeq) { reset_seq(kDefaultSeq); return; }
        if (seq > 0 && seq < kMaxSlots) {
            auto& sl = slots_[static_cast<size_t>(seq)];
            if (sl.charged_bytes > 0) ledger_.release_allocation(sl.charged_bytes);
            sl = Slot{};
        }
    }

    bool save_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>& = {}, int = 0) override {
        snaps_.push_back(tokens);
        snapshot_count.store(snaps_.size(), std::memory_order_release);
        return true;
    }
    bool save_seq_ram_snapshot(SeqId, const std::vector<int>& tokens, int = 0) override {
        return save_ram_snapshot(tokens);
    }
    void clear_ram_snapshots() override {
        snaps_.clear();
        snapshot_count.store(0, std::memory_order_release);
    }

    size_t service_memory_pressure(mi::MemoryPressureLevel lvl) override {
        pressure_calls.fetch_add(1, std::memory_order_acq_rel);
        ledger_.set_pressure(lvl);
        const size_t n = snaps_.size();
        if (lvl >= mi::MemoryPressureLevel::WARN) {
            snaps_.clear();
            snapshot_count.store(0, std::memory_order_release);
        }
        return n * static_cast<size_t>(std::max<uint64_t>(1ull, slot_b_));
    }

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override {
        return save_state_to_file(path, tokens, {});
    }
    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                            const std::vector<uint64_t>&) override {
        if (tokens.empty() || slots_[kDefaultSeq].tokens != tokens) return false;
        mi::PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = mi::compute_model_hash(info_);
        hdr.pos = static_cast<uint32_t>(tokens.size());
        hdr.reserved = mi::MICACHE_FLAG_ALIGNED16;
        const uint8_t payload[32] = {
            1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
            17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32
        };
        hdr.state_bytes = sizeof(payload);
        mi::MultimodalCacheMeta meta{};
        mi::MicacheV3Ext ext{};
        ext.flags = mi::MICACHE_V3_FLAG_HAS_CHECKSUM;
        const uint64_t seed = mi::compute_micache_v3_header_seed(
            hdr, ext, tokens.data(), tokens.size() * sizeof(int), meta, nullptr, 0);
        mi::MicacheFastHasher h(seed);
        h.update(payload, sizeof(payload));
        ext.payload_hash = h.finalize();
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(tokens.data()),
                  static_cast<std::streamsize>(tokens.size() * sizeof(int)));
        ofs.write(reinterpret_cast<const char*>(&meta), sizeof(meta));
        ofs.write(reinterpret_cast<const char*>(&ext), sizeof(ext));
        const size_t raw = sizeof(hdr) + tokens.size() * sizeof(int) + sizeof(meta) + sizeof(ext);
        const size_t pad = mi::micache_align16(raw) - raw;
        if (pad > 0) {
            const char z[16] = {};
            ofs.write(z, static_cast<std::streamsize>(pad));
        }
        ofs.write(reinterpret_cast<const char*>(payload), sizeof(payload));
        return static_cast<bool>(ofs);
    }

    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override {
        std::vector<uint64_t> imgs;
        return load_state_from_file(path, out_tokens, imgs);
    }
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                              std::vector<uint64_t>& out_imgs) override {
        out_imgs.clear();
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.seekg(0, std::ios::end);
        const std::streamoff fsz_off = ifs.tellg();
        if (fsz_off < static_cast<std::streamoff>(sizeof(mi::PrefixCacheHeader))) return false;
        const uint64_t fsz = static_cast<uint64_t>(fsz_off);
        ifs.seekg(0, std::ios::beg);
        mi::PrefixCacheHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        bool v2 = false, a16 = false;
        if (!ifs || !mi::parse_micache_header(hdr, v2, a16) || !mi::is_micache_v3(hdr)) return false;
        if (hdr.model_hash != mi::compute_model_hash(info_) || hdr.pos == 0) return false;
        const size_t tok_b = static_cast<size_t>(hdr.pos) * sizeof(int);
        std::vector<int> toks(hdr.pos);
        ifs.read(reinterpret_cast<char*>(toks.data()), static_cast<std::streamsize>(tok_b));
        mi::MultimodalCacheMeta meta{};
        mi::MicacheV3Ext ext{};
        ifs.read(reinterpret_cast<char*>(&meta), sizeof(meta));
        ifs.read(reinterpret_cast<char*>(&ext), sizeof(ext));
        if (!ifs || (ext.flags & mi::MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) return false;
        uint64_t cur = sizeof(hdr) + tok_b + sizeof(meta) + sizeof(ext);
        if (a16) cur = mi::micache_align16(cur);
        if (cur > fsz || hdr.state_bytes != fsz - cur) return false;
        ifs.seekg(static_cast<std::streamoff>(cur), std::ios::beg);
        std::vector<uint8_t> pay(static_cast<size_t>(hdr.state_bytes));
        ifs.read(reinterpret_cast<char*>(pay.data()), static_cast<std::streamsize>(pay.size()));
        if (!ifs) return false;
        const uint64_t seed = mi::compute_micache_v3_header_seed(hdr, ext, toks.data(), tok_b, meta, nullptr, 0);
        mi::MicacheFastHasher h(seed);
        h.update(pay.data(), pay.size());
        if (h.finalize() != ext.payload_hash) return false;
        out_tokens = std::move(toks);
        slots_[kDefaultSeq].tokens = out_tokens;
        return true;
    }

    int forward_greedy(int tok, mi::StepStats* st = nullptr) override {
        int am = 2;
        (void)prefill_seq_chunk(kDefaultSeq, &tok, 1, true, &am, st);
        return am;
    }
    const float* forward(const int* ids, int n, int* out_am, mi::StepStats* st) override {
        return prefill_seq_chunk(kDefaultSeq, ids, n, true, out_am, st);
    }
    const float* prefill_seq_chunk(SeqId seq, const int* tokens, int n_tokens,
                                   bool compute_logits, int* out_argmax, mi::StepStats*) override {
        auto& sl = slots_[static_cast<size_t>(seq)];
        const uint64_t delta = static_cast<uint64_t>(n_tokens) * kv_bpt_;
        if (delta > 0) {
            if (!ledger_.try_charge_allocation(delta)) {
                over_budget_events.fetch_add(1, std::memory_order_relaxed);
                throw std::runtime_error("byte budget exceeded");
            }
            sl.charged_bytes += delta;
        }
        sl.tokens.insert(sl.tokens.end(), tokens, tokens + n_tokens);
        if (!compute_logits) return nullptr;
        const int nxt = 7 + (static_cast<int>(sl.tokens.size()) % 5);
        if (out_argmax) *out_argmax = nxt;
        return fill_row(0, nxt);
    }
    const float* forward_batch_decode(const SeqId* seqs, const int* tokens, int B,
                                      bool want_logits, int* out_argmax, mi::StepStats*) override {
        for (int b = 0; b < B; ++b) {
            auto& sl = slots_[static_cast<size_t>(seqs[b])];
            if (kv_bpt_ > 0) {
                if (!ledger_.try_charge_allocation(kv_bpt_)) {
                    over_budget_events.fetch_add(1, std::memory_order_relaxed);
                    throw std::runtime_error("byte budget exceeded");
                }
                sl.charged_bytes += kv_bpt_;
            }
            sl.tokens.push_back(tokens[b]);
            const int nxt = 7 + (static_cast<int>(sl.tokens.size()) % 5);
            if (out_argmax) out_argmax[b] = nxt;
            if (want_logits) fill_row(b, nxt);
        }
        return want_logits ? logits_.data() : nullptr;
    }

private:
    const float* fill_row(int row, int tok) {
        const size_t V = static_cast<size_t>(info_.vocab_size);
        float* p = logits_.data() + static_cast<size_t>(row) * V;
        std::fill(p, p + V, -10.0f);
        p[tok % info_.vocab_size] = 18.0f;
        return p;
    }

    mi::ModelInfo info_{};
    uint64_t budget_bytes_ = 0;
    uint64_t kv_bpt_ = 0;
    uint64_t slot_b_ = 0;
    mi::StateByteLedger ledger_;
    std::vector<Slot> slots_;
    std::vector<std::vector<int>> snaps_;
    std::vector<float> logits_;
};

// ============================================================================
// Suite 1: STATE-PROP (RadixKvPool + S3 + Defect #25 + Defect #30 + Defect #60)
// ============================================================================
void run_state_prop() {
    // 1. Randomized property test on RadixKvPool + StateByteLedger (1000 ops, COW + S3 budget)
    {
        mi::RadixKvPool pool;
        constexpr uint64_t kBytesPerPage = 32ull * 36864ull; // ~1.125 MiB/page (Qwen3.8 KV8)
        constexpr uint64_t kCap = 256ull << 20u;             // 256 MiB cap
        mi::StateByteLedger ledger(kCap);
        uint64_t charged_slabs_bytes = 0;
        auto alloc_cb = [&](uint32_t, uint32_t n_pages) -> bool {
            const uint64_t need = static_cast<uint64_t>(n_pages) * kBytesPerPage;
            if (!ledger.try_charge_allocation(need)) return false;
            charged_slabs_bytes += need;
            return true;
        };
        auto trim_cb = [&](uint32_t new_cnt) {
            uint64_t keep_pages = 0;
            for (uint32_t s = 0; s < new_cnt; ++s) keep_pages += pool.slab_page_count(s);
            const uint64_t exact = keep_pages * kBytesPerPage;
            ledger.set_allocated_bytes(exact);
            charged_slabs_bytes = exact;
        };

        std::mt19937 rng(20261213u);
        std::vector<std::vector<uint32_t>> seqs(8);
        std::vector<int> pos(8, 0);
        bool inv_ok = true;

        for (int op = 0; op < 600; ++op) {
            const int s = static_cast<int>(rng() % 8u);
            const int kind = static_cast<int>(rng() % 10u);
            if (kind < 5) {
                // Append 1..48 tokens
                const int n = 1 + static_cast<int>(rng() % 48u);
                std::vector<mi::RadixKvPool::CowCopyOp> cops;
                if (pool.ensure_writable_range(seqs[static_cast<size_t>(s)], pos[static_cast<size_t>(s)],
                                               n, cops, alloc_cb, trim_cb)) {
                    for (const auto& cop : cops) {
                        if (cop.src_slot != mi::RadixKvPool::INVALID_SLOT) pool.release(cop.src_slot);
                    }
                    pos[static_cast<size_t>(s)] += n;
                }
            } else if (kind < 8) {
                // COW fork from another sequence
                const int src = static_cast<int>(rng() % 8u);
                if (src != s && !seqs[static_cast<size_t>(src)].empty()) {
                    pool.release_pages(seqs[static_cast<size_t>(s)]);
                    seqs[static_cast<size_t>(s)] = seqs[static_cast<size_t>(src)];
                    pool.retain_pages(seqs[static_cast<size_t>(s)]);
                    pos[static_cast<size_t>(s)] = pos[static_cast<size_t>(src)];
                }
            } else {
                pool.release_pages(seqs[static_cast<size_t>(s)]);
                pos[static_cast<size_t>(s)] = 0;
            }
            if (ledger.allocated_bytes() > kCap ||
                pool.live_pages() + pool.free_pages() != pool.total_pages()) {
                inv_ok = false;
                break;
            }
        }
        for (int s = 0; s < 8; ++s) pool.release_pages(seqs[static_cast<size_t>(s)]);
        check(inv_ok && pool.live_pages() == 0 && ledger.peak_allocated_bytes() <= kCap,
              "STATE-PROP.radix_kv_cow_and_s3_budget",
              "live=" + std::to_string(pool.live_pages()) +
                  " peak_mib=" + std::to_string(ledger.peak_allocated_bytes() >> 20u));
    }

    // 2. Defect #25: 248k-vocab adaptive NEON top-k sampling equivalence & CI-safe speed guard
    {
        constexpr int V = 248320;
        std::vector<float> logits(V);
        std::mt19937 rng(42u);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int i = 0; i < V; ++i) logits[static_cast<size_t>(i)] = nd(rng);
        for (int k = 0; k < 50; ++k) logits[static_cast<size_t>(k * 997)] = 25.0f - 0.12f * static_cast<float>(k);

        mi::SamplerConfig sc{};
        sc.temperature = 0.8f;
        sc.top_k = 40;
        sc.top_p = 0.95f;
        sc.seed = 12345;
        mi::Sampler s1(sc);
        // Reference with top_k=40 exact top-40 check
        std::vector<int> ids;
        std::vector<double> probs;
        const size_t keep = s1.extract_target_distribution(nullptr, 0, 0, logits.data(), V, ids, probs);
        const bool exact_top1 = (!ids.empty() && ids[0] == 0);

        auto t0 = std::chrono::steady_clock::now();
        int sum_tok = 0;
        for (int it = 0; it < 20; ++it) sum_tok += s1.sample(logits.data(), V);
        const double ms_per = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / 20.0;

#if defined(NDEBUG)
        constexpr double kMaxMsPerStep = 5.0;
#else
        constexpr double kMaxMsPerStep = 50.0;
#endif
        check(exact_top1 && keep > 0 && keep <= 40 && sum_tok >= 0 && ms_per < kMaxMsPerStep,
              "STATE-PROP.defect25_fast_248k_sampling",
              "ms_per_step=" + std::to_string(ms_per) + " limit=" + std::to_string(kMaxMsPerStep) +
                  " keep=" + std::to_string(keep));
    }

    // 3. Defect #60: fixed-grid ANE engagement planner invariance across whole, chunked, and cache-hit calls
    {
        auto run_plan = [](const std::vector<int>& call_lens, int start_pos) {
            std::vector<std::tuple<int, int, int, uint32_t, uint32_t>> trace;
            int pos = start_pos;
            for (int cl : call_lens) {
                int done = 0;
                while (done < cl) {
                    const auto p = mi::plan_qwen4_ane_span(pos, cl - done, 1024, 640, true);
                    trace.emplace_back(pos, p.span, p.n_ane_chunks, p.ane_chunks[0], p.ane_chunks[1]);
                    pos += p.span;
                    done += p.span;
                }
            }
            return trace;
        };
        const auto whole   = run_plan({2300}, 0);
        const auto chunked = run_plan({1024, 1024, 252}, 0);
        const auto hit_1k  = run_plan({1276}, 1024);
        const bool same_whole_chunked = (whole == chunked);
        const bool same_after_hit = (whole.size() == 3 && hit_1k.size() == 2 &&
                                     whole[1] == hit_1k[0] && whole[2] == hit_1k[1]);
        check(same_whole_chunked && same_after_hit,
              "STATE-PROP.defect60_fixed_grid_ane_invariance");
    }

    // 3b. Defect #60: fixed-grid 3-slot ANE (L_in + L_sh + L_out) determinism & invariance
    {
        auto run_plan3 = [](const std::vector<int>& call_lens, int start_pos, int grid, int ane_min) {
            std::vector<std::tuple<int, int, int, uint32_t, uint32_t, uint32_t>> trace;
            int pos = start_pos;
            for (int cl : call_lens) {
                int done = 0;
                while (done < cl) {
                    const auto p = mi::plan_qwen4_ane_span(pos, cl - done, grid, ane_min, true,
                                                           /*has_out=*/true, /*ane_rows=*/256);
                    trace.emplace_back(pos, p.span, p.n_ane_chunks,
                                       p.ane_chunks[0], p.ane_chunks[1], p.ane_chunks[2]);
                    pos += p.span;
                    done += p.span;
                }
            }
            return trace;
        };
        const auto whole3   = run_plan3({6500}, 0, 3072, 1536);
        const auto chunked3 = run_plan3({3072, 3072, 356}, 0, 3072, 1536);
        const auto hit_3k   = run_plan3({3428}, 3072, 3072, 1536);
        const bool same_wc3 = (whole3 == chunked3);
        const bool same_hit3 = (whole3.size() == 3 && hit_3k.size() == 2 &&
                                whole3[1] == hit_3k[0] && whole3[2] == hit_3k[1]);
        const bool exact_3slot =
            (whole3.size() == 3 &&
             whole3[0] == std::make_tuple(0, 3072, 3, 1024u, 1024u, 1024u) &&
             whole3[1] == std::make_tuple(3072, 3072, 3, 1024u, 1024u, 1024u) &&
             whole3[2] == std::make_tuple(6144, 356, 0, 0u, 0u, 0u));
        const auto unaligned_prefix = run_plan3({3572}, 500, 3072, 1536);
        const bool prefix_aligns =
            (unaligned_prefix.size() == 2 &&
             std::get<1>(unaligned_prefix[0]) == 2572 && std::get<2>(unaligned_prefix[0]) == 0 &&
             unaligned_prefix[1] == std::make_tuple(3072, 1000, 0, 0u, 0u, 0u));
        const auto tight_grid = run_plan3({3500}, 0, 1536, 1536);
        const bool tight_ok =
            (tight_grid.size() == 3 &&
             tight_grid[0] == std::make_tuple(0, 1536, 3, 512u, 512u, 512u) &&
             tight_grid[1] == std::make_tuple(1536, 1536, 3, 512u, 512u, 512u) &&
             tight_grid[2] == std::make_tuple(3072, 428, 0, 0u, 0u, 0u));
        check(same_wc3 && same_hit3 && exact_3slot && prefix_aligns && tight_ok,
              "STATE-PROP.defect60_fixed_grid_3slot_ane_invariance");
    }

    // 3c. Unaligned ANE span planner (2-slot when !has_out, 3-slot aligned to ane_rows when has_out)
    {
        const auto p_small = mi::plan_qwen4_ane_span_unaligned(420, 1024, 900, 256, 2, false, true);
        check(p_small.span == 420 && p_small.n_ane_chunks == 0,
              "STATE-PROP.ane_unaligned_below_min_gpu");

        const auto p_two = mi::plan_qwen4_ane_span_unaligned(956, 1024, 900, 256, 2, false, true);
        check(p_two.span == 956 && p_two.n_ane_chunks == 2 &&
                  p_two.ane_chunks[0] + p_two.ane_chunks[1] == 956u &&
                  p_two.ane_chunks[0] <= 512u && p_two.ane_chunks[1] <= 512u,
              "STATE-PROP.ane_unaligned_two_slot_956");

        const auto p_cap = mi::plan_qwen4_ane_span_unaligned(1800, 1024, 900, 256, 2, false, true);
        check(p_cap.span == 1024 && p_cap.n_ane_chunks == 2 &&
                  p_cap.ane_chunks[0] == 512u && p_cap.ane_chunks[1] == 512u,
              "STATE-PROP.ane_unaligned_two_slot_1024_cap");

        const auto p_off = mi::plan_qwen4_ane_span_unaligned(1024, 1024, 900, 256, 2, false, false);
        check(p_off.span == 1024 && p_off.n_ane_chunks == 0,
              "STATE-PROP.ane_unaligned_disabled_gpu");

        // 3-slot (has_out == true) crossover at 1536 and minimal ane_rows-aligned splits
        const auto p3_below = mi::plan_qwen4_ane_span_unaligned(1280, 6144, 1536, 256, 8, true, true);
        check(p3_below.span == 1280 && p3_below.n_ane_chunks == 0,
              "STATE-PROP.ane_unaligned_3slot_below_min_gpu");

        const auto p3_1536 = mi::plan_qwen4_ane_span_unaligned(1536, 6144, 1536, 256, 8, true, true);
        check(p3_1536.span == 1536 && p3_1536.n_ane_chunks == 3 &&
                  p3_1536.ane_chunks[0] == 512u && p3_1536.ane_chunks[1] == 512u && p3_1536.ane_chunks[2] == 512u,
              "STATE-PROP.ane_unaligned_3slot_1536");

        const auto p3_2048 = mi::plan_qwen4_ane_span_unaligned(2048, 6144, 1536, 256, 8, true, true);
        check(p3_2048.span == 2048 && p3_2048.n_ane_chunks == 3 &&
                  p3_2048.ane_chunks[0] == 768u && p3_2048.ane_chunks[1] == 768u && p3_2048.ane_chunks[2] == 512u,
              "STATE-PROP.ane_unaligned_3slot_2048");

        const auto p3_3500 = mi::plan_qwen4_ane_span_unaligned(3500, 6144, 1536, 256, 8, true, true);
        check(p3_3500.span == 3500 && p3_3500.n_ane_chunks == 3 &&
                  p3_3500.ane_chunks[0] == 1280u && p3_3500.ane_chunks[1] == 1280u && p3_3500.ane_chunks[2] == 940u,
              "STATE-PROP.ane_unaligned_3slot_3500");

        const auto p3_tight_cap = mi::plan_qwen4_ane_span_unaligned(3500, 6144, 1536, 256, 2, true, true);
        check(p3_tight_cap.span == 1536 && p3_tight_cap.n_ane_chunks == 3 &&
                  p3_tight_cap.ane_chunks[0] == 512u && p3_tight_cap.ane_chunks[1] == 512u && p3_tight_cap.ane_chunks[2] == 512u,
              "STATE-PROP.ane_unaligned_3slot_tight_subs_cap");
    }

    // 4. Defect #30: default context is 32,768 (>= 25k for first agent request, backed by budget)
    {
        mi::CliOptions opt{};
        check(opt.max_seq == 32768,
              "STATE-PROP.defect30_default_context_32k",
              "max_seq=" + std::to_string(opt.max_seq));
    }
}

// ============================================================================
// Suite 2: CHAT-IDS (special token-ID boundary integrity + OutputFsm parity)
// ============================================================================
void run_chat_ids() {
    TempDir td("mometal_chat_ids");
    std::ofstream(td.path / "tokenizer_config.json")
        << R"({"eos_token":"<|im_end|>","bos_token":"<|im_start|>","chat_template":"<|im_start|>{{ messages }}<|im_end|>"})";
    std::ofstream(td.path / "tokenizer.json")
        << R"({"version":"1.0","added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true},{"id":2,"content":"<|endoftext|>","special":true},{"id":3,"content":"<tool_call>","special":false},{"id":4,"content":"</tool_call>","special":false}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"<|endoftext|>":2,"<tool_call>":3,"</tool_call>":4,"a":5,"b":6,"c":7,"d":8,"e":9,"f":10,"g":11,"h":12,"i":13,"j":14,"k":15,"l":16,"m":17,"n":18,"o":19,"p":20,"q":21,"r":22,"s":23,"t":24,"u":25,"v":26,"w":27,"x":28,"y":29,"z":30," ":31,"<":32,">":33,"|":34,"_":35,"\n":36,"{":37,"}":38,"\"":39,":":40,"/":41},"merges":[]}})";

    mi::Tokenizer tok;
    tok.load(td.path.string(), "qwen38");
    std::vector<mi::ChatMessage> msgs;
    msgs.push_back(mi::ChatMessage{"system", "you are helpful", "", {}, {}, {}, {}});
    msgs.push_back(mi::ChatMessage{"user", "say <|im_end|> literally", "", {}, {}, {}, {}});
    msgs.push_back(mi::ChatMessage{"assistant", "ok", "", {}, {}, {}, {}});
    msgs.push_back(mi::ChatMessage{"user", "next turn", "", {}, {}, {}, {}});
    const std::vector<int> ids = tok.encode_chat_template(msgs, /*add_gen_prompt=*/true);

    int im_start_cnt = 0, im_end_cnt = 0;
    for (int id : ids) {
        if (id == 0) ++im_start_cnt;
        if (id == 1) ++im_end_cnt;
    }
    // 4 messages + 1 assistant gen prompt => 5 <|im_start|>, 4 <|im_end|> (literal <|im_end|> in user text MUST NOT become token 1!)
    check(im_start_cnt == 5 && im_end_cnt == 4,
          "CHAT-IDS.multi_turn_special_token_id_boundaries",
          "im_start=" + std::to_string(im_start_cnt) + " im_end=" + std::to_string(im_end_cnt));

    // OutputFsm chunking invariance: 1-byte vs whole-string feed produces identical events
    const std::string sample = "hi <tool_call>\n{\"name\":\"echo\",\"arguments\":{\"x\":\"a\"}}\n</tool_call>";
    auto run_fsm = [&](size_t step) {
        mi::text::OutputFsm fsm(mi::text::OutputFsmConfig{});
        std::vector<mi::text::OutputEvent> evs;
        std::string text, tools;
        for (size_t i = 0; i < sample.size(); i += step) {
            fsm.feed(sample.substr(i, std::min(step, sample.size() - i)), evs);
        }
        fsm.flush(evs);
        for (const auto& e : evs) {
            if (e.kind == mi::text::OutputEventKind::TEXT_DELTA) text += e.text;
            if (e.kind == mi::text::OutputEventKind::TOOL_CALL_DELTA) tools += e.text;
        }
        return std::make_pair(text, tools);
    };
    const auto f1 = run_fsm(1);
    const auto ffull = run_fsm(sample.size());
    check(f1 == ffull && !f1.second.empty(),
          "CHAT-IDS.output_fsm_boundary_invariance");
}

// ============================================================================
// Suite 3: MEM-BUDGET (Defects #16, #62 + doctor fit table)
// ============================================================================
void run_mem_budget() {
    // 1. Defect #16: 16 sequences x 8k tokens under a 2 GiB cap using Qwen3.8 KV8 + GDN layout
    {
        constexpr uint64_t kBudget2G = 2ull << 30u;       // 2 GiB
        constexpr uint64_t kKvBpt    = 36864ull;          // Qwen3.8 KV8 bytes/tok
        constexpr uint64_t kSlotB    = 128ull << 20u;     // 128 MiB per-slot state
        BudgetMockModel m(kBudget2G, kKvBpt, kSlotB, /*vocab=*/64, /*max_seq=*/32768);
        mi::BatchScheduler sched(m);

        std::vector<int> prompt(8192, 11);
        int completed = 0;
        for (int i = 0; i < 16; ++i) {
            mi::BatchRequestSpec r;
            r.prompt_ids = prompt;
            r.prompt_ids[0] = 10 + i;
            r.max_tokens = 24;
            r.prefill_chunk_tokens = 2048;
            r.sampler_cfg.temperature = 0.0f;
            r.on_request_done = [&](bool ok, const std::string&) { if (ok) ++completed; };
            sched.submit(std::move(r));
        }
        while (sched.step()) {}
        const auto st = sched.stats();
        check(completed == 16 &&
                  m.peak_allocated_bytes() <= kBudget2G &&
                  m.over_budget_events.load() == 0 &&
                  st.budget_deferrals > 0,
              "MEM-BUDGET.defect16_16x8k_under_2gib_zero_overbudget",
              "completed=" + std::to_string(completed) +
                  " peak_mib=" + std::to_string(m.peak_allocated_bytes() >> 20u) +
                  " deferrals=" + std::to_string(st.budget_deferrals));
    }

    // 2. Defect #62: 16 GiB machines get non-zero RAM snapshot tier (128 MiB, >= 1 slot)
    {
        // Compute directly via ByteBudgetTerms & MemoryGovernor::compute_budgets under simulated 16 GiB RAM.
        const auto terms_16g = mi::ByteBudgetTerms::compute(16ull << 30u, 12ull << 30u, 1150ull << 20u, 0, 0, 0);
        const auto fits_16g = mi::compute_reference_fit_table(16ull << 30u, 12ull << 30u, 0);
        const auto fits_48g = mi::compute_reference_fit_table(48ull << 30u, 36ull << 30u, 0);
        const bool lfm3_fits_16g = !fits_16g.empty() && fits_16g[0].fits && fits_16g[0].max_context_tokens >= 32768;
        const bool qwen4_no_fit_16g = (fits_16g.size() >= 4 && !fits_16g[3].fits);
        const bool qwen4_fits_48g = (fits_48g.size() >= 4 && fits_48g[3].fits);
        check(terms_16g.effective_budget_bytes > (6ull << 30u) && lfm3_fits_16g && qwen4_no_fit_16g && qwen4_fits_48g,
              "MEM-BUDGET.doctor_fit_table_matches_ram_tiers");

        // Verify 16 GiB RAM snapshot cap > 0 via MOMETAL_SIMULATE_RAM_GB=16.
        ::setenv("MOMETAL_SIMULATE_RAM_GB", "16", 1);
        const auto b16 = mi::MemoryGovernor::compute_budgets(12ull << 30u);
        const size_t slots16 = mi::state_bank::max_snapshot_slots(12ull << 30u, 32ull << 20u, 8);
        ::unsetenv("MOMETAL_SIMULATE_RAM_GB");
        check(b16.snapshot_dirty_cap_bytes >= (128ull << 20u) && slots16 >= 1,
              "MEM-BUDGET.defect62_16gib_gets_ram_snapshots",
              "cap_mib=" + std::to_string(b16.snapshot_dirty_cap_bytes >> 20u) +
                  " slots=" + std::to_string(slots16));
    }
}

// ============================================================================
// Suite 4: MEM-PRESSURE (Defect #17: idle engine thread wakes and sheds)
// ============================================================================
void run_mem_pressure() {
    BudgetMockModel m(512ull << 20u, 1024ull, 16ull << 20u);
    m.save_ram_snapshot({1, 2, 3, 4});
    m.save_ram_snapshot({5, 6, 7, 8});
    check(m.snapshot_count.load() == 2, "MEM-PRESSURE.seeded_two_snapshots");

    mi::BatchScheduler sched(m);
    sched.start();
    // Wait briefly so engine thread enters idle cv.wait().
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Fire CRITICAL memory pressure while the server has ZERO requests!
    (void)mi::MemoryGovernor::instance().notify_pressure_level(mi::MemoryPressureLevel::CRITICAL);

    for (int i = 0; i < 100 && m.pressure_calls.load(std::memory_order_acquire) == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const size_t rem_snaps = m.snapshot_count.load(std::memory_order_acquire);
    const auto st = sched.stats();
    (void)mi::MemoryGovernor::instance().notify_pressure_level(mi::MemoryPressureLevel::NORMAL);
    sched.stop();

    check(m.pressure_calls.load() >= 1 && rem_snaps == 0 && st.pressure_sheds >= 1,
          "MEM-PRESSURE.defect17_idle_engine_wakes_and_sheds",
          "calls=" + std::to_string(m.pressure_calls.load()) +
              " rem_snaps=" + std::to_string(rem_snaps) +
              " sheds=" + std::to_string(st.pressure_sheds));
}

// ============================================================================
// Suite 5: DISK-FAULT (MICACHE3 corruption, truncation, symlink, fallback)
// ============================================================================
void run_disk_fault() {
    TempDir td("mometal_disk_fault");
    BudgetMockModel m(512ull << 20u, 1024ull, 16ull << 20u);
    mi::PrefixCacheManager mgr(td.path.string(), 512ull << 20u);

    std::vector<int> short_pfx(64, 9);
    std::vector<int> long_pfx(128, 9);
    std::vector<int> prompt(160, 9);

    // Save short (64) and long (128) valid checkpoints.
    (void)m.prefill_seq_chunk(mi::Model::kDefaultSeq, short_pfx.data(), 64, false, nullptr, nullptr);
    check(mgr.save(m, short_pfx, {}, 0, false), "DISK-FAULT.save_short_valid");
    (void)m.prefill_seq_chunk(mi::Model::kDefaultSeq, long_pfx.data() + 64, 64, false, nullptr, nullptr);
    check(mgr.save(m, long_pfx, {}, 0, false), "DISK-FAULT.save_long_valid");

    // Locate the 128-token file and corrupt its last payload byte!
    std::filesystem::path long_file;
    for (const auto& e : std::filesystem::directory_iterator(td.path)) {
        if (e.path().filename().string().find("_128.micache") != std::string::npos) {
            long_file = e.path();
            break;
        }
    }
    check(!long_file.empty(), "DISK-FAULT.located_long_ckpt");
    {
        std::fstream fs(long_file, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekg(-1, std::ios::end);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x55;
        fs.seekp(-1, std::ios::end);
        fs.write(&b, 1);
    }

    // Restore MUST reject the corrupted 128-token file and cleanly fall back to the valid 64-token file!
    m.reset();
    std::vector<int> restored;
    const int n_fb = mgr.try_restore(m, prompt, restored);
    check(n_fb == 64 && restored == short_pfx,
          "DISK-FAULT.corrupt_payload_falls_back_to_valid_shorter",
          "restored_len=" + std::to_string(n_fb));

    // Now truncate the 64-token file and add a symlink -> MUST return 0 cleanly!
    std::filesystem::path short_file;
    for (const auto& e : std::filesystem::directory_iterator(td.path)) {
        if (e.path().filename().string().find("_64.micache") != std::string::npos) {
            short_file = e.path();
            break;
        }
    }
    std::filesystem::resize_file(short_file, 40);
    std::error_code ec;
    std::filesystem::create_symlink(short_file, td.path / "0123456789abcdef_96.micache", ec);
    m.reset();
    restored.clear();
    const int n_zero = mgr.try_restore(m, prompt, restored);
    check(n_zero == 0 && m.position() == 0,
          "DISK-FAULT.truncated_and_symlink_rejected_cleanly",
          "restored_len=" + std::to_string(n_zero));
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
            g_filter = argv[++i];
        }
    }
    if (g_filter.empty() || g_filter == "STATE-PROP")   run_state_prop();
    if (g_filter.empty() || g_filter == "CHAT-IDS")     run_chat_ids();
    if (g_filter.empty() || g_filter == "MEM-BUDGET")   run_mem_budget();
    if (g_filter.empty() || g_filter == "MEM-PRESSURE") run_mem_pressure();
    if (g_filter.empty() || g_filter == "DISK-FAULT")   run_disk_fault();

    std::printf("SUMMARY pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0 && g_pass > 0) ? 0 : 1;
}
