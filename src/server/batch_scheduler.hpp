#pragma once

// Pure-C++20 continuous batching & shared-prefix tree decoding scheduler (mometal_host).
// Drives any Model with supports_batched_decode() == true via chunked prefill interleaved
// with lockstep multi-sequence decode, zero-copy COW prefix attachment, and OpenAI n > 1
// prompt-once tree forking.
//
// Threading model:
// - Synchronous unit tests can submit() requests and pump step() directly on one thread.
// - HTTP server starts a single engine thread via start() / stop(), acquiring an optional
//   external mutex (e.g. ServerState::infer_mtx) only around GPU work in step().

#include "byte_budget.hpp"
#include "model.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mi {

enum class JobPriority : uint8_t {
    INTERACTIVE = 0,
    BACKGROUND  = 1,
};

enum class CachePromptMode : uint8_t {
    FULL        = 0, // true (default): save cut, breakpoints, grid, N-1/end-of-prefill, end-of-turn, disk
    PREFIX_ONLY = 1, // "prefix": save ONLY snapshot_cut_pos ONCE (pin_priority=1) when cut > cached_tokens
    NONE        = 2, // false: never write RAM or disk prefix snapshots
};

struct BatchRequestSpec {
    std::vector<int> prompt_ids;
    int max_tokens = 256;
    bool max_tokens_explicit = true; // false when client omitted max_tokens (caps initial KV reservation headroom)
    int n = 1; // parallel choices (1..model.max_batch_seqs())
    SamplerConfig sampler_cfg{};
    std::vector<int> eos_token_ids;
    int prefill_chunk_tokens = 512;
    size_t snapshot_cut_pos = 0; // optional system+tools prefix cut to snapshot for COW reuse
    std::vector<size_t> cache_breakpoints; // request-derived cache_control breakpoints (never traffic-derived)
    JobPriority priority = JobPriority::INTERACTIVE;
    CachePromptMode cache_prompt = CachePromptMode::FULL; // FULL (`true`), PREFIX_ONLY (`"prefix"`), NONE (`false`)

    // Callbacks (must be non-blocking; invoked from scheduler engine thread).
    std::function<bool()> is_cancelled;
    // Optional disk prefix restore hook invoked at admission under infer_mtx (Defect #18).
    // Returns total matched prefix tokens (> ram_matched if restored from disk, else ram_matched).
    std::function<int(Model::SeqId seq, const std::vector<int>& prompt, int ram_matched)> try_disk_restore;
    // Optional callback reporting highest cached/created breakpoint position before on_prefill_done (Defect #26).
    std::function<void(int max_cache_created_pos)> on_cache_created;
    std::function<void(int cached_tokens)> on_prefill_done;
    // Return false to stop this choice immediately (e.g. stop sequence matched or client disconnected).
    std::function<bool(int choice_idx, int token_id)> on_token;
    std::function<void(int choice_idx, const std::string& finish_reason, int gen_tokens)> on_choice_done;
    // Optional hook reporting final choice-0 token sequence for post-turn disk prefix cache save (Defect #18).
    std::function<void(std::vector<int> full_tokens)> on_disk_save_candidate;
    std::function<void(bool ok, const std::string& error_msg)> on_request_done;
};

struct BatchSchedulerStats {
    uint64_t requests_completed = 0;
    uint64_t requests_cancelled = 0;
    uint64_t requests_failed = 0;
    uint64_t isolated_job_failures = 0;
    uint64_t decode_steps = 0;
    uint64_t decode_tokens = 0;
    uint64_t prefill_chunks = 0;
    uint64_t prefix_tokens_reused = 0;
    uint64_t disk_prefix_hits = 0;
    uint64_t cow_forks = 0;
    uint64_t spec_rounds = 0;
    uint64_t spec_tokens = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t auto_prefix_pins = 0;
    uint64_t srf_preemptions = 0;
    uint64_t pressure_sheds = 0;
    uint64_t budget_deferrals = 0;
    int max_batch_seen = 0;
};

class BatchScheduler {
public:
    BatchScheduler(Model& model,
                   std::mutex* external_infer_mtx = nullptr,
                   std::atomic<int>* urgent_counter = nullptr,
                   std::atomic<int64_t>* last_req_end_ns = nullptr)
        : model_(model),
          infer_mtx_(external_infer_mtx),
          urgent_counter_(urgent_counter),
          last_req_end_ns_(last_req_end_ns),
          max_slots_(std::max(1, model.max_batch_seqs())),
          ledger_(model.state_byte_budget()) {
        ledger_.set_pressure(MemoryGovernor::instance().pressure());
        wake_hook_id_ = MemoryGovernor::instance().register_wake_hook([this](MemoryPressureLevel lvl) {
            ledger_.set_pressure(lvl);
            {
                std::lock_guard<std::mutex> lk(queue_mtx_);
                if (lvl != MemoryPressureLevel::NORMAL) {
                    const uint8_t v = static_cast<uint8_t>(lvl);
                    uint8_t prev = pending_pressure_.load(std::memory_order_relaxed);
                    while (v > prev && !pending_pressure_.compare_exchange_weak(prev, v, std::memory_order_release)) {}
                }
            }
            queue_cv_.notify_one();
        });
    }

    ~BatchScheduler() {
        if (wake_hook_id_ != 0) {
            MemoryGovernor::instance().unregister_wake_hook(wake_hook_id_);
            wake_hook_id_ = 0;
        }
        stop();
    }

    BatchScheduler(const BatchScheduler&) = delete;
    BatchScheduler& operator=(const BatchScheduler&) = delete;

    // Submit a new request into the scheduler queue (thread-safe).
    void submit(BatchRequestSpec spec) {
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            if (stopping_) {
                if (spec.on_request_done) spec.on_request_done(false, "Server shutting down");
                return;
            }
            if (urgent_counter_) urgent_counter_->fetch_add(1, std::memory_order_acq_rel);
            inflight_jobs_.fetch_add(1, std::memory_order_acq_rel);
            pending_count_.fetch_add(1, std::memory_order_acq_rel);
            pending_.push_back(std::move(spec));
        }
        queue_cv_.notify_one();
    }

    void start() {
        std::lock_guard<std::mutex> lk(queue_mtx_);
        if (running_) return;
        stopping_ = false;
        stopping_flag_.store(false, std::memory_order_release);
        running_ = true;
        worker_ = std::thread([this]() { run_loop(); });
    }

    void stop() {
        std::deque<BatchRequestSpec> dropped;
        bool was_running = false;
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            stopping_ = true;
            stopping_flag_.store(true, std::memory_order_release);
            was_running = running_;
            if (!running_) {
                dropped.swap(pending_);
                if (!dropped.empty()) {
                    const int cnt = static_cast<int>(dropped.size());
                    if (urgent_counter_) urgent_counter_->fetch_sub(cnt, std::memory_order_acq_rel);
                    inflight_jobs_.fetch_sub(cnt, std::memory_order_acq_rel);
                    pending_count_.fetch_sub(cnt, std::memory_order_acq_rel);
                }
            }
        }
        if (!was_running) {
            for (auto& spec : dropped) {
                if (spec.on_request_done) {
                    try { spec.on_request_done(false, "Server shutting down"); } catch (...) {}
                }
            }
            if (!jobs_.empty()) {
                std::unique_lock<std::mutex> infer_lk;
                if (infer_mtx_) infer_lk = std::unique_lock<std::mutex>(*infer_mtx_);
                for (auto& jp : jobs_) {
                    cancel_active_job(*jp, "Server shutting down");
                }
                jobs_.clear();
            }
            while (!waiting_.empty()) {
                WaitingEntry ent = std::move(waiting_.front());
                waiting_.pop_front();
                if (ent.spec.on_request_done) {
                    try { ent.spec.on_request_done(false, "Server shutting down"); } catch (...) {}
                }
                release_urgent_ticket();
                std::lock_guard<std::mutex> slk(stats_mtx_);
                ++stats_.requests_cancelled;
            }
            return;
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(queue_mtx_);
        running_ = false;
    }

    bool has_work() const {
        return inflight_jobs_.load(std::memory_order_acquire) > 0;
    }

    BatchSchedulerStats stats() const {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        return stats_;
    }

    // Performs one scheduling tick:
    // 1. Drains newly submitted requests and cancels dead ones.
    // 2. Runs ONE lockstep batched decode step across all active Decoding lanes.
    // 3. Admits at most ONE waiting job into Prefilling (when slots allow) and runs ONE prefill chunk.
    // Returns true if any work was performed or remains active.
    bool step() {
        return step_internal(nullptr);
    }

private:
    bool step_internal(bool* out_did_work) {
        if (out_did_work) *out_did_work = false;
        service_pending_pressure();
        drain_pending_queue();
        if (waiting_.empty() && jobs_.empty()) return false;

        std::unique_lock<std::mutex> infer_lk;
        if (infer_mtx_) infer_lk = std::unique_lock<std::mutex>(*infer_mtx_);

        bool did_work = false;
        ++tick_seq_;
        // Phase 1: Decode-first across all active decoding lanes (per-job / per-batch fault isolated, Defect #21).
        if (run_decode_step()) {
            did_work = true;
        }

        // Phase 2: Interleave at most ONE prefill chunk (SRF + aging + prefix coalescing, Defect #27 & #61).
        // If an external interactive/vision request is waiting on infer_mtx_, yield instead of starting a
        // background prefill chunk (or any prefill chunk right after a decode step) so tail spikes stay minimal.
        const bool yield_prefill_for_urgent = has_external_urgent() && (did_work || !has_interactive_work());
        if (!yield_prefill_for_urgent && run_prefill_step()) {
            did_work = true;
        }

        // Reclaim finished/cancelled/failed jobs.
        cleanup_finished_jobs();

        if (last_req_end_ns_ && did_work) {
            last_req_end_ns_->store(
                std::chrono::steady_clock::now().time_since_epoch().count(),
                std::memory_order_relaxed);
        }
        if (out_did_work) *out_did_work = did_work;
        return did_work || !waiting_.empty() || !jobs_.empty();
    }
    struct ChoiceLane {
        int choice_idx = 0;
        Model::SeqId seq = Model::kInvalidSeq;
        Sampler sampler;
        int next_tok = 0;
        int gen_count = 0;
        int eff_max_tokens = 0;
        bool active = false;
        bool finished = false;
        std::string finish_reason = "length";
        std::vector<int> full_tokens;

        explicit ChoiceLane(const SamplerConfig& sc) : sampler(sc) {}
    };

    struct ActiveJob {
        enum class Phase { PREFILLING, DECODING, DONE };

        BatchRequestSpec spec;
        Phase phase = Phase::PREFILLING;
        Model::SeqId root_seq = Model::kInvalidSeq;
        int cached_tokens = 0;
        int max_cache_created_pos = 0;
        int prefill_pos = 0;
        bool cut_snap_saved = false;
        size_t next_bp_idx = 0;
        bool n_minus_1_saved = false;
        uint64_t arrival_tick = 0;
        uint64_t job_id = 0;
        uint64_t reserved_gen_tokens = 0;
        int slots_reserved = 0;
        std::vector<ChoiceLane> choices;
        bool notified_done = false;
        bool ok = true;
        std::string err_msg;
    };

    struct WaitingEntry {
        BatchRequestSpec spec;
        uint64_t arrival_tick = 0;
    };

    static bool is_eos_id(int tok, const std::vector<int>& eos_ids) {
        for (int e : eos_ids) {
            if (tok == e) return true;
        }
        return false;
    }

    static int common_prefix_len(const std::vector<int>& a, const std::vector<int>& b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return static_cast<int>(i);
    }

    // Defect #21: Per-job fault isolation. Fails ONLY `job`, freeing its slots without resetting
    // the model, failing unrelated healthy jobs, or wiping RAM snapshots.
    void fail_single_job(ActiveJob& job, const std::string& reason) {
        if (job.job_id != 0) {
            ledger_.release_reservation(job.job_id);
        }
        if (job.root_seq != Model::kInvalidSeq) {
            try { model_.free_seq(job.root_seq); } catch (...) {}
            job.root_seq = Model::kInvalidSeq;
        }
        for (auto& c : job.choices) {
            if (c.seq != Model::kInvalidSeq) {
                try { model_.free_seq(c.seq); } catch (...) {}
                c.seq = Model::kInvalidSeq;
            }
            c.active = false;
            c.finished = true;
        }
        job.phase = ActiveJob::Phase::DONE;
        job.ok = false;
        job.err_msg = reason;
        if (!job.notified_done) {
            job.notified_done = true;
            if (job.spec.on_request_done) {
                try { job.spec.on_request_done(false, reason); } catch (...) {}
            }
            release_urgent_ticket();
            std::lock_guard<std::mutex> slk(stats_mtx_);
            ++stats_.requests_failed;
            ++stats_.isolated_job_failures;
        }
    }

    int used_slots() const {
        int used = 0;
        for (const auto& j : jobs_) {
            if (j->phase == ActiveJob::Phase::PREFILLING) {
                used += j->slots_reserved;
            } else if (j->phase == ActiveJob::Phase::DECODING) {
                for (const auto& c : j->choices) {
                    if (c.active && c.seq != Model::kInvalidSeq) ++used;
                }
            }
        }
        return used;
    }

    void release_urgent_ticket() {
        if (urgent_counter_) {
            urgent_counter_->fetch_sub(1, std::memory_order_acq_rel);
        }
        inflight_jobs_.fetch_sub(1, std::memory_order_acq_rel);
    }

    // True when an external run_locked() or vision ingest thread is actively waiting on infer_mtx_.
    bool has_external_urgent() const noexcept {
        return urgent_counter_ != nullptr && infer_mtx_ != nullptr &&
               urgent_counter_->load(std::memory_order_acquire) > inflight_jobs_.load(std::memory_order_acquire);
    }

    bool has_interactive_work() const noexcept {
        for (const auto& j : jobs_) {
            if (j->phase != ActiveJob::Phase::DONE && j->spec.priority == JobPriority::INTERACTIVE) return true;
        }
        for (const auto& w : waiting_) {
            if (w.spec.priority == JobPriority::INTERACTIVE) return true;
        }
        return false;
    }

    void drain_pending_queue() {
        std::deque<BatchRequestSpec> incoming;
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            incoming.swap(pending_);
            if (!incoming.empty()) {
                pending_count_.fetch_sub(static_cast<int>(incoming.size()), std::memory_order_acq_rel);
            }
        }
        while (!incoming.empty()) {
            waiting_.push_back(WaitingEntry{std::move(incoming.front()), tick_seq_});
            incoming.pop_front();
        }
    }

    bool job_cancelled(const BatchRequestSpec& spec) const {
        if (stopping_flag_.load(std::memory_order_acquire)) return true;
        return spec.is_cancelled && spec.is_cancelled();
    }

    void cancel_active_job(ActiveJob& job, const std::string& reason) {
        if (job.job_id != 0) {
            ledger_.release_reservation(job.job_id);
        }
        if (job.root_seq != Model::kInvalidSeq) {
            try { model_.free_seq(job.root_seq); } catch (...) {}
            job.root_seq = Model::kInvalidSeq;
        }
        for (auto& c : job.choices) {
            if (c.seq != Model::kInvalidSeq) {
                try { model_.free_seq(c.seq); } catch (...) {}
                c.seq = Model::kInvalidSeq;
            }
            c.active = false;
            c.finished = true;
        }
        job.phase = ActiveJob::Phase::DONE;
        job.ok = false;
        job.err_msg = reason;
        if (!job.notified_done) {
            job.notified_done = true;
            if (job.spec.on_request_done) {
                try { job.spec.on_request_done(false, reason); } catch (...) {}
            }
            release_urgent_ticket();
            std::lock_guard<std::mutex> slk(stats_mtx_);
            ++stats_.requests_cancelled;
        }
    }

    void finish_choice(ActiveJob& job, ChoiceLane& c, const std::string& reason, bool allow_end_snapshot) {
        if (c.finished) return;
        c.finish_reason = reason;
        c.active = false;
        c.finished = true;
        if (c.seq != Model::kInvalidSeq) {
            if (job.spec.cache_prompt == CachePromptMode::FULL && allow_end_snapshot && c.choice_idx == 0 &&
                static_cast<int>(c.full_tokens.size()) == model_.seq_position(c.seq) &&
                c.full_tokens.size() >= 32u) {
                try { (void)model_.save_seq_ram_snapshot(c.seq, c.full_tokens, /*pin_priority=*/1); } catch (...) {}
                if (job.spec.on_disk_save_candidate) {
                    try { job.spec.on_disk_save_candidate(c.full_tokens); } catch (...) {}
                }
            }
            try { model_.free_seq(c.seq); } catch (...) {}
            c.seq = Model::kInvalidSeq;
        }
        if (job.spec.on_choice_done) {
            try { job.spec.on_choice_done(c.choice_idx, c.finish_reason, c.gen_count); } catch (...) {}
        }
    }

    void check_job_complete(ActiveJob& job) {
        if (job.phase == ActiveJob::Phase::DONE) return;
        for (const auto& c : job.choices) {
            if (!c.finished) return;
        }
        job.phase = ActiveJob::Phase::DONE;
        if (job.job_id != 0) {
            ledger_.release_reservation(job.job_id);
        }
        if (!job.notified_done) {
            job.notified_done = true;
            if (job.spec.on_request_done) {
                try { job.spec.on_request_done(true, ""); } catch (...) {}
            }
            release_urgent_ticket();
            std::lock_guard<std::mutex> slk(stats_mtx_);
            ++stats_.requests_completed;
        }
    }

    void emit_sampled_token(ActiveJob& job, ChoiceLane& c, int tok) {
        if (is_eos_id(tok, job.spec.eos_token_ids)) {
            finish_choice(job, c, "stop", /*allow_end_snapshot=*/true);
            return;
        }
        ++c.gen_count;
        bool keep = true;
        if (job.spec.on_token) {
            keep = job.spec.on_token(c.choice_idx, tok);
        }
        if (!keep) {
            finish_choice(job, c, "stop", /*allow_end_snapshot=*/true);
            return;
        }
        if (c.gen_count >= c.eff_max_tokens || model_.seq_position(c.seq) >= model_.info().max_seq_len) {
            finish_choice(job, c, "length", /*allow_end_snapshot=*/true);
            return;
        }
        c.next_tok = tok;
    }

    bool run_decode_step() {
        struct LaneRef {
            ActiveJob* job;
            ChoiceLane* lane;
        };
        std::vector<LaneRef> batch;
        batch.reserve(static_cast<size_t>(max_slots_));

        for (auto& jp : jobs_) {
            ActiveJob& job = *jp;
            if (job.phase != ActiveJob::Phase::DECODING) continue;
            bool cancelled = false;
            try {
                cancelled = job_cancelled(job.spec);
            } catch (const std::exception& ex) {
                fail_single_job(job, ex.what());
                continue;
            } catch (...) {
                fail_single_job(job, "cancel check error");
                continue;
            }
            if (cancelled) {
                cancel_active_job(job, stopping_flag_.load(std::memory_order_acquire)
                                           ? "Server shutting down" : "request cancelled");
                continue;
            }
            for (auto& c : job.choices) {
                if (!c.active || c.finished) continue;
                if (model_.seq_position(c.seq) >= model_.info().max_seq_len) {
                    finish_choice(job, c, "length", /*allow_end_snapshot=*/true);
                    continue;
                }
                const uint64_t needed_gen = std::max<uint64_t>(1ull, static_cast<uint64_t>(c.gen_count));
                if (!try_grow_job_reservation(job, needed_gen)) {
                    finish_choice(job, c, "length", /*allow_end_snapshot=*/false);
                    continue;
                }
                batch.push_back(LaneRef{&job, &c});
            }
            check_job_complete(job);
        }

        if (batch.empty()) return false;

        const int B = static_cast<int>(batch.size());

        // Solo-lane speculative decoding fast-path: when exactly one lane is decoding and no other
        // request is prefilling or queued, use the model's native DFlash2/MTP speculative round so
        // single-stream latency/throughput stays at 100% native speed, yielding cleanly on the very
        // next tick (~10-30 ms) if concurrent requests arrive.
        if (B == 1 && waiting_.empty() && pending_count_.load(std::memory_order_acquire) == 0 &&
            !has_external_urgent()) {
            bool has_prefilling = false;
            for (const auto& jp : jobs_) {
                if (jp->phase == ActiveJob::Phase::PREFILLING) {
                    has_prefilling = true;
                    break;
                }
            }
            if (!has_prefilling) {
                ActiveJob& job = *batch[0].job;
                ChoiceLane& c = *batch[0].lane;
                const bool greedy = c.sampler.is_greedy();
                const bool can_spec = greedy ? model_.supports_seq_mtp(c.seq)
                                             : model_.supports_seq_mtp_sampled(c.seq);
                if (can_spec) {
                    int rem_tok = std::min(c.eff_max_tokens - c.gen_count,
                                           model_.info().max_seq_len - model_.seq_position(c.seq));
                    if (has_kv_byte_budget()) {
                        const uint64_t used_before = static_cast<uint64_t>(std::max(0, c.gen_count - 1));
                        const uint64_t res_rem = (job.reserved_gen_tokens > used_before)
                            ? (job.reserved_gen_tokens - used_before) : 1ull;
                        rem_tok = static_cast<int>(std::min<uint64_t>(
                            static_cast<uint64_t>(std::max(0, rem_tok)), res_rem));
                    }
                    if (rem_tok >= 2) {
                        c.sampler.observe(c.next_tok);
                        c.full_tokens.push_back(c.next_tok);
                        std::vector<int> spec_out;
                        StepStats st{};
                        model_.set_max_spec_tokens(rem_tok);
                        try {
                            if (greedy) {
                                model_.forward_seq_mtp_greedy(c.seq, c.next_tok, spec_out, &st);
                            } else {
                                model_.forward_seq_mtp_sampled(c.seq, c.next_tok, c.sampler, spec_out, &st);
                            }
                        } catch (const std::exception& ex) {
                            model_.set_max_spec_tokens(0);
                            fail_single_job(job, ex.what());
                            return true;
                        } catch (...) {
                            model_.set_max_spec_tokens(0);
                            fail_single_job(job, "solo speculative decode error");
                            return true;
                        }
                        model_.set_max_spec_tokens(0);

                        {
                            std::lock_guard<std::mutex> slk(stats_mtx_);
                            ++stats_.decode_steps;
                            ++stats_.spec_rounds;
                            stats_.decode_tokens += static_cast<uint64_t>(spec_out.size());
                            stats_.spec_tokens += static_cast<uint64_t>(spec_out.size());
                            stats_.spec_drafted += static_cast<uint64_t>(std::max(0, st.mtp_drafted));
                            stats_.spec_accepted += static_cast<uint64_t>(std::max(0, st.mtp_accepted));
                            if (stats_.max_batch_seen < 1) stats_.max_batch_seen = 1;
                        }

                        try {
                            for (size_t j = 0; j < spec_out.size(); ++j) {
                                if (job.phase != ActiveJob::Phase::DECODING || c.finished) break;
                                const int tok = spec_out[j];
                                const bool is_last = (j + 1u == spec_out.size());
                                if (!is_last) {
                                    if (greedy) c.sampler.observe(tok);
                                    c.full_tokens.push_back(tok);
                                }
                                emit_sampled_token(job, c, tok);
                                check_job_complete(job);
                            }
                        } catch (const std::exception& ex) {
                            fail_single_job(job, ex.what());
                        } catch (...) {
                            fail_single_job(job, "token callback error");
                        }
                        return true;
                    }
                }
            }
        }

        // Multi-sequence batched speculative decoding (DFlash 2 for B = 2..max_batch_spec_seqs()).
        if (B >= 2 && B <= model_.max_batch_spec_seqs() && model_.supports_batch_spec() &&
            (!has_external_urgent() || has_interactive_work())) {
            bool any_can_spec = false;
            std::vector<int> max_toks(static_cast<size_t>(B), 1);
            for (int b = 0; b < B; ++b) {
                ActiveJob* jp = batch[static_cast<size_t>(b)].job;
                ChoiceLane* c = batch[static_cast<size_t>(b)].lane;
                int rem = std::min(c->eff_max_tokens - c->gen_count,
                                   model_.info().max_seq_len - model_.seq_position(c->seq));
                if (has_kv_byte_budget()) {
                    const uint64_t used_before = static_cast<uint64_t>(std::max(0, c->gen_count - 1));
                    const uint64_t res_rem = (jp->reserved_gen_tokens > used_before)
                        ? (jp->reserved_gen_tokens - used_before) : 1ull;
                    rem = static_cast<int>(std::min<uint64_t>(
                        static_cast<uint64_t>(std::max(0, rem)), res_rem));
                }
                max_toks[static_cast<size_t>(b)] = std::max(1, rem);
                if (rem >= 2) any_can_spec = true;
            }
            if (any_can_spec) {
                std::vector<Model::SeqId> seqs(static_cast<size_t>(B));
                std::vector<int> anchors(static_cast<size_t>(B));
                std::vector<Sampler*> samplers(static_cast<size_t>(B), nullptr);
                for (int b = 0; b < B; ++b) {
                    ChoiceLane* c = batch[static_cast<size_t>(b)].lane;
                    c->sampler.observe(c->next_tok);
                    c->full_tokens.push_back(c->next_tok);
                    seqs[static_cast<size_t>(b)] = c->seq;
                    anchors[static_cast<size_t>(b)] = c->next_tok;
                    samplers[static_cast<size_t>(b)] = c->sampler.is_greedy() ? nullptr : &c->sampler;
                }
                std::vector<std::vector<int>> spec_out(static_cast<size_t>(B));
                StepStats st{};
                try {
                    model_.forward_batch_spec(seqs.data(), anchors.data(), samplers.data(),
                                              max_toks.data(), B, spec_out.data(), &st);
                } catch (const std::exception& ex) {
                    for (const auto& lr : batch) {
                        if (lr.job->phase != ActiveJob::Phase::DONE) fail_single_job(*lr.job, ex.what());
                    }
                    return true;
                } catch (...) {
                    for (const auto& lr : batch) {
                        if (lr.job->phase != ActiveJob::Phase::DONE) fail_single_job(*lr.job, "batched spec decode error");
                    }
                    return true;
                }

                uint64_t emitted_total = 0;
                for (int b = 0; b < B; ++b) {
                    emitted_total += static_cast<uint64_t>(spec_out[static_cast<size_t>(b)].size());
                }
                {
                    std::lock_guard<std::mutex> slk(stats_mtx_);
                    ++stats_.decode_steps;
                    ++stats_.spec_rounds;
                    stats_.decode_tokens += emitted_total;
                    stats_.spec_tokens += emitted_total;
                    stats_.spec_drafted += static_cast<uint64_t>(std::max(0, st.mtp_drafted));
                    stats_.spec_accepted += static_cast<uint64_t>(std::max(0, st.mtp_accepted));
                    if (B > stats_.max_batch_seen) stats_.max_batch_seen = B;
                }

                for (int b = 0; b < B; ++b) {
                    ActiveJob& job = *batch[static_cast<size_t>(b)].job;
                    ChoiceLane& c = *batch[static_cast<size_t>(b)].lane;
                    if (job.phase != ActiveJob::Phase::DECODING || c.finished) continue;
                    const bool greedy = c.sampler.is_greedy();
                    const auto& toks_b = spec_out[static_cast<size_t>(b)];
                    try {
                        for (size_t j = 0; j < toks_b.size(); ++j) {
                            if (job.phase != ActiveJob::Phase::DECODING || c.finished) break;
                            const int tok = toks_b[j];
                            const bool is_last = (j + 1u == toks_b.size());
                            if (!is_last) {
                                if (greedy) c.sampler.observe(tok);
                                c.full_tokens.push_back(tok);
                            }
                            emit_sampled_token(job, c, tok);
                            check_job_complete(job);
                        }
                    } catch (const std::exception& ex) {
                        fail_single_job(job, ex.what());
                    } catch (...) {
                        fail_single_job(job, "token callback error");
                    }
                }
                return true;
            }
        }

        std::vector<Model::SeqId> seqs(static_cast<size_t>(B));
        std::vector<int> toks(static_cast<size_t>(B));
        std::vector<int> argmax_out(static_cast<size_t>(B), 0);
        bool all_greedy = true;

        for (int b = 0; b < B; ++b) {
            ChoiceLane* c = batch[static_cast<size_t>(b)].lane;
            c->sampler.observe(c->next_tok);
            seqs[static_cast<size_t>(b)] = c->seq;
            toks[static_cast<size_t>(b)] = c->next_tok;
            c->full_tokens.push_back(c->next_tok);
            if (!c->sampler.is_greedy()) all_greedy = false;
        }

        const int V = model_.info().vocab_size;
        StepStats st{};
        const float* logits = nullptr;
        try {
            logits = model_.forward_batch_decode(
                seqs.data(), toks.data(), B, /*want_logits=*/!all_greedy, argmax_out.data(), &st);
        } catch (const std::exception& ex) {
            for (const auto& lr : batch) {
                if (lr.job->phase != ActiveJob::Phase::DONE) fail_single_job(*lr.job, ex.what());
            }
            return true;
        } catch (...) {
            for (const auto& lr : batch) {
                if (lr.job->phase != ActiveJob::Phase::DONE) fail_single_job(*lr.job, "batched decode error");
            }
            return true;
        }

        {
            std::lock_guard<std::mutex> slk(stats_mtx_);
            ++stats_.decode_steps;
            stats_.decode_tokens += static_cast<uint64_t>(B);
            if (B > stats_.max_batch_seen) stats_.max_batch_seen = B;
        }

        // Defect #25: parallelize CPU sampling across non-greedy lanes when B >= 2 on large vocabularies.
        std::vector<int> sampled_toks(static_cast<size_t>(B), 0);
        std::vector<std::string> sample_errs(static_cast<size_t>(B));
        int non_greedy_cnt = 0;
        for (int b = 0; b < B; ++b) {
            if (!batch[static_cast<size_t>(b)].lane->sampler.is_greedy()) ++non_greedy_cnt;
        }
        if (non_greedy_cnt >= 2 && V >= 32768 && logits != nullptr) {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(B));
            struct WorkerJoinGuard {
                std::vector<std::thread>& w;
                ~WorkerJoinGuard() {
                    for (auto& th : w) {
                        if (th.joinable()) th.join();
                    }
                }
            } join_guard{workers};
            for (int b = 0; b < B; ++b) {
                ChoiceLane* cp = batch[static_cast<size_t>(b)].lane;
                if (cp->sampler.is_greedy()) {
                    sampled_toks[static_cast<size_t>(b)] = argmax_out[static_cast<size_t>(b)];
                    continue;
                }
                auto run_sample = [&, b, cp]() {
                    try {
                        sampled_toks[static_cast<size_t>(b)] =
                            cp->sampler.sample(logits + static_cast<size_t>(b) * static_cast<size_t>(V), V);
                    } catch (const std::exception& ex) {
                        sample_errs[static_cast<size_t>(b)] = ex.what();
                    } catch (...) {
                        sample_errs[static_cast<size_t>(b)] = "sampler error";
                    }
                };
                try {
                    workers.emplace_back(run_sample);
                } catch (...) {
                    run_sample();
                }
            }
        } else {
            for (int b = 0; b < B; ++b) {
                ChoiceLane& c = *batch[static_cast<size_t>(b)].lane;
                if (c.sampler.is_greedy()) {
                    sampled_toks[static_cast<size_t>(b)] = argmax_out[static_cast<size_t>(b)];
                } else {
                    try {
                        sampled_toks[static_cast<size_t>(b)] =
                            c.sampler.sample(logits + static_cast<size_t>(b) * static_cast<size_t>(V), V);
                    } catch (const std::exception& ex) {
                        sample_errs[static_cast<size_t>(b)] = ex.what();
                    } catch (...) {
                        sample_errs[static_cast<size_t>(b)] = "sampler error";
                    }
                }
            }
        }

        for (int b = 0; b < B; ++b) {
            ActiveJob& job = *batch[static_cast<size_t>(b)].job;
            ChoiceLane& c = *batch[static_cast<size_t>(b)].lane;
            if (job.phase != ActiveJob::Phase::DECODING) continue;
            if (!sample_errs[static_cast<size_t>(b)].empty()) {
                fail_single_job(job, sample_errs[static_cast<size_t>(b)]);
                continue;
            }
            try {
                emit_sampled_token(job, c, sampled_toks[static_cast<size_t>(b)]);
                check_job_complete(job);
            } catch (const std::exception& ex) {
                fail_single_job(job, ex.what());
            } catch (...) {
                fail_single_job(job, "sampler/callback error");
            }
        }
        return true;
    }

    // Effective SRF-with-aging score (lower runs first). Interactive strictly beats Background until aged >= 32 ticks.
    int64_t prefill_priority_score(JobPriority prio, int remaining_toks, uint64_t arrival_tick) const {
        const uint64_t age = (tick_seq_ >= arrival_tick) ? (tick_seq_ - arrival_tick) : 0ull;
        const int64_t aged_rem = static_cast<int64_t>(remaining_toks) - static_cast<int64_t>(age) * 64;
        const bool bg_penalty = (prio == JobPriority::BACKGROUND && age < 32ull);
        return (bg_penalty ? 1000000000LL : 0LL) + aged_rem;
    }

    // Returns true if `w` shares an uncomputed prefix with an active prefilling job that will snapshot it,
    // so `w` coalesces and waits for that job to snapshot the shared prefix instead of duplicating prefill.
    bool should_coalesce_waiter(const BatchRequestSpec& w) const {
        for (const auto& jp : jobs_) {
            if (jp->phase != ActiveJob::Phase::PREFILLING ||
                jp->spec.cache_prompt == CachePromptMode::NONE) continue;
            const int lcp = common_prefix_len(w.prompt_ids, jp->spec.prompt_ids);
            if (jp->spec.cache_prompt == CachePromptMode::PREFIX_ONLY) {
                const int jcut = static_cast<int>(jp->spec.snapshot_cut_pos);
                if (!jp->cut_snap_saved && jcut >= 32 && lcp >= jcut && jp->prefill_pos < jcut) return true;
                continue;
            }
            if (lcp >= 64 && lcp > jp->prefill_pos) return true;
        }
        return false;
    }

    ActiveJob* find_or_admit_prefill_job() {
        // 1. Clean out cancelled/empty waiting jobs first.
        for (size_t i = 0; i < waiting_.size();) {
            bool is_canc = false;
            bool canc_threw = false;
            std::string canc_err;
            try {
                is_canc = job_cancelled(waiting_[i].spec);
            } catch (const std::exception& ex) {
                canc_threw = true;
                canc_err = ex.what();
            } catch (...) {
                canc_threw = true;
                canc_err = "cancel check error";
            }
            if (canc_threw) {
                WaitingEntry bad = std::move(waiting_[i]);
                waiting_.erase(waiting_.begin() + static_cast<ptrdiff_t>(i));
                if (bad.spec.on_request_done) {
                    try { bad.spec.on_request_done(false, canc_err); } catch (...) {}
                }
                release_urgent_ticket();
                std::lock_guard<std::mutex> slk(stats_mtx_);
                ++stats_.requests_failed;
                ++stats_.isolated_job_failures;
            } else if (is_canc) {
                WaitingEntry dropped = std::move(waiting_[i]);
                waiting_.erase(waiting_.begin() + static_cast<ptrdiff_t>(i));
                if (dropped.spec.on_request_done) {
                    try {
                        dropped.spec.on_request_done(false, stopping_flag_.load(std::memory_order_acquire)
                                                                ? "Server shutting down" : "request cancelled");
                    } catch (...) {}
                }
                release_urgent_ticket();
                std::lock_guard<std::mutex> slk(stats_mtx_);
                ++stats_.requests_cancelled;
            } else if (waiting_[i].spec.prompt_ids.empty()) {
                WaitingEntry bad = std::move(waiting_[i]);
                waiting_.erase(waiting_.begin() + static_cast<ptrdiff_t>(i));
                if (bad.spec.on_request_done) {
                    try { bad.spec.on_request_done(false, "empty prompt"); } catch (...) {}
                }
                release_urgent_ticket();
                std::lock_guard<std::mutex> slk(stats_mtx_);
                ++stats_.requests_failed;
            } else {
                ++i;
            }
        }

        // 2. Find best active PREFILLING job (cleaning cancelled ones).
        ActiveJob* best_active = nullptr;
        int64_t best_active_score = std::numeric_limits<int64_t>::max();
        for (auto& jp : jobs_) {
            if (jp->phase != ActiveJob::Phase::PREFILLING) continue;
            bool is_canc = false;
            try {
                is_canc = job_cancelled(jp->spec);
            } catch (const std::exception& ex) {
                fail_single_job(*jp, ex.what());
                continue;
            } catch (...) {
                fail_single_job(*jp, "cancel check error");
                continue;
            }
            if (is_canc) {
                cancel_active_job(*jp, stopping_flag_.load(std::memory_order_acquire)
                                           ? "Server shutting down" : "request cancelled");
                continue;
            }
            const int rem = std::max(0, static_cast<int>(jp->spec.prompt_ids.size()) - jp->prefill_pos);
            const int64_t sc = prefill_priority_score(jp->spec.priority, rem, jp->arrival_tick);
            if (sc < best_active_score) {
                best_active_score = sc;
                best_active = jp.get();
            }
        }

        // 3. Scan waiting_ for the best eligible job whose slots and byte budget fit (avoids HOL starvation).
        int best_wait_idx = -1;
        int64_t best_wait_score = std::numeric_limits<int64_t>::max();
        uint64_t best_wait_bytes = 0;
        bool any_budget_deferred = false;
        bool shed_attempted = false;
        const int cur_used = used_slots();
        for (size_t i = 0; i < waiting_.size(); ) {
            const auto& w = waiting_[i];
            const int need_n = std::clamp(w.spec.n, 1, max_slots_);
            if (cur_used + need_n > max_slots_) {
                ++i;
                continue;
            }
            if (should_coalesce_waiter(w.spec)) {
                ++i;
                continue;
            }
            uint64_t req_bytes = estimate_job_reservation_bytes(w.spec);
            uint64_t eff_cap = ledger_.effective_budget();
            if (eff_cap > 0 && req_bytes > 0) {
                uint64_t reserved = ledger_.reserved_bytes();
                uint64_t avail = (eff_cap > reserved) ? (eff_cap - reserved) : 0ull;
                if (req_bytes > avail) {
                    if (jobs_.empty() && !shed_attempted) {
                        shed_attempted = true;
                        try { (void)model_.service_memory_pressure(MemoryPressureLevel::WARN); } catch (...) {}
                        eff_cap = ledger_.effective_budget();
                        reserved = ledger_.reserved_bytes();
                        avail = (eff_cap > reserved) ? (eff_cap - reserved) : 0ull;
                        req_bytes = estimate_job_reservation_bytes(w.spec);
                    }
                    if (jobs_.empty() && eff_cap > 0 && req_bytes > eff_cap) {
                        // Even on an empty scheduler after shedding pressure, this job cannot fit in the byte budget.
                        WaitingEntry oversized = std::move(waiting_[i]);
                        waiting_.erase(waiting_.begin() + static_cast<ptrdiff_t>(i));
                        if (oversized.spec.on_request_done) {
                            try {
                                oversized.spec.on_request_done(
                                    false, "Request exceeds available KV/state byte budget");
                            } catch (...) {}
                        }
                        release_urgent_ticket();
                        std::lock_guard<std::mutex> slk(stats_mtx_);
                        ++stats_.requests_failed;
                        ++stats_.budget_deferrals;
                        continue;
                    }
                    any_budget_deferred = true;
                    ++i;
                    continue;
                }
            }
            const int64_t sc = prefill_priority_score(
                w.spec.priority, static_cast<int>(w.spec.prompt_ids.size()), w.arrival_tick);
            if (sc < best_wait_score) {
                best_wait_score = sc;
                best_wait_idx = static_cast<int>(i);
                best_wait_bytes = req_bytes;
            }
            ++i;
        }
        if (any_budget_deferred) {
            std::lock_guard<std::mutex> slk(stats_mtx_);
            ++stats_.budget_deferrals;
        }

        // Admit the best waiting job if no active prefill exists OR if SRF/priority selects it to preempt at chunk boundary.
        if (best_wait_idx >= 0 && (best_active == nullptr || best_wait_score < best_active_score)) {
            const uint64_t next_jid = ++next_job_id_;
            const uint64_t req_bytes = best_wait_bytes;
            bool budget_ok = (req_bytes == 0) || ledger_.try_reserve(next_jid, req_bytes);
            if (!budget_ok && jobs_.empty() && !shed_attempted) {
                try { (void)model_.service_memory_pressure(MemoryPressureLevel::WARN); } catch (...) {}
                budget_ok = ledger_.try_reserve(next_jid, req_bytes);
            }
            if (!budget_ok) {
                std::lock_guard<std::mutex> slk(stats_mtx_);
                ++stats_.budget_deferrals;
            } else {
                Model::SeqId root = model_.alloc_seq();
                if (root != Model::kInvalidSeq) {
                    if (best_active != nullptr) {
                        std::lock_guard<std::mutex> slk(stats_mtx_);
                        ++stats_.srf_preemptions;
                    }
                    WaitingEntry chosen = std::move(waiting_[static_cast<size_t>(best_wait_idx)]);
                    waiting_.erase(waiting_.begin() + best_wait_idx);

                    auto job = std::make_unique<ActiveJob>();
                    job->spec = std::move(chosen.spec);
                    job->arrival_tick = chosen.arrival_tick;
                    job->job_id = next_jid;
                    job->reserved_gen_tokens = initial_gen_headroom_tokens(job->spec);
                    job->spec.n = std::clamp(job->spec.n, 1, max_slots_);
                    job->root_seq = root;
                    job->slots_reserved = job->spec.n;
                    job->phase = ActiveJob::Phase::PREFILLING;

                    // Filter <64, sort & deduplicate request-derived cache breakpoints only (Defect #61: zero traffic-derived cuts).
                    auto& bps = job->spec.cache_breakpoints;
                    bps.erase(std::remove_if(bps.begin(), bps.end(), [](size_t bp) { return bp < 64u; }), bps.end());
                    std::sort(bps.begin(), bps.end());
                    bps.erase(std::unique(bps.begin(), bps.end()), bps.end());

                    try {
                        int matched = model_.attach_cached_prefix(root, job->spec.prompt_ids, /*allow_exact=*/false);
                        // Defect #18: allow batched traffic to hit the disk prefix cache on RAM miss/partial hit.
                        if (job->spec.try_disk_restore) {
                            const int disk_m = job->spec.try_disk_restore(root, job->spec.prompt_ids, matched);
                            if (disk_m > matched) {
                                std::lock_guard<std::mutex> slk(stats_mtx_);
                                ++stats_.disk_prefix_hits;
                            }
                            if (disk_m >= 0) {
                                matched = disk_m;
                            }
                        }
                        job->cached_tokens = matched;
                        job->max_cache_created_pos = matched;
                        job->prefill_pos = matched;
                        while (job->next_bp_idx < bps.size() && static_cast<int>(bps[job->next_bp_idx]) <= matched) {
                            ++job->next_bp_idx;
                        }
                        if (matched > 0) {
                            std::lock_guard<std::mutex> slk(stats_mtx_);
                            stats_.prefix_tokens_reused += static_cast<uint64_t>(matched);
                        }
                    } catch (const std::exception& ex) {
                        fail_single_job(*job, ex.what());
                        return best_active;
                    } catch (...) {
                        fail_single_job(*job, "prefix attach error");
                        return best_active;
                    }

                    ActiveJob* ptr = job.get();
                    jobs_.push_back(std::move(job));
                    return ptr;
                } else {
                    ledger_.release_reservation(next_jid);
                }
            }
        }
        return best_active;
    }

    bool run_prefill_step() {
        ActiveJob* job = find_or_admit_prefill_job();
        if (!job) return false;
        bool is_canc = false;
        try {
            is_canc = job_cancelled(job->spec);
        } catch (const std::exception& ex) {
            fail_single_job(*job, ex.what());
            return true;
        } catch (...) {
            fail_single_job(*job, "cancel check error");
            return true;
        }
        if (is_canc) {
            cancel_active_job(*job, stopping_flag_.load(std::memory_order_acquire)
                                        ? "Server shutting down" : "request cancelled");
            return true;
        }

        const auto& prompt = job->spec.prompt_ids;
        const int prompt_len = static_cast<int>(prompt.size());
        const int chunk_cap = std::max(1, job->spec.prefill_chunk_tokens);
        int cur = job->prefill_pos;

        // Request-derived chunk cuts ONLY (Defect #61): fixed grid `chunk_cap`, `snapshot_cut_pos`,
        // and explicit `cache_breakpoints`. Never influenced by other requests' prompts!
        int target = std::min(prompt_len, cur + chunk_cap);
        const bool cache_full = (job->spec.cache_prompt == CachePromptMode::FULL);
        const bool cache_any  = (job->spec.cache_prompt != CachePromptMode::NONE);
        const int cut = static_cast<int>(job->spec.snapshot_cut_pos);
        if (cache_any && !job->cut_snap_saved && cut >= 32 && cut < prompt_len && cur < cut && target > cut) {
            target = cut;
        }
        while (job->next_bp_idx < job->spec.cache_breakpoints.size() &&
               (job->spec.cache_breakpoints[job->next_bp_idx] < 64u ||
                static_cast<int>(job->spec.cache_breakpoints[job->next_bp_idx]) <= cur)) {
            ++job->next_bp_idx;
        }
        int next_bp = -1;
        if (cache_full && job->next_bp_idx < job->spec.cache_breakpoints.size()) {
            const int bp = static_cast<int>(job->spec.cache_breakpoints[job->next_bp_idx]);
            if (bp >= 64 && bp < prompt_len && cur < bp && target > bp) {
                target = bp;
                next_bp = bp;
            } else if (bp == target && bp < prompt_len) {
                next_bp = bp;
            }
        }

        const bool reaching_end = (target == prompt_len);
        const float* logits = nullptr;
        int argmax_tok = 0;

        try {
            if (cache_full && reaching_end && !job->n_minus_1_saved &&
                (prompt_len - cur) >= 1024 && prompt_len >= 1024 && (prompt_len - 1) > cur) {
                const int n_pre = (prompt_len - 1) - cur;
                (void)model_.prefill_seq_chunk(job->root_seq, prompt.data() + cur, n_pre, /*compute_logits=*/false);
                cur = prompt_len - 1;
                std::vector<int> pre_toks(prompt.begin(), prompt.end() - 1);
                try {
                    job->n_minus_1_saved = model_.save_seq_ram_snapshot(job->root_seq, pre_toks, /*pin_priority=*/1);
                } catch (...) {
                    job->n_minus_1_saved = false;
                }

                logits = model_.prefill_seq_chunk(job->root_seq, &prompt.back(), 1,
                                                  /*compute_logits=*/true, &argmax_tok);
                cur = prompt_len;
            } else {
                const int n_tok = target - cur;
                logits = model_.prefill_seq_chunk(job->root_seq, prompt.data() + cur, n_tok,
                                                  /*compute_logits=*/reaching_end,
                                                  reaching_end ? &argmax_tok : nullptr);
                cur = target;
            }
        } catch (const std::exception& ex) {
            fail_single_job(*job, ex.what());
            return true;
        } catch (...) {
            fail_single_job(*job, "prefill chunk error");
            return true;
        }

        job->prefill_pos = cur;
        {
            std::lock_guard<std::mutex> slk(stats_mtx_);
            ++stats_.prefill_chunks;
        }

        // Save snapshots at request-derived system cut, cache breakpoints, and fixed grid boundaries (Defect #26 & #61).
        // Optional RAM snapshot calls are fault-isolated, and max_cache_created_pos is updated ONLY when
        // an explicit cache_control breakpoint was requested AND save_seq_ram_snapshot returned true.
        bool cut_saved = false;
        if (cache_any && !job->cut_snap_saved && cut >= 32 && cut > job->cached_tokens && cur == cut) {
            const int cut_prio = (job->spec.cache_prompt == CachePromptMode::PREFIX_ONLY) ? 1 : 2;
            std::vector<int> cut_toks(prompt.begin(), prompt.begin() + cur);
            try {
                cut_saved = model_.save_seq_ram_snapshot(job->root_seq, cut_toks, cut_prio);
            } catch (...) {
                cut_saved = false;
            }
            job->cut_snap_saved = true;
        }
        if (cache_full && next_bp >= 64 && cur == next_bp) {
            bool bp_saved = (cur == cut) && cut_saved;
            if (!bp_saved) {
                std::vector<int> bp_toks(prompt.begin(), prompt.begin() + cur);
                try {
                    bp_saved = model_.save_seq_ram_snapshot(job->root_seq, bp_toks, /*pin_priority=*/2);
                } catch (...) {
                    bp_saved = false;
                }
            }
            if (bp_saved) {
                job->max_cache_created_pos = std::max(job->max_cache_created_pos, cur);
            }
            ++job->next_bp_idx;
        }
        // Fixed-grid snapshot (request/grid-derived only, never traffic-derived): enables COW reuse at grid points.
        if (cache_full && cur >= 64 && cur < prompt_len && (cur % chunk_cap) == 0 && cur != cut && cur != next_bp) {
            std::vector<int> grid_toks(prompt.begin(), prompt.begin() + cur);
            bool grid_saved = false;
            try {
                grid_saved = model_.save_seq_ram_snapshot(job->root_seq, grid_toks, /*pin_priority=*/2);
            } catch (...) {
                grid_saved = false;
            }
            if (grid_saved) {
                std::lock_guard<std::mutex> slk(stats_mtx_);
                ++stats_.auto_prefix_pins;
            }
        }

        if (cur < prompt_len) {
            return true; // More prefill chunks remain; yield to decode / SRF next tick!
        }

        // Prefill finished! Save prompt snapshot if N-1 wasn't saved and prompt >= 32.
        bool end_snap_saved = job->n_minus_1_saved;
        if (cache_full && !job->n_minus_1_saved && prompt_len >= 32) {
            try {
                end_snap_saved = model_.save_seq_ram_snapshot(job->root_seq, prompt, /*pin_priority=*/1);
            } catch (...) {
                end_snap_saved = false;
            }
        }
        // Only credit an explicit cache_control breakpoint that landed at prompt_len when the snapshot succeeded.
        if (end_snap_saved) {
            const int saved_pos = job->n_minus_1_saved ? (prompt_len - 1) : prompt_len;
            for (size_t bp : job->spec.cache_breakpoints) {
                if (static_cast<int>(bp) == prompt_len) {
                    job->max_cache_created_pos = std::max(job->max_cache_created_pos, saved_pos);
                }
            }
        }

        try {
            if (job->spec.on_cache_created) {
                job->spec.on_cache_created(job->max_cache_created_pos);
            }
            if (job->spec.on_prefill_done) {
                job->spec.on_prefill_done(job->cached_tokens);
            }

            const int remaining_ctx = std::max(0, model_.info().max_seq_len - model_.seq_position(job->root_seq));
            const int eff_max = std::min(std::max(0, job->spec.max_tokens), remaining_ctx);
            const int n_choices = job->spec.n;
            const int V = model_.info().vocab_size;

            job->choices.reserve(static_cast<size_t>(n_choices));
            const Model::SeqId root_seq = job->root_seq;

            for (int k = 0; k < n_choices; ++k) {
                SamplerConfig sc = job->spec.sampler_cfg;
                if (n_choices > 1) sc.seed += static_cast<uint64_t>(k);
                job->choices.emplace_back(sc);
                ChoiceLane& c = job->choices.back();
                c.choice_idx = k;
                c.eff_max_tokens = eff_max;
                c.full_tokens = prompt;
                for (int tid : prompt) c.sampler.observe(tid);

                if (k == 0) {
                    c.seq = root_seq;
                    job->root_seq = Model::kInvalidSeq;
                } else if (eff_max > 0) {
                    c.seq = model_.fork_seq(root_seq);
                    if (c.seq != Model::kInvalidSeq) {
                        std::lock_guard<std::mutex> slk(stats_mtx_);
                        ++stats_.cow_forks;
                    }
                }
            }

            for (int k = 0; k < n_choices; ++k) {
                ChoiceLane& c = job->choices[static_cast<size_t>(k)];
                if (eff_max <= 0 || c.seq == Model::kInvalidSeq) {
                    finish_choice(*job, c, "length", /*allow_end_snapshot=*/false);
                } else {
                    c.active = true;
                    const int first_tok = c.sampler.is_greedy() ? argmax_tok : c.sampler.sample(logits, V);
                    emit_sampled_token(*job, c, first_tok);
                }
            }

            job->phase = ActiveJob::Phase::DECODING;
            check_job_complete(*job);
        } catch (const std::exception& ex) {
            fail_single_job(*job, ex.what());
        } catch (...) {
            fail_single_job(*job, "prefill completion error");
        }
        return true;
    }

    void cleanup_finished_jobs() {
        jobs_.erase(
            std::remove_if(jobs_.begin(), jobs_.end(),
                           [](const std::unique_ptr<ActiveJob>& j) {
                               return j->phase == ActiveJob::Phase::DONE;
                           }),
            jobs_.end());
    }

    static constexpr uint64_t kDefaultOmittedMaxTokensHeadroom = 4096ull;
    static constexpr uint64_t kHeadroomGrowStepTokens = 1024ull;

    bool has_kv_byte_budget() const noexcept {
        return ledger_.effective_budget() > 0 &&
               (model_.kv_bytes_per_token() > 0 || model_.state_slot_bytes() > 0);
    }

    uint64_t compute_reservation_bytes(const BatchRequestSpec& spec, uint64_t gen_headroom_toks) const noexcept {
        if (ledger_.effective_budget() == 0) return 0;
        const uint64_t kv_bpt = model_.kv_bytes_per_token();
        const uint64_t slot_b = model_.state_slot_bytes();
        if (kv_bpt == 0 && slot_b == 0) return 0;
        const uint64_t ctx_lim = static_cast<uint64_t>(std::max(1, model_.info().max_seq_len));
        const uint64_t p_len = static_cast<uint64_t>(spec.prompt_ids.size());
        const uint64_t clamped_p = std::min(ctx_lim, p_len);
        const uint64_t gen_toks = std::min(ctx_lim - clamped_p, gen_headroom_toks);
        const uint64_t total_toks = clamped_p + gen_toks;
        const uint64_t n_choices = static_cast<uint64_t>(std::clamp(spec.n, 1, max_slots_));
        const uint64_t kv_bytes = (total_toks + (n_choices - 1ull) * gen_toks) * kv_bpt;
        return n_choices * slot_b + kv_bytes;
    }

    uint64_t initial_gen_headroom_tokens(const BatchRequestSpec& spec) const noexcept {
        const uint64_t ctx_lim = static_cast<uint64_t>(std::max(1, model_.info().max_seq_len));
        const uint64_t max_tok = static_cast<uint64_t>(std::max(0, spec.max_tokens));
        const uint64_t p_len = static_cast<uint64_t>(spec.prompt_ids.size());
        const uint64_t clamped_p = std::min(ctx_lim, p_len);
        uint64_t gen_toks = std::min(ctx_lim - clamped_p, max_tok);
        if (!spec.max_tokens_explicit || max_tok >= ctx_lim) {
            gen_toks = std::min(gen_toks, kDefaultOmittedMaxTokensHeadroom);
        }
        return gen_toks;
    }

    uint64_t estimate_job_reservation_bytes(const BatchRequestSpec& spec) const noexcept {
        return compute_reservation_bytes(spec, initial_gen_headroom_tokens(spec));
    }

    bool try_grow_job_reservation(ActiveJob& job, uint64_t needed_gen_toks) {
        if (!has_kv_byte_budget() || job.job_id == 0) return true;
        if (needed_gen_toks <= job.reserved_gen_tokens) return true;

        const uint64_t ctx_lim = static_cast<uint64_t>(std::max(1, model_.info().max_seq_len));
        const uint64_t max_tok = static_cast<uint64_t>(std::max(0, job.spec.max_tokens));
        const uint64_t p_len = static_cast<uint64_t>(job.spec.prompt_ids.size());
        const uint64_t clamped_p = std::min(ctx_lim, p_len);
        const uint64_t max_gen = std::min(ctx_lim - clamped_p, max_tok);
        if (needed_gen_toks > max_gen) return false;

        const uint64_t targets[3] = {
            std::min(max_gen, std::max(needed_gen_toks, job.reserved_gen_tokens + kHeadroomGrowStepTokens)),
            std::min(max_gen, std::max(needed_gen_toks, job.reserved_gen_tokens + 64ull)),
            needed_gen_toks,
        };
        for (uint64_t tgt : targets) {
            const uint64_t req_bytes = compute_reservation_bytes(job.spec, tgt);
            if (req_bytes == 0 || ledger_.try_reserve(job.job_id, req_bytes)) {
                job.reserved_gen_tokens = tgt;
                return true;
            }
        }
        try { (void)model_.service_memory_pressure(MemoryPressureLevel::WARN); } catch (...) {}
        const uint64_t min_bytes = compute_reservation_bytes(job.spec, needed_gen_toks);
        if (min_bytes == 0 || ledger_.try_reserve(job.job_id, min_bytes)) {
            job.reserved_gen_tokens = needed_gen_toks;
            return true;
        }
        return false;
    }

    void service_pending_pressure() {
        const uint8_t raw = pending_pressure_.exchange(0u, std::memory_order_acq_rel);
        if (raw == 0u) return;
        const auto lvl = static_cast<MemoryPressureLevel>(raw);
        std::unique_lock<std::mutex> infer_lk;
        if (infer_mtx_) infer_lk = std::unique_lock<std::mutex>(*infer_mtx_);
        try {
            (void)model_.service_memory_pressure(lvl);
        } catch (...) {}
        std::lock_guard<std::mutex> slk(stats_mtx_);
        ++stats_.pressure_sheds;
    }

    void run_loop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(queue_mtx_);
                if (pending_.empty() && waiting_.empty() && jobs_.empty() &&
                    pending_pressure_.load(std::memory_order_acquire) == 0u) {
                    if (stopping_) break;
                    queue_cv_.wait(lk, [&]() {
                        return stopping_ || !pending_.empty() ||
                               pending_pressure_.load(std::memory_order_acquire) != 0u;
                    });
                    if (stopping_ && pending_.empty() && waiting_.empty() && jobs_.empty()) break;
                }
                stopping_flag_.store(stopping_, std::memory_order_release);
            }
            service_pending_pressure();

            if (stopping_flag_.load(std::memory_order_acquire)) {
                drain_pending_queue();
                {
                    std::unique_lock<std::mutex> infer_lk;
                    if (infer_mtx_) infer_lk = std::unique_lock<std::mutex>(*infer_mtx_);
                    for (auto& jp : jobs_) {
                        cancel_active_job(*jp, "Server shutting down");
                    }
                    jobs_.clear();
                }
                while (!waiting_.empty()) {
                    WaitingEntry ent = std::move(waiting_.front());
                    waiting_.pop_front();
                    if (ent.spec.on_request_done) {
                        try { ent.spec.on_request_done(false, "Server shutting down"); } catch (...) {}
                    }
                    release_urgent_ticket();
                    std::lock_guard<std::mutex> slk(stats_mtx_);
                    ++stats_.requests_cancelled;
                }
                break;
            }

            if (has_external_urgent() && !has_interactive_work()) {
                // Let a blocked interactive run_locked() or vision ingest thread acquire infer_mtx_ first.
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            bool did_work = false;
            try {
                (void)step_internal(&did_work);
            } catch (...) {
                // Keep engine thread alive; job-level faults are isolated inside step_internal().
            }
            if (!did_work && jobs_.empty() && !waiting_.empty()) {
                // All remaining waiting jobs are legitimately deferred while no job is running;
                // wait briefly on queue_cv_ instead of spinning at 100% CPU.
                std::unique_lock<std::mutex> lk(queue_mtx_);
                if (!stopping_ && pending_.empty() &&
                    pending_pressure_.load(std::memory_order_acquire) == 0u) {
                    queue_cv_.wait_for(lk, std::chrono::milliseconds(10), [&]() {
                        return stopping_ || !pending_.empty() ||
                               pending_pressure_.load(std::memory_order_acquire) != 0u;
                    });
                }
            }
        }
    }

    Model& model_;
    std::mutex* infer_mtx_ = nullptr;
    std::atomic<int>* urgent_counter_ = nullptr;
    std::atomic<int64_t>* last_req_end_ns_ = nullptr;
    int max_slots_ = 1;
    StateByteLedger ledger_;
    uint64_t wake_hook_id_ = 0;
    std::atomic<uint8_t> pending_pressure_{0u};
    uint64_t next_job_id_ = 0;

    mutable std::mutex queue_mtx_;
    std::condition_variable queue_cv_;
    std::deque<BatchRequestSpec> pending_;
    bool running_ = false;
    bool stopping_ = false;
    std::atomic<bool> stopping_flag_{false};
    std::atomic<int> inflight_jobs_{0};
    std::atomic<int> pending_count_{0};
    std::thread worker_;

    // Engine-thread-only state (or single-thread state when calling step() directly).
    uint64_t tick_seq_ = 0;
    std::deque<WaitingEntry> waiting_;
    std::vector<std::unique_ptr<ActiveJob>> jobs_;

    mutable std::mutex stats_mtx_;
    BatchSchedulerStats stats_;
};

} // namespace mi
