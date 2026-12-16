// CLI evaluation & benchmarking commands: verify, eval-ppl, bench (100% pure C++20).

#include "cli.hpp"
#include "prefix_cache.hpp"
#include "../core/options.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mi {

// mometal verify: one forward pass over the given token IDs; prints the top logits as JSON.
int Cli::verify() {
    const ModelInfo& info = model->info();
    {
        ScopedAutoreleasePool arp;
        std::vector<int> ids = parse_csv_ints(tokens_csv);
        if (ids.empty() && !tokens_file.empty()) {
            std::ifstream tf(tokens_file);
            if (!tf) throw std::runtime_error("Cannot open --tokens-file: " + tokens_file);
            std::string all((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            ids = parse_csv_ints(all);
        }
        if (ids.empty()) {
            std::fprintf(stderr, "Error: --tokens 1,2,3 or --tokens-file <path> required for verify\n");
            return 1;
        }
        if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
            std::fprintf(stderr, "Error: token count %zu exceeds --max-seq %d\n",
                         ids.size(), info.max_seq_len);
            return 1;
        }
        for (int id : ids) {
            if (id < 0 || id >= info.vocab_size) {
                std::fprintf(stderr, "Error: token ID %d out of range [0, %d)\n", id, info.vocab_size);
                return 1;
            }
        }
        StepStats st{};
        int gpu_argmax = -1;
        const float* logits = model->forward(ids.data(), static_cast<int>(ids.size()), &gpu_argmax, &st);
        int V = info.vocab_size;

        for (int i = 0; i < V; ++i) {
            if (!std::isfinite(logits[i])) {
                std::fprintf(stderr, "Error: verify: non-finite logit (NaN/Inf) at vocab index %d\n", i);
                return 1;
            }
        }

        if (!save_ref_path.empty()) {
            std::ofstream ofs(save_ref_path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Cannot open --save-ref: " + save_ref_path);
            ofs.write(reinterpret_cast<const char*>(logits), static_cast<std::streamsize>(V) * sizeof(float));
            if (!ofs) throw std::runtime_error("Failed writing --save-ref: " + save_ref_path);
        }

        std::vector<std::pair<float, int>> top;
        top.reserve(V);
        for (int i = 0; i < V; ++i) top.emplace_back(logits[i], i);
        int k = std::min(top_verify, V);
        std::partial_sort(top.begin(), top.begin() + k, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        const double gpu_ms = std::isfinite(st.gpu_ms) ? st.gpu_ms : 0.0;
        std::printf("{\"arch\":\"%s\",\"gpu_ms\":%.3f,\"gpu_argmax\":%d,\"top\":[",
                    info.arch.c_str(), gpu_ms, gpu_argmax);
        for (int i = 0; i < k; ++i) {
            if (i) std::printf(",");
            std::printf("[%d,%.6f]", top[i].second, top[i].first);
        }
        std::printf("]}\n");
        return 0;
    }
}

// mometal eval-ppl: perplexity over tokenized passages, optionally against saved reference distributions.
int Cli::eval_ppl() {
    const ModelInfo& info = model->info();
    {
        ScopedAutoreleasePool arp;
        if (tokens_file.empty()) {
            std::fprintf(stderr, "Error: --tokens-file <path> required for eval-ppl\n");
            return 1;
        }
        if (eval_compare_ane && (!save_ref_path.empty() || !eval_ref_path.empty())) {
            std::fprintf(stderr, "Error: --compare-ane cannot be combined with --save-ref or --eval-ref\n");
            return 1;
        }
        if (!save_ref_path.empty() && !eval_ref_path.empty()) {
            namespace fs = std::filesystem;
            std::error_code ec1, ec2;
            const fs::path p_save = fs::weakly_canonical(save_ref_path, ec1);
            const fs::path p_eval = fs::weakly_canonical(eval_ref_path, ec2);
            const bool same_path = (!ec1 && !ec2 && p_save == p_eval) || (save_ref_path == eval_ref_path);
            if (same_path) {
                std::fprintf(stderr, "Error: --save-ref and --eval-ref must not refer to the same path: %s\n",
                             save_ref_path.c_str());
                return 1;
            }
        }
        std::ifstream tf(tokens_file);
        if (!tf) throw std::runtime_error("Cannot open tokens file: " + tokens_file);
        std::vector<std::vector<int>> passages;
        std::string line;
        while (std::getline(tf, line)) {
            auto ids = parse_csv_ints(line);
            for (int id : ids) {
                if (id < 0 || id >= info.vocab_size) {
                    throw std::runtime_error("Token ID " + std::to_string(id) +
                                             " out of range [0, " + std::to_string(info.vocab_size) + ") in " + tokens_file);
                }
            }
            if (static_cast<int64_t>(ids.size()) > static_cast<int64_t>(eval_prefix_len) + 1) {
                if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
                    std::fprintf(stderr, "Error: passage length %zu exceeds --max-seq %d in %s\n",
                                 ids.size(), info.max_seq_len, tokens_file.c_str());
                    return 1;
                }
                passages.push_back(std::move(ids));
            }
        }
        if (eval_compare_ane && !model->has_ane()) {
            std::printf("{\"valid\":false,\"invalid_reason\":\"model_has_no_ane_packs\",\"arch\":\"%s\",\"ane_offload_calls\":0}\n",
                        info.arch.c_str());
            return 1;
        }
        if (passages.empty()) {
            std::fprintf(stderr, "Error: no passages longer than --prefix-len (%d) + 1 in %s\n",
                         eval_prefix_len, tokens_file.c_str());
            return 1;
        }

        const int V = info.vocab_size;
        const auto ch_opt = options::get_int(options::OptionId::EvalChunk);
        const size_t chunk = ch_opt.has_value() ? static_cast<size_t>(std::max(1, *ch_opt)) : 1u;
        auto prefill_prefix = [&](const std::vector<int>& ids) -> const float* {
            const float* lg = nullptr;
            if (eval_prefix_chunk > 0 && eval_prefix_chunk < eval_prefix_len) {
                for (int off = 0; off < eval_prefix_len; off += eval_prefix_chunk) {
                    const int n = std::min(eval_prefix_chunk, eval_prefix_len - off);
                    lg = model->forward(ids.data() + off, n);
                }
            } else {
                lg = model->forward(ids.data(), eval_prefix_len);
            }
            return lg;
        };

        // Mode 1 (M0 Item 8): in-process full-vocabulary KL comparing ANE-off (reference) vs ANE-on (candidate)
        // on the exact same loaded two-copy model, asserting ane_offload_calls > 0.
        if (eval_compare_ane) {
            auto t0 = std::chrono::steady_clock::now();
            double total_nll_ref = 0.0, total_nll_cand = 0.0, total_kl = 0.0;
            double max_kl = 0.0, max_abs_diff = 0.0;
            std::vector<double> kl_vals;
            int64_t total_scored = 0, top1_match = 0;
            uint64_t total_ref_ane_calls = 0, total_cand_ane_calls = 0, total_cand_ane_tokens = 0;

            std::vector<float> ref_logits_buf;
            std::vector<int> step_targets;

            for (size_t pi = 0; pi < passages.size(); ++pi) {
                ScopedAutoreleasePool arp_pass;
                const auto& ids = passages[pi];
                step_targets.clear();
                step_targets.push_back(ids[static_cast<size_t>(eval_prefix_len)]);
                for (size_t pos = static_cast<size_t>(eval_prefix_len); pos + chunk < ids.size(); pos += chunk) {
                    if (eval_score_tokens > 0 && static_cast<int>(step_targets.size()) >= eval_score_tokens) break;
                    step_targets.push_back(ids[pos + chunk]);
                }
                const size_t n_steps = step_targets.size();
                ref_logits_buf.resize(n_steps * static_cast<size_t>(V));

                // Pass A: GPU-only reference (ANE disabled in-process)
                model->reset();
                model->set_ane_enabled(false);
                model->reset_ane_offload_counters();
                {
                    const float* lg = prefill_prefix(ids);
                    std::memcpy(ref_logits_buf.data(), lg, static_cast<size_t>(V) * sizeof(float));
                    size_t si = 1;
                    for (size_t pos = static_cast<size_t>(eval_prefix_len); si < n_steps && pos + chunk < ids.size(); pos += chunk, ++si) {
                        lg = model->forward(ids.data() + pos, static_cast<int>(chunk));
                        std::memcpy(ref_logits_buf.data() + si * static_cast<size_t>(V), lg, static_cast<size_t>(V) * sizeof(float));
                    }
                }
                total_ref_ane_calls += model->ane_offload_calls();

                // Pass B: ANE-enabled candidate on the exact same passages
                model->reset();
                model->set_ane_enabled(true);
                model->reset_ane_offload_counters();
                double pass_kl = 0.0;
                int64_t pass_top1 = 0;
                auto compare_step = [&](size_t si, const float* cand_lg) {
                    const float* ref_lg = ref_logits_buf.data() + si * static_cast<size_t>(V);
                    const int tgt = step_targets[si];
                    const FullVocabKlResult r = compute_full_vocab_kl_f32(ref_lg, cand_lg, V);
                    total_nll_ref += r.lse_ref - static_cast<double>(ref_lg[tgt]);
                    total_nll_cand += r.lse_cand - static_cast<double>(cand_lg[tgt]);
                    total_kl += r.kl;
                    pass_kl += r.kl;
                    if (r.kl > max_kl) max_kl = r.kl;
                    if (r.max_abs_logit_diff > max_abs_diff) max_abs_diff = r.max_abs_logit_diff;
                    if (r.argmax_ref == r.argmax_cand) { ++top1_match; ++pass_top1; }
                    kl_vals.push_back(r.kl);
                    ++total_scored;
                };
                {
                    const float* lg = prefill_prefix(ids);
                    compare_step(0, lg);
                    size_t si = 1;
                    for (size_t pos = static_cast<size_t>(eval_prefix_len); si < n_steps && pos + chunk < ids.size(); pos += chunk, ++si) {
                        lg = model->forward(ids.data() + pos, static_cast<int>(chunk));
                        compare_step(si, lg);
                    }
                }
                const uint64_t p_calls = model->ane_offload_calls();
                const uint64_t p_toks = model->ane_offload_tokens();
                total_cand_ane_calls += p_calls;
                total_cand_ane_tokens += p_toks;
                std::fprintf(stderr,
                             "[eval-ppl --compare-ane] passage %zu/%zu (%zu scored) | mean_kl=%.4e | top1=%.2f%% | ane_calls=%llu\n",
                             pi + 1, passages.size(), n_steps, pass_kl / std::max<size_t>(1, n_steps),
                             100.0 * static_cast<double>(pass_top1) / std::max<size_t>(1, n_steps),
                             static_cast<unsigned long long>(p_calls));
            }
            auto t1 = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(t1 - t0).count();
            const double mean_kl = kl_vals.empty() ? 0.0 : (total_kl / static_cast<double>(kl_vals.size()));
            double med_kl = 0.0, p95_kl = 0.0;
            if (!kl_vals.empty()) {
                std::sort(kl_vals.begin(), kl_vals.end());
                med_kl = kl_vals[kl_vals.size() / 2];
                p95_kl = kl_vals[std::min(kl_vals.size() - 1, (kl_vals.size() * 95) / 100)];
            }
            const bool valid = (total_ref_ane_calls == 0u) && (total_cand_ane_calls > 0u);
            const char* invalid_reason = (total_ref_ane_calls != 0u)
                ? "ref_run_touched_ane"
                : ((total_cand_ane_calls == 0u) ? "zero_ane_offload_calls" : "");
            std::printf(
                "{\"mode\":\"compare_ane_full_vocab_kl\",\"valid\":%s,\"invalid_reason\":\"%s\","
                "\"arch\":\"%s\",\"vocab_size\":%d,\"prefix_len\":%d,\"passages\":%zu,\"scored_tokens\":%lld,"
                "\"ppl_ref\":%.6f,\"ppl_cand\":%.6f,\"mean_kl\":%.6e,\"median_kl\":%.6e,\"p95_kl\":%.6e,\"max_kl\":%.6e,"
                "\"max_abs_logit_diff\":%.6e,\"top1_agree_pct\":%.2f,"
                "\"ref_ane_offload_calls\":%llu,\"ane_offload_calls\":%llu,\"ane_offload_tokens\":%llu,\"elapsed_s\":%.2f}\n",
                valid ? "true" : "false", invalid_reason,
                info.arch.c_str(), V, eval_prefix_len, passages.size(), static_cast<long long>(total_scored),
                std::exp(total_nll_ref / std::max<int64_t>(1, total_scored)),
                std::exp(total_nll_cand / std::max<int64_t>(1, total_scored)),
                mean_kl, med_kl, p95_kl, max_kl, max_abs_diff,
                100.0 * static_cast<double>(top1_match) / std::max<int64_t>(1, total_scored),
                static_cast<unsigned long long>(total_ref_ane_calls),
                static_cast<unsigned long long>(total_cand_ane_calls),
                static_cast<unsigned long long>(total_cand_ane_tokens), dt);
            return valid ? 0 : 1;
        }

        // Mode 2: standard eval-ppl with optional --full-vocab-kl (exact FP32 logits stream) or legacy top-256 ref.
        constexpr int TOPK = 256;
        struct RefEntry {
            int32_t top5[5];
            float p_tail;
            int32_t ids[TOPK];
            float probs[TOPK];
        };
        constexpr uint32_t kFullVocabMagic = 0x314B5646u; // "FVK1"
        std::ifstream ref_in;
        if (!eval_ref_path.empty()) {
            ref_in.open(eval_ref_path, std::ios::binary);
            if (!ref_in) throw std::runtime_error("Cannot open --eval-ref: " + eval_ref_path);
            if (eval_full_vocab_kl) {
                uint32_t hdr[2] = {0, 0};
                if (!ref_in.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) ||
                    hdr[0] != kFullVocabMagic || hdr[1] != static_cast<uint32_t>(V)) {
                    throw std::runtime_error("eval-ppl --full-vocab-kl: invalid or mismatched FVK1 reference file header");
                }
            }
        }
        std::ofstream ref_out;
        if (!save_ref_path.empty()) {
            ref_out.open(save_ref_path, std::ios::binary | std::ios::trunc);
            if (!ref_out) throw std::runtime_error("Cannot open --save-ref: " + save_ref_path);
            if (eval_full_vocab_kl) {
                const uint32_t hdr[2] = {kFullVocabMagic, static_cast<uint32_t>(V)};
                ref_out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                if (!ref_out) throw std::runtime_error("Failed writing --save-ref header: " + save_ref_path);
            }
        }
        std::vector<float> ref_row_f32(eval_full_vocab_kl && ref_in.is_open() ? static_cast<size_t>(V) : 0u);
        std::vector<std::pair<float, int>> scratch(eval_full_vocab_kl ? 0u : static_cast<size_t>(V));
        double total_nll = 0.0;
        double total_kl = 0.0;
        double max_abs_diff = 0.0;
        std::vector<double> kl_vals;
        std::vector<double> abs_diff_vals;
        int64_t total_scored = 0;
        int64_t top1_match = 0;
        int64_t top5_match = 0;
        int64_t argmax_in_ref5 = 0;
        model->reset_ane_offload_counters();

        auto score_logits = [&](const float* logits, int target_tok) {
            float max_l = -std::numeric_limits<float>::infinity();
            int argmax_id = -1;
            for (int v = 0; v < V; ++v) {
                if (!std::isfinite(logits[v])) {
                    throw std::runtime_error("eval-ppl: non-finite logit (NaN/Inf) at vocab index " + std::to_string(v));
                }
                if (logits[v] > max_l) { max_l = logits[v]; argmax_id = v; }
            }
            double sum_exp = 0.0;
            for (int v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
            double lse = static_cast<double>(max_l) + std::log(sum_exp);
            if (!std::isfinite(lse)) {
                throw std::runtime_error("eval-ppl: non-finite log-sum-exp");
            }
            double nll = lse - static_cast<double>(logits[target_tok]);
            if (!std::isfinite(nll)) {
                throw std::runtime_error("eval-ppl: non-finite NLL");
            }
            total_nll += nll;
            ++total_scored;

            if (ref_out.is_open()) {
                if (eval_full_vocab_kl) {
                    ref_out.write(reinterpret_cast<const char*>(logits), static_cast<std::streamsize>(V) * sizeof(float));
                    if (!ref_out) throw std::runtime_error("Failed writing --save-ref logits: " + save_ref_path);
                } else {
                    const int topk_eff = std::min(TOPK, V);
                    for (int v = 0; v < V; ++v) scratch[v] = {logits[v], v};
                    std::partial_sort(scratch.begin(), scratch.begin() + topk_eff, scratch.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    RefEntry e{};
                    for (int i = 0; i < std::min(5, topk_eff); ++i) e.top5[i] = scratch[i].second;
                    double p_sum = 0.0;
                    for (int i = 0; i < topk_eff; ++i) {
                        e.ids[i] = scratch[i].second;
                        double p = std::exp(static_cast<double>(scratch[i].first) - lse);
                        e.probs[i] = static_cast<float>(p);
                        p_sum += p;
                    }
                    e.p_tail = static_cast<float>(std::max(1e-12, 1.0 - p_sum));
                    ref_out.write(reinterpret_cast<const char*>(&e), sizeof(e));
                    if (!ref_out) throw std::runtime_error("Failed writing --save-ref entry: " + save_ref_path);
                }
            }
            if (ref_in.is_open()) {
                if (eval_full_vocab_kl) {
                    if (!ref_in.read(reinterpret_cast<char*>(ref_row_f32.data()),
                                     static_cast<std::streamsize>(V) * sizeof(float))) {
                        throw std::runtime_error("Full-vocab ref file ended early");
                    }
                    const FullVocabKlResult r = compute_full_vocab_kl_f32(ref_row_f32.data(), logits, V);
                    if (r.argmax_ref == r.argmax_cand) ++top1_match;
                    if (r.max_abs_logit_diff > max_abs_diff) max_abs_diff = r.max_abs_logit_diff;
                    abs_diff_vals.push_back(r.max_abs_logit_diff);
                    total_kl += r.kl;
                    kl_vals.push_back(r.kl);
                } else {
                    RefEntry r{};
                    if (!ref_in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
                        throw std::runtime_error("Ref file ended early");
                    }
                    for (int i = 0; i < 5; ++i) {
                        if (r.top5[i] < 0 || r.top5[i] >= V) {
                            throw std::runtime_error("Ref file top5 token ID out of range for model vocab_size");
                        }
                    }
                    for (int i = 0; i < TOPK; ++i) {
                        if (r.ids[i] < 0 || r.ids[i] >= V) {
                            throw std::runtime_error("Ref file candidate token ID out of range for model vocab_size");
                        }
                    }
                    if (argmax_id == r.top5[0]) ++top1_match;
                    for (int i = 0; i < 5; ++i) {
                        if (argmax_id == r.top5[i]) { ++argmax_in_ref5; break; }
                    }
                    int better = 0;
                    float r0_l = logits[r.top5[0]];
                    if (!std::isfinite(r0_l)) {
                        throw std::runtime_error("eval-ppl: non-finite reference top-1 logit");
                    }
                    for (int v = 0; v < V; ++v) if (logits[v] > r0_l) { if (++better >= 5) break; }
                    if (better < 5) ++top5_match;

                    double kl = 0.0;
                    double q_sum = 0.0;
                    for (int i = 0; i < TOPK; ++i) {
                        double p = static_cast<double>(r.probs[i]);
                        double log_q = static_cast<double>(logits[r.ids[i]]) - lse;
                        q_sum += std::exp(log_q);
                        if (p > 1e-12) kl += p * (std::log(p) - log_q);
                    }
                    double q_tail = std::max(1e-12, 1.0 - q_sum);
                    double p_tail = static_cast<double>(r.p_tail);
                    if (p_tail > 1e-12) kl += p_tail * (std::log(p_tail) - std::log(q_tail));
                    if (!std::isfinite(kl)) {
                        throw std::runtime_error("eval-ppl: non-finite KL divergence");
                    }
                    kl = std::max(0.0, kl);
                    total_kl += kl;
                    kl_vals.push_back(kl);
                }
            }
        };

        auto t0 = std::chrono::steady_clock::now();
        for (size_t pi = 0; pi < passages.size(); ++pi) {
            {
                ScopedAutoreleasePool arp_pass;
                const auto& ids = passages[pi];
                model->reset();
                const float* lg = prefill_prefix(ids);
                score_logits(lg, ids[eval_prefix_len]);
                int scored_here = 1;
                for (size_t pos = static_cast<size_t>(eval_prefix_len); pos + chunk < ids.size(); pos += chunk) {
                    if (eval_score_tokens > 0 && scored_here >= eval_score_tokens) break;
                    lg = model->forward(ids.data() + pos, static_cast<int>(chunk));
                    score_logits(lg, ids[pos + chunk]);
                    ++scored_here;
                }
                std::fprintf(stderr, "[eval-ppl] passage %zu/%zu done | running ppl=%.4f | ane_calls=%llu\n",
                             pi + 1, passages.size(), std::exp(total_nll / std::max<int64_t>(1, total_scored)),
                             static_cast<unsigned long long>(model->ane_offload_calls()));
            }
        }
        if (ref_out.is_open()) {
            ref_out.flush();
            if (!ref_out) throw std::runtime_error("Failed flushing --save-ref: " + save_ref_path);
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double ppl = std::exp(total_nll / std::max<int64_t>(1, total_scored));
        double mean_kl = kl_vals.empty() ? 0.0 : (total_kl / kl_vals.size());
        double med_kl = 0.0, p95_kl = 0.0, max_kl = 0.0, p999_abs_diff = 0.0;
        if (!kl_vals.empty()) {
            std::sort(kl_vals.begin(), kl_vals.end());
            med_kl = kl_vals[kl_vals.size() / 2];
            p95_kl = kl_vals[std::min(kl_vals.size() - 1, (kl_vals.size() * 95) / 100)];
            max_kl = kl_vals.back();
        }
        if (!abs_diff_vals.empty()) {
            std::sort(abs_diff_vals.begin(), abs_diff_vals.end());
            p999_abs_diff = abs_diff_vals[std::min(abs_diff_vals.size() - 1, (abs_diff_vals.size() * 999) / 1000)];
        }
        std::printf(
            "{\"passages\":%zu,\"scored_tokens\":%lld,\"mean_nll\":%.6f,\"ppl\":%.4f,\"elapsed_s\":%.2f,"
            "\"ane_offload_calls\":%llu,\"ane_offload_tokens\":%llu,\"kl_mode\":\"%s\"",
            passages.size(), static_cast<long long>(total_scored),
            total_nll / std::max<int64_t>(1, total_scored), ppl, dt,
            static_cast<unsigned long long>(model->ane_offload_calls()),
            static_cast<unsigned long long>(model->ane_offload_tokens()),
            eval_full_vocab_kl ? "full_vocab" : "top256");
        if (!kl_vals.empty()) {
            std::printf(
                ",\"mean_kl\":%.6e,\"median_kl\":%.6e,\"p95_kl\":%.6e,\"max_kl\":%.6e,\"top1_agree_pct\":%.2f",
                mean_kl, med_kl, p95_kl, max_kl,
                100.0 * top1_match / total_scored);
            if (eval_full_vocab_kl) {
                std::printf(",\"max_abs_logit_diff\":%.6e,\"p999_abs_logit_diff\":%.6e", max_abs_diff, p999_abs_diff);
            } else {
                std::printf(",\"ref_top1_in_top5_pct\":%.2f,\"argmax_in_ref_top5_pct\":%.2f",
                            100.0 * top5_match / total_scored,
                            100.0 * argmax_in_ref5 / total_scored);
            }
        }
        std::printf("}\n");
        return 0;
    }
}

// mometal bench: prefill and decode throughput on a tokenized or synthetic prompt.
int Cli::bench() {
    const ModelInfo& info = model->info();
    {
        ScopedAutoreleasePool arp;
        const int img_tok = model->image_token_id();
        auto build_synthetic_prompt = [&](int target_len) -> std::vector<int> {
            int safe_lo = std::min(256, std::max(0, info.vocab_size - 1));
            int safe_hi = std::min(std::max(safe_lo + 1, info.vocab_size - 256), 32768);
            if (safe_hi <= safe_lo) {
                safe_lo = 0;
                safe_hi = std::max(1, info.vocab_size);
            }
            const uint32_t safe_span = static_cast<uint32_t>(safe_hi - safe_lo);
            std::vector<int> out(static_cast<size_t>(target_len));
            uint64_t rng = 0x9E3779B97F4A7C15ull;
            for (int i = 0; i < target_len; ++i) {
                int tid = safe_lo;
                for (int attempt = 0; attempt < 16; ++attempt) {
                    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                    int cand = safe_lo + static_cast<int>((rng >> 33) % safe_span);
                    if (cand != img_tok && !is_eos_token(cand, info.eos_token_ids)) {
                        tid = cand;
                        break;
                    }
                }
                out[static_cast<size_t>(i)] = tid;
            }
            return out;
        };

        bool tok_ok = false;
        if (!bench_synthetic) {
            try {
                if (tok_thread.joinable()) tok_thread.join();
                if (tok_err) std::rethrow_exception(tok_err);
                if (!tok_started) {
                    tok.load(model_dir, info.arch);
                }
                if (tok.vocab_size() > 0) {
                    tok_ok = true;
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[mometal] Warning: tokenizer unavailable for bench (%s); falling back to synthetic prompt.\n",
                             ex.what());
            }
        }
        if (!suffix_dirs.empty() && tok_ok) index_suffix_dirs();

        // Finds the tokens the chat template puts before and after the user text, when !raw_prompt.
        auto compute_chat_frame = [&](std::vector<int>& prefix_frame, std::vector<int>& suffix_frame) -> bool {
            if (raw_prompt || !tok_ok) return false;
            std::vector<ChatMessage> m_empty;
            std::vector<ChatMessage> m_probe;
            if (!system_prompt.empty()) {
                m_empty.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
                m_probe.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
            }
            m_empty.push_back(ChatMessage{"user", "", {}, {}, {}, {}, {}});
            m_probe.push_back(ChatMessage{"user", "MOMETAL_BENCH_FRAME_SPLIT_99173", {}, {}, {}, {}, {}});
            std::vector<int> e_ids = tok.encode_chat_template(m_empty, true, effort);
            std::vector<int> p_ids = tok.encode_chat_template(m_probe, true, effort);
            size_t lcp = 0;
            while (lcp < e_ids.size() && lcp < p_ids.size() && e_ids[lcp] == p_ids[lcp]) ++lcp;
            size_t lcs = 0;
            while (lcs < (e_ids.size() - lcp) && lcs < (p_ids.size() - lcp) &&
                   e_ids[e_ids.size() - 1 - lcs] == p_ids[p_ids.size() - 1 - lcs]) {
                ++lcs;
            }
            if (lcp + lcs != e_ids.size()) return false;
            prefix_frame.assign(e_ids.begin(), e_ids.begin() + static_cast<std::ptrdiff_t>(lcp));
            suffix_frame.assign(e_ids.end() - static_cast<std::ptrdiff_t>(lcs), e_ids.end());
            return true;
        };

        std::vector<int> bench_prompt;
        const char* prompt_mode = "synthetic";

        if (bench_synthetic) {
            bench_prompt = build_synthetic_prompt(prompt_tokens_bench);
            prompt_mode = "synthetic";
        } else if (tok_ok && !prompt.empty()) {
            prompt_mode = "custom";
            std::vector<int> prefix_frame, suffix_frame;
            const bool use_frame = compute_chat_frame(prefix_frame, suffix_frame);
            std::vector<int> user_ids = tok.encode(prompt, raw_prompt);
            if (!prompt_tokens_bench_explicit) {
                if (use_frame) {
                    bench_prompt.reserve(prefix_frame.size() + user_ids.size() + suffix_frame.size());
                    bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                    bench_prompt.insert(bench_prompt.end(), user_ids.begin(), user_ids.end());
                    bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
                } else {
                    bench_prompt = std::move(user_ids);
                }
                if (!bench_prompt.empty()) {
                    prompt_tokens_bench = static_cast<int>(bench_prompt.size());
                }
            } else {
                const size_t target = static_cast<size_t>(prompt_tokens_bench);
                const size_t frame_len = use_frame ? (prefix_frame.size() + suffix_frame.size()) : 0u;
                if (use_frame && target > frame_len) {
                    const size_t body_budget = target - frame_len;
                    std::vector<int> body_ids;
                    body_ids.reserve(body_budget + 64u);
                    if (user_ids.size() >= body_budget) {
                        body_ids.assign(user_ids.begin(), user_ids.begin() + static_cast<std::ptrdiff_t>(body_budget));
                    } else {
                        int sec = 1;
                        while (body_ids.size() + user_ids.size() < body_budget) {
                            std::string hdr = "[Context Section " + std::to_string(sec++) + "]\n" + prompt + "\n\n";
                            auto seg = tok.encode(hdr, false);
                            if (seg.empty()) break;
                            body_ids.insert(body_ids.end(), seg.begin(), seg.end());
                        }
                        if (body_ids.size() + user_ids.size() > body_budget) {
                            body_ids.resize(body_budget - user_ids.size());
                        }
                        body_ids.insert(body_ids.end(), user_ids.begin(), user_ids.end());
                    }
                    bench_prompt.reserve(target);
                    bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                    bench_prompt.insert(bench_prompt.end(), body_ids.begin(), body_ids.end());
                    bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
                } else {
                    int sec = 1;
                    bench_prompt = user_ids;
                    while (bench_prompt.size() < target) {
                        std::string hdr = "\n\n[Section " + std::to_string(sec++) + "]\n" + prompt;
                        auto seg = tok.encode(hdr, raw_prompt);
                        if (seg.empty()) break;
                        bench_prompt.insert(bench_prompt.end(), seg.begin(), seg.end());
                    }
                    if (bench_prompt.size() > target) bench_prompt.resize(target);
                }
            }
        } else if (tok_ok) {
            prompt_mode = "realistic";
            static const char* kTopics[] = {
                "Metal GPU memory hierarchy relies on Apple Silicon unified memory so command buffers avoid host-to-device PCIe copies, yet threadgroup SRAM remains strictly capped at 32 KiB per core. Tiled simdgroup_matrix MMA kernels stage quantized weights and activations into registers to keep ALU pipelines saturated while minimizing SLC bandwidth pressure.",
                "TCP congestion control has evolved from loss-based AIMD schemes like Reno and CUBIC toward bottleneck bandwidth and round-trip propagation estimators such as BBR. By pacing packet bursts against measured delivery rate and honoring ECN marks before tail drops occur, modern stacks avoid bufferbloat across high-BDP paths.",
                "Concurrent B+ tree indexes balance read scalability against structural modification safety using optimistic lock coupling and versioned node headers. Readers validate per-node sequence numbers after binary search, falling back to latch crabbing or blink-tree right-sibling traversal only when a concurrent split invalidates their snapshot.",
                "LLVM greedy register allocation prioritizes hot live ranges by spill weight, splitting intervals across loop boundaries and rematerializing cheap constants rather than spilling to stack slots. Coalescing eliminates redundant copies before physical register assignment while preserving ABI callee-saved constraints.",
                "Raft consensus guarantees state-machine safety through monotonic term numbers, leader completeness, and the log-matching property across quorum majorities. Joint consensus prevents split-brain during cluster reconfiguration, while log compaction snapshots bound recovery time after prolonged node partitions.",
                "Virtual memory subsystems translate virtual addresses through multi-level radix page tables cached inside L1/L2 TLBs, amortizing page-walk latency with superpages. Copy-on-write fork faults defer physical duplication until mutation, whereas cross-core page reclamation requires synchronized TLB shootdown IPIs.",
                "TLS 1.3 eliminates legacy cipher suites and shrinks connection establishment to one round trip via ephemeral ECDHE key shares and HKDF-Expand-Label derivation. Authenticated encryption protects record headers and payloads, while optional 0-RTT early data requires application-level replay guards.",
                "ARM64 NEON vectorization exploits 128-bit SIMD lanes and dual-issue load-pair instructions to unpack low-bit quantized weights into half-precision registers without branch divergence. Aligning memory strides to cache-line multiples prevents cross-line splits and maintains steady prefetch stream efficiency.",
                "NVMe storage controllers replace single legacy command locks with lockless per-core submission and completion ring queues mapped directly over PCIe BARs. Pairing MSI-X interrupt steering with polled io_uring submission reduces syscall overhead and sustains high IOPS under mixed random workloads.",
                "Low-pause tracing garbage collectors combine tri-color object marking with snapshot-at-the-beginning write barriers so mutator threads allocate concurrently with background sweeping. Generational card tables localize young-generation root scanning and keep tail latency within strict millisecond budgets.",
                "Log-structured merge trees convert random key-value mutations into sequential appends across write-ahead logs and sorted memtables flushed to immutable SSTables. Leveled compaction trades background write amplification for bounded space overhead, while per-table Bloom filters eliminate needless point-lookup disk reads.",
                "HTTP/3 runs atop QUIC over UDP to multiplex independent request streams without TCP head-of-line blocking when a single datagram is lost. Connection identifiers decouple transport sessions from source IP tuples, enabling seamless NAT rebinding and mobile network handover with integrated TLS 1.3 encryption.",
                "Lock-free single-producer single-consumer ring buffers achieve wait-free throughput using power-of-two masking, acquire-release atomic indices, and cache-line padding to prevent false sharing. Batching index publication amortizes memory-fence cost while preserving strict FIFO ordering across cores.",
                "Modern out-of-order CPU cores pair TAGE indirect branch predictors with deep reorder buffers to keep execution units fed past control hazards. Store-to-load forwarding bypasses L1 cache latency for matching addresses, whereas branch mispredictions flush speculative instructions and stall retirement.",
                "Mach-O and ELF dynamic linkers resolve cross-library symbols through indirect stub tables, chained fixups, and lazy binding metadata parsed at process launch. Whole-program ThinLTO enables cross-module inlining and dead-strip elimination while keeping incremental rebuild times bounded.",
                "Database multi-version concurrency control lets read-only transactions inspect consistent historical snapshots without blocking concurrent writers via undo chains and visibility horizons. Serializable snapshot isolation tracks anti-dependency read-write edges to abort subtle write-skew anomalies before commit.",
                "FlashAttention fuses matrix multiplication, online softmax rescaling, and value accumulation inside SRAM tiles so intermediate attention score matrices never materialize in device DRAM. Skipping upper-triangular causal blocks halves compute on autoregressive prefills and scales linearly in memory with sequence length.",
                "Distributed observability pipelines propagate W3C traceparent spans across RPC boundaries to reconstruct end-to-end critical paths across microservices. Tail-based sampling retains anomalous latency spikes and error traces while HDR histograms summarize sub-millisecond percentile distributions in fixed memory."
            };
            static const char* kFocusClauses[] = {
                "Audit focus: evaluate worst-case p99 tail latency, contention hotspots, and cache-line coherence traffic under bursty load.",
                "Design review: verify forward progress guarantees, deterministic failure recovery, and bounded working-set memory growth.",
                "Profiling check: measure stall cycles from memory stalls versus compute saturation and confirm zero silent precision drift.",
                "Operations note: validate graceful degradation under thermal throttling, partial I/O errors, and abrupt client disconnects.",
                "Throughput analysis: compare batch-size scaling curves, DMA alignment boundaries, and amortization of synchronization barriers.",
                "Correctness invariant: ensure atomic state transitions survive preemption, rollback, and concurrent replay without corruption.",
                "Capacity planning: bound page-table overhead, descriptor ring utilization, and background compaction I/O bandwidth.",
                "Verification plan: exercise boundary sizes, non-power-of-two alignments, and deterministic seed reproducibility."
            };
            constexpr size_t kNumTopics = sizeof(kTopics) / sizeof(kTopics[0]);
            constexpr size_t kNumClauses = sizeof(kFocusClauses) / sizeof(kFocusClauses[0]);

            const std::string ending_q =
                "\n\nWrite a clean, complete C++20 SPSC ring buffer template with power-of-two capacity, "
                "cache-line padding, acquire/release atomics, and brief inline comments explaining the memory ordering.";

            std::vector<int> prefix_frame, suffix_frame;
            const bool use_frame = compute_chat_frame(prefix_frame, suffix_frame);
            std::vector<int> q_ids = tok.encode(ending_q, false);
            const size_t target = static_cast<size_t>(prompt_tokens_bench);
            const size_t frame_len = use_frame ? (prefix_frame.size() + suffix_frame.size()) : 0u;

            auto make_section_text = [&](size_t sec) -> std::string {
                const size_t t_idx = sec % kNumTopics;
                const size_t cycle = sec / kNumTopics;
                const size_t c_idx = (cycle + (sec * 3u)) % kNumClauses;
                const uint32_t shard = static_cast<uint32_t>((sec * 29u + 7u) % 997u);
                const uint32_t lat_us = static_cast<uint32_t>(45u + ((sec * 37u) % 850u));
                const uint32_t qdepth = static_cast<uint32_t>(16u + ((sec * 13u) % 240u));
                const uint32_t cap_kib = static_cast<uint32_t>(64u + ((sec * 53u) % 4032u));
                std::string s = "### Systems Note " + std::to_string(sec + 1) +
                    " (rev " + std::to_string(cycle + 1) + "." + std::to_string(shard) +
                    ", target=" + std::to_string(lat_us) + "us, queue=" + std::to_string(qdepth) +
                    ", buf=" + std::to_string(cap_kib) + "KiB)\n";
                s += kTopics[t_idx];
                if (cycle > 0 || sec >= 4) {
                    s += " ";
                    s += kFocusClauses[c_idx];
                }
                s += "\n\n";
                return s;
            };

            if (use_frame && target > frame_len) {
                const size_t body_budget = target - frame_len;
                std::vector<int> body_ids;
                body_ids.reserve(body_budget + 128u);
                if (body_budget <= q_ids.size()) {
                    body_ids.assign(q_ids.begin(), q_ids.begin() + static_cast<std::ptrdiff_t>(body_budget));
                } else {
                    const size_t ctx_budget = body_budget - q_ids.size();
                    size_t sec = 0;
                    while (body_ids.size() < ctx_budget) {
                        auto seg = tok.encode(make_section_text(sec++), false);
                        if (seg.empty()) break;
                        for (int tid : seg) {
                            if (tid != img_tok && !is_eos_token(tid, info.eos_token_ids)) {
                                body_ids.push_back(tid);
                                if (body_ids.size() >= ctx_budget) break;
                            }
                        }
                    }
                    if (body_ids.size() > ctx_budget) body_ids.resize(ctx_budget);
                    body_ids.insert(body_ids.end(), q_ids.begin(), q_ids.end());
                }
                bench_prompt.reserve(target);
                bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                bench_prompt.insert(bench_prompt.end(), body_ids.begin(), body_ids.end());
                bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
            } else {
                size_t sec = 0;
                bench_prompt.reserve(target + 128u);
                while (bench_prompt.size() < target) {
                    auto seg = tok.encode(make_section_text(sec++), false);
                    if (seg.empty()) break;
                    for (int tid : seg) {
                        if (tid != img_tok && !is_eos_token(tid, info.eos_token_ids)) {
                            bench_prompt.push_back(tid);
                            if (bench_prompt.size() >= target) break;
                        }
                    }
                }
                if (bench_prompt.size() > target) bench_prompt.resize(target);
            }
        }

        // Use a synthetic prompt only if tokenization failed or gave fewer than 2 tokens for a target >= 2.
        if (bench_prompt.empty() || (prompt_tokens_bench >= 2 && bench_prompt.size() < 2)) {
            bench_prompt = build_synthetic_prompt(prompt_tokens_bench);
            prompt_mode = "synthetic";
        }
        const int bench_prompt_len = static_cast<int>(bench_prompt.size());
        if (static_cast<int64_t>(bench_prompt_len) + static_cast<int64_t>(gen_tokens_bench) > static_cast<int64_t>(info.max_seq_len)) {
            std::fprintf(stderr, "Error: prompt length (%d) + --gen-tokens (%d) exceeds --max-seq (%d).\n",
                         bench_prompt_len, gen_tokens_bench, info.max_seq_len);
            return 1;
        }
        model->forward_greedy(bench_prompt[0]);
        model->reset();

        const int eff_smc_particles = resolved_smc_particles();
        const float eff_smc_beta = resolved_smc_beta();
        if (eff_smc_particles != 0 && (eff_smc_particles < 2 || eff_smc_particles > 16)) {
            std::fprintf(stderr, "Error: --smc-particles / MOMETAL_SMC_PARTICLES must be 0 or in 2..16 (got %d).\n",
                         eff_smc_particles);
            return 1;
        }
        if (!std::isfinite(eff_smc_beta) || eff_smc_beta < 0.0f) {
            std::fprintf(stderr, "Error: --smc-beta / MOMETAL_SMC_BETA must be >= 0 (got %g).\n", eff_smc_beta);
            return 1;
        }
        if (eff_smc_particles >= 2) {
            if (!model->supports_batched_decode() || model->max_batch_seqs() < 2) {
                std::fprintf(stderr,
                             "Error: --smc-particles %d requires a model with batched decode support (arch=%s, max_batch_seqs=%d).\n",
                             eff_smc_particles, info.arch.c_str(), model->max_batch_seqs());
                return 1;
            }
            const int actual_np = std::min(eff_smc_particles, std::min(model->max_batch_seqs(), 16));
            const float smc_temp = has_temp ? sc.temperature : 1.0f;
            const int V = info.vocab_size;
            const int prefill_len = bench_prompt_len - 1;
            const int first_tok = bench_prompt.back();

            // 1. M=1 single-world baseline at the exact same temperature T & prompt prefix.
            StepStats pf{};
            const auto t_pf0 = std::chrono::steady_clock::now();
            if (prefill_len > 0) {
                model->forward(bench_prompt.data(), prefill_len, nullptr, &pf);
            }
            const auto t_pf1 = std::chrono::steady_clock::now();
            const double pf_wall_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
            const double pf_tps = (pf_wall_ms > 0.0 && prefill_len > 0)
                ? (static_cast<double>(prefill_len) / (pf_wall_ms / 1000.0)) : 0.0;

            SamplerConfig m1_sc{smc_temp, /*top_k=*/0, /*top_p=*/1.0f, /*presence=*/0.0f, /*repeat=*/1.0f, sc.seed};
            Sampler m1_sampler(m1_sc);
            int cur_tok = first_tok;
            double m1_step_ms_sum = 0.0;
            double m1_min_ms = 1e9, m1_max_ms = 0.0;
            double m1_sum_nll = 0.0;
            int m1_steps = 0;
            const double inv_t = (smc_temp > 0.0f) ? (1.0 / static_cast<double>(smc_temp)) : 1.0;

            for (int i = 0; i < gen_tokens_bench && model->position() < info.max_seq_len; ++i) {
                StepStats ds{};
                const auto ts0 = std::chrono::steady_clock::now();
                const float* lg = model->forward(&cur_tok, 1, nullptr, &ds);
                const auto ts1 = std::chrono::steady_clock::now();
                const double step_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                m1_step_ms_sum += step_ms;
                m1_min_ms = std::min(m1_min_ms, step_ms);
                m1_max_ms = std::max(m1_max_ms, step_ms);

                const int next_id = m1_sampler.sample(lg, V);
                // Compute exact FP64 NLL of sampled token under base distribution p_T(y) outside step timing.
                double max_z = -std::numeric_limits<double>::infinity();
                for (int v = 0; v < V; ++v) {
                    const double z = static_cast<double>(lg[v]) * inv_t;
                    if (std::isfinite(z) && z > max_z) max_z = z;
                }
                double sum_e = 0.0;
                for (int v = 0; v < V; ++v) {
                    const double z = static_cast<double>(lg[v]) * inv_t;
                    if (std::isfinite(z)) sum_e += std::exp(z - max_z);
                }
                const double lse = max_z + std::log(sum_e);
                const double nll = lse - static_cast<double>(lg[next_id]) * inv_t;
                if (std::isfinite(nll)) m1_sum_nll += nll;

                cur_tok = next_id;
                ++m1_steps;
                if (is_eos_token(cur_tok, info.eos_token_ids)) break;
            }

            // 2. N_p parallel-world Feynman-Kac Twisted SMC starting from the exact same prefix.
            model->reset();
            if (prefill_len > 0) {
                model->forward(bench_prompt.data(), prefill_len, nullptr, nullptr);
            }
            SmcRunConfig smc_cfg{};
            smc_cfg.num_particles = eff_smc_particles;
            smc_cfg.temperature   = smc_temp;
            smc_cfg.twist_beta    = eff_smc_beta;
            smc_cfg.ess_threshold = smc_ess;
            smc_cfg.seed          = sc.seed;
            smc_cfg.max_tokens    = gen_tokens_bench;
            smc_cfg.select_map    = true;

            const SmcRunResult smc_res = run_feynman_kac_smc(*rt_ctx, *model, first_tok, smc_cfg);

            const double m1_ms_step = (m1_steps > 0) ? (m1_step_ms_sum / static_cast<double>(m1_steps)) : 0.0;
            const double m1_tps = (m1_ms_step > 0.0) ? (1000.0 / m1_ms_step) : 0.0;
            const double m1_mean_nll = (m1_steps > 0) ? (m1_sum_nll / static_cast<double>(m1_steps)) : 0.0;
            const double m1_ppl = (m1_steps > 0) ? std::exp(m1_mean_nll) : 1.0;

            const double smc_world_tps = (smc_res.elapsed_ms > 0.0)
                ? ((static_cast<double>(actual_np) * static_cast<double>(smc_res.steps)) / (smc_res.elapsed_ms / 1000.0))
                : 0.0;
            const double smc_best_tps = (smc_res.elapsed_ms > 0.0)
                ? (static_cast<double>(smc_res.steps) / (smc_res.elapsed_ms / 1000.0))
                : 0.0;
            const double overhead_ratio = (m1_ms_step > 0.0) ? (smc_res.ms_per_step / m1_ms_step) : 0.0;

            std::printf(
                "Benchmark (%s, %s) [Feynman-Kac Twisted SMC]\n"
                "  Prompt:  %d tok (%s)\n"
                "  Memory:  weights=%.2f GB (mmap) | cache+spec=%.2f GB\n"
                "  Load:    %.1f ms\n"
                "  Prefill: %d tok in %.1f ms wall (%.1f tok/s | gpu %.1f ms)\n"
                "  M=1 Ref: %d tok in %.1f ms (%.2f tok/s | %.2f ms/step | min %.2f ms | max %.2f ms) | PPL=%.3f (NLL=%.4f) @ T=%.2f\n"
                "  SMC:     N_p=%d beta=%.2f ess_thr=%.2f | %d steps in %.1f ms (%.2f ms/step, %.2fx vs M=1)\n"
                "           %.2f world-tok/s (%.2f best-tok/s) | PPL=%.3f (NLL=%.4f) | logZ=%.3f | mean_ESS=%.2f | resamples=%d | clones=%d\n",
                info.arch.c_str(), info.quant_desc.c_str(),
                bench_prompt_len, prompt_mode,
                info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
                info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                info.load_time_ms,
                prefill_len, pf_wall_ms, pf_tps, pf.gpu_ms,
                m1_steps, m1_step_ms_sum, m1_tps, m1_ms_step,
                (m1_steps > 0 ? m1_min_ms : 0.0), m1_max_ms, m1_ppl, m1_mean_nll, smc_temp,
                actual_np, smc_cfg.twist_beta, smc_cfg.ess_threshold,
                smc_res.steps, smc_res.elapsed_ms, smc_res.ms_per_step, overhead_ratio,
                smc_world_tps, smc_best_tps,
                smc_res.best_ppl, smc_res.best_mean_nll, smc_res.log_z,
                smc_res.mean_ess, smc_res.resamples, smc_res.total_clones
            );
            return 0;
        }

        if (bench_concurrency > 1) {
            if (!model->supports_batched_decode()) {
                std::fprintf(stderr, "Error: --concurrency %d requires a model with batched decode support (arch=%s).\n",
                             bench_concurrency, info.arch.c_str());
                return 1;
            }
            if (bench_concurrency > model->max_batch_seqs()) {
                std::fprintf(stderr, "Error: --concurrency %d exceeds model max_batch_seqs (%d).\n",
                             bench_concurrency, model->max_batch_seqs());
                return 1;
            }

            const int C = bench_concurrency;
            const int shared_k = std::min(bench_shared_prefix, bench_prompt_len);
            const int V = info.vocab_size;

            std::vector<std::vector<int>> prompts(static_cast<size_t>(C), bench_prompt);
            if (shared_k < bench_prompt_len) {
                static const char* kBatchQuestions[] = {
                    "\n\nWrite a clean, complete C++20 SPSC ring buffer template with power-of-two capacity, cache-line padding, acquire/release atomics, and brief inline comments explaining the memory ordering.",
                    "\n\nImplement a thread-safe LRU cache in Python with O(1) get and put using a doubly linked list and hash map, including type annotations and a short complexity explanation.",
                    "\n\nWrite a C++20 fixed-block arena allocator with 64-byte alignment, O(1) free-list pop/push, and reset(), plus concise comments explaining alignment invariants.",
                    "\n\nImplement a clean Go token-bucket rate limiter supporting burst capacity, monotonic clock refill, and concurrent goroutine access with minimal lock contention.",
                    "\n\nWrite a Rust lock-free monotonic ID generator using AtomicU64 that packs a 42-bit timestamp and 22-bit sequence counter with overflow handling.",
                    "\n\nImplement an iterative C++20 B+ tree lookup and range-scan function over sorted key arrays with binary search and leaf sibling traversal.",
                    "\n\nWrite a Python async HTTP retry helper with exponential backoff, decorrelated jitter, and per-attempt timeout cancellation using asyncio.",
                    "\n\nImplement a compact C++20 bitset bloom filter with two FNV-1a/Murmur-mixed hash probes and false-positive rate calculation."
                };
                constexpr size_t kNumBQ = sizeof(kBatchQuestions) / sizeof(kBatchQuestions[0]);
                const bool use_realistic_variants = (!bench_synthetic && tok_ok && prompt.empty());
                if (use_realistic_variants) {
                    std::vector<int> prefix_frame, suffix_frame;
                    const bool use_frame = compute_chat_frame(prefix_frame, suffix_frame);
                    for (int c = 1; c < C; ++c) {
                        std::vector<int> p;
                        p.reserve(static_cast<size_t>(bench_prompt_len) + 64u);
                        const int pre_len = (use_frame && shared_k == 0) ? static_cast<int>(prefix_frame.size()) : 0;
                        const int suf_len = use_frame ? static_cast<int>(suffix_frame.size()) : 0;
                        const bool apply_indep_frame = (use_frame && shared_k == 0 && pre_len + suf_len < bench_prompt_len);
                        if (shared_k > 0) {
                            p.insert(p.end(), bench_prompt.begin(), bench_prompt.begin() + shared_k);
                        } else if (apply_indep_frame) {
                            p.insert(p.end(), prefix_frame.begin(), prefix_frame.end());
                        }
                        const int eff_pre = (shared_k > 0) ? shared_k : (apply_indep_frame ? pre_len : 0);
                        const int eff_suf = (shared_k > 0)
                            ? ((use_frame && shared_k + suf_len <= bench_prompt_len) ? suf_len : 0)
                            : (apply_indep_frame ? suf_len : 0);
                        const int need_body = std::max(0, bench_prompt_len - eff_pre - eff_suf);
                        std::vector<int> q_c = tok.encode(kBatchQuestions[static_cast<size_t>(c) % kNumBQ], false);
                        std::vector<int> body;
                        body.reserve(static_cast<size_t>(need_body) + 64u);
                        if (static_cast<int>(q_c.size()) >= need_body) {
                            body.assign(q_c.begin(), q_c.begin() + need_body);
                        } else {
                            const int pad_budget = need_body - static_cast<int>(q_c.size());
                            int sec = c * 11 + 3;
                            while (static_cast<int>(body.size()) < pad_budget) {
                                std::string hdr = "### Worker " + std::to_string(c) + " Context Block " +
                                    std::to_string(sec++) + "\nEvaluate latency, memory bandwidth, cache locality, "
                                    "and correctness invariants for concurrent inference pipelines.\n\n";
                                auto seg = tok.encode(hdr, false);
                                if (seg.empty()) break;
                                for (int tid : seg) {
                                    if (tid != img_tok && !is_eos_token(tid, info.eos_token_ids)) {
                                        body.push_back(tid);
                                        if (static_cast<int>(body.size()) >= pad_budget) break;
                                    }
                                }
                            }
                            if (static_cast<int>(body.size()) > pad_budget) body.resize(static_cast<size_t>(pad_budget));
                            body.insert(body.end(), q_c.begin(), q_c.end());
                        }
                        p.insert(p.end(), body.begin(), body.end());
                        if (eff_suf > 0 && static_cast<int>(p.size()) < bench_prompt_len) {
                            const int rem = bench_prompt_len - static_cast<int>(p.size());
                            const int take = std::min(rem, eff_suf);
                            p.insert(p.end(), suffix_frame.begin(), suffix_frame.begin() + take);
                        }
                        while (static_cast<int>(p.size()) < bench_prompt_len) {
                            p.push_back(bench_prompt[p.size()]);
                        }
                        if (static_cast<int>(p.size()) > bench_prompt_len) {
                            p.resize(static_cast<size_t>(bench_prompt_len));
                        }
                        prompts[static_cast<size_t>(c)] = std::move(p);
                    }
                } else {
                    const int v_mod = std::max(1, V);
                    for (int c = 1; c < C; ++c) {
                        for (int j = shared_k; j < bench_prompt_len; ++j) {
                            int base = prompts[static_cast<size_t>(c)][static_cast<size_t>(j)];
                            int alt = (base + c * 17 + j) % v_mod;
                            for (int tries = 0; tries < v_mod && (alt == img_tok || is_eos_token(alt, info.eos_token_ids)); ++tries) {
                                alt = (alt + 1) % v_mod;
                            }
                            prompts[static_cast<size_t>(c)][static_cast<size_t>(j)] = alt;
                        }
                    }
                }
            }

            std::vector<Sampler> samplers;
            samplers.reserve(static_cast<size_t>(C));
            bool all_greedy = true;
            for (int c = 0; c < C; ++c) {
                SamplerConfig sc_c = sc;
                sc_c.seed += static_cast<uint64_t>(c);
                samplers.emplace_back(sc_c);
                if (!samplers.back().is_greedy()) {
                    all_greedy = false;
                    for (int id : prompts[static_cast<size_t>(c)]) samplers.back().observe(id);
                }
            }

            std::vector<Model::SeqId> seqs(static_cast<size_t>(C), Model::kInvalidSeq);
            struct SeqCleanup {
                Model* m;
                std::vector<Model::SeqId>& s;
                ~SeqCleanup() {
                    for (Model::SeqId id : s) {
                        if (id != Model::kInvalidSeq) m->free_seq(id);
                    }
                }
            } seq_cleanup{model.get(), seqs};

            std::vector<int> cur_toks(static_cast<size_t>(C), 0);
            int total_pf_toks = 0;
            int total_cow_reused = 0;

            const auto t_pf0 = std::chrono::steady_clock::now();
            if (shared_k == bench_prompt_len) {
                // Full prompt shared (OpenAI n=C tree rollout): prefill once, COW-fork C-1 branches.
                seqs[0] = model->alloc_seq();
                int am = 0;
                const float* lg = model->prefill_seq_chunk(
                    seqs[0], prompts[0].data(), bench_prompt_len, /*compute_logits=*/true, &am);
                total_pf_toks += bench_prompt_len;
                for (int c = 1; c < C; ++c) {
                    seqs[static_cast<size_t>(c)] = model->fork_seq(seqs[0]);
                    total_cow_reused += bench_prompt_len;
                }
                for (int c = 0; c < C; ++c) {
                    cur_toks[static_cast<size_t>(c)] = samplers[static_cast<size_t>(c)].is_greedy()
                        ? am : samplers[static_cast<size_t>(c)].sample(lg, V);
                }
            } else if (shared_k > 0) {
                // Shared system prefix of length shared_k, distinct suffixes of length (bench_prompt_len - shared_k).
                seqs[0] = model->alloc_seq();
                (void)model->prefill_seq_chunk(seqs[0], prompts[0].data(), shared_k, /*compute_logits=*/false);
                total_pf_toks += shared_k;
                for (int c = 1; c < C; ++c) {
                    seqs[static_cast<size_t>(c)] = model->fork_seq(seqs[0]);
                    total_cow_reused += shared_k;
                }
                const int suffix_len = bench_prompt_len - shared_k;
                for (int c = 0; c < C; ++c) {
                    int am = 0;
                    const float* lg = model->prefill_seq_chunk(
                        seqs[static_cast<size_t>(c)],
                        prompts[static_cast<size_t>(c)].data() + shared_k,
                        suffix_len, /*compute_logits=*/true, &am);
                    total_pf_toks += suffix_len;
                    cur_toks[static_cast<size_t>(c)] = samplers[static_cast<size_t>(c)].is_greedy()
                        ? am : samplers[static_cast<size_t>(c)].sample(lg, V);
                }
            } else {
                // Fully independent prompts.
                for (int c = 0; c < C; ++c) {
                    seqs[static_cast<size_t>(c)] = model->alloc_seq();
                    int am = 0;
                    const float* lg = model->prefill_seq_chunk(
                        seqs[static_cast<size_t>(c)],
                        prompts[static_cast<size_t>(c)].data(),
                        bench_prompt_len, /*compute_logits=*/true, &am);
                    total_pf_toks += bench_prompt_len;
                    cur_toks[static_cast<size_t>(c)] = samplers[static_cast<size_t>(c)].is_greedy()
                        ? am : samplers[static_cast<size_t>(c)].sample(lg, V);
                }
            }
            const auto t_pf1 = std::chrono::steady_clock::now();
            const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
            const double pf_tps = (pf_ms > 0.0) ? (total_pf_toks / (pf_ms / 1000.0)) : 0.0;

            std::vector<int> argmax_out(static_cast<size_t>(C), 0);
            double min_ms = 1e9, max_ms = 0.0;
            int total_emitted = 0;
            int steps = 0;
            int total_acc = 0, total_dft = 0;
            const bool use_batch_spec =
                model->supports_batch_spec() && C <= model->max_batch_spec_seqs();

            const auto t_dec0 = std::chrono::steady_clock::now();
            if (use_batch_spec) {
                std::vector<int> emitted_c(static_cast<size_t>(C), 0);
                std::vector<int> active_idx;
                active_idx.reserve(static_cast<size_t>(C));
                while (true) {
                    active_idx.clear();
                    for (int c = 0; c < C; ++c) {
                        if (emitted_c[static_cast<size_t>(c)] < gen_tokens_bench &&
                            model->seq_position(seqs[static_cast<size_t>(c)]) < info.max_seq_len) {
                            active_idx.push_back(c);
                        }
                    }
                    if (active_idx.empty()) break;

                    const int B_act = static_cast<int>(active_idx.size());
                    if (B_act == 1) {
                        const int c = active_idx[0];
                        const int rem = std::min(gen_tokens_bench - emitted_c[static_cast<size_t>(c)],
                                                 info.max_seq_len - model->seq_position(seqs[static_cast<size_t>(c)]));
                        const bool greedy = samplers[static_cast<size_t>(c)].is_greedy();
                        const bool can_solo_spec = rem >= 2 &&
                            (greedy ? model->supports_seq_mtp(seqs[static_cast<size_t>(c)])
                                    : model->supports_seq_mtp_sampled(seqs[static_cast<size_t>(c)]));
                        if (!greedy) samplers[static_cast<size_t>(c)].observe(cur_toks[static_cast<size_t>(c)]);
                        StepStats ds{};
                        if (can_solo_spec) {
                            std::vector<int> out_b;
                            model->set_max_spec_tokens(rem);
                            if (greedy) {
                                model->forward_seq_mtp_greedy(seqs[static_cast<size_t>(c)], cur_toks[static_cast<size_t>(c)], out_b, &ds);
                            } else {
                                model->forward_seq_mtp_sampled(seqs[static_cast<size_t>(c)], cur_toks[static_cast<size_t>(c)], samplers[static_cast<size_t>(c)], out_b, &ds);
                            }
                            model->set_max_spec_tokens(0);
                            if (out_b.empty()) break;
                            cur_toks[static_cast<size_t>(c)] = out_b.back();
                            emitted_c[static_cast<size_t>(c)] += static_cast<int>(out_b.size());
                            total_emitted += static_cast<int>(out_b.size());
                            total_acc += ds.mtp_accepted;
                            total_dft += ds.mtp_drafted;
                        } else {
                            int am = 0;
                            const float* lg = model->forward_batch_decode(
                                &seqs[static_cast<size_t>(c)], &cur_toks[static_cast<size_t>(c)], 1,
                                /*want_logits=*/!greedy, &am, &ds);
                            cur_toks[static_cast<size_t>(c)] = greedy ? am : samplers[static_cast<size_t>(c)].sample(lg, V);
                            emitted_c[static_cast<size_t>(c)] += 1;
                            total_emitted += 1;
                        }
                        ++steps;
                        min_ms = std::min(min_ms, ds.gpu_ms);
                        max_ms = std::max(max_ms, ds.gpu_ms);
                    } else {
                        std::vector<Model::SeqId> a_seqs(static_cast<size_t>(B_act));
                        std::vector<int> a_toks(static_cast<size_t>(B_act));
                        std::vector<Sampler*> a_samplers(static_cast<size_t>(B_act), nullptr);
                        std::vector<int> a_max(static_cast<size_t>(B_act), 1);
                        for (int b = 0; b < B_act; ++b) {
                            const int c = active_idx[static_cast<size_t>(b)];
                            a_seqs[static_cast<size_t>(b)] = seqs[static_cast<size_t>(c)];
                            a_toks[static_cast<size_t>(b)] = cur_toks[static_cast<size_t>(c)];
                            if (!samplers[static_cast<size_t>(c)].is_greedy()) {
                                samplers[static_cast<size_t>(c)].observe(cur_toks[static_cast<size_t>(c)]);
                                a_samplers[static_cast<size_t>(b)] = &samplers[static_cast<size_t>(c)];
                            }
                            a_max[static_cast<size_t>(b)] = std::min(
                                gen_tokens_bench - emitted_c[static_cast<size_t>(c)],
                                info.max_seq_len - model->seq_position(seqs[static_cast<size_t>(c)]));
                        }
                        std::vector<std::vector<int>> out_b(static_cast<size_t>(B_act));
                        StepStats ds{};
                        model->forward_batch_spec(
                            a_seqs.data(), a_toks.data(), a_samplers.data(),
                            a_max.data(), B_act, out_b.data(), &ds);
                        bool any_progress = false;
                        for (int b = 0; b < B_act; ++b) {
                            const int c = active_idx[static_cast<size_t>(b)];
                            if (!out_b[static_cast<size_t>(b)].empty()) {
                                cur_toks[static_cast<size_t>(c)] = out_b[static_cast<size_t>(b)].back();
                                emitted_c[static_cast<size_t>(c)] += static_cast<int>(out_b[static_cast<size_t>(b)].size());
                                total_emitted += static_cast<int>(out_b[static_cast<size_t>(b)].size());
                                any_progress = true;
                            }
                        }
                        if (!any_progress) break;
                        total_acc += ds.mtp_accepted;
                        total_dft += ds.mtp_drafted;
                        ++steps;
                        min_ms = std::min(min_ms, ds.gpu_ms);
                        max_ms = std::max(max_ms, ds.gpu_ms);
                    }
                }
            } else {
                for (int i = 0; i < gen_tokens_bench && model->seq_position(seqs[0]) < info.max_seq_len; ++i) {
                    if (!all_greedy) {
                        for (int c = 0; c < C; ++c) samplers[static_cast<size_t>(c)].observe(cur_toks[static_cast<size_t>(c)]);
                    }
                    StepStats ds{};
                    const float* batch_lg = model->forward_batch_decode(
                        seqs.data(), cur_toks.data(), C, /*want_logits=*/!all_greedy, argmax_out.data(), &ds);
                    for (int c = 0; c < C; ++c) {
                        cur_toks[static_cast<size_t>(c)] = samplers[static_cast<size_t>(c)].is_greedy()
                            ? argmax_out[static_cast<size_t>(c)]
                            : samplers[static_cast<size_t>(c)].sample(batch_lg + static_cast<size_t>(c) * static_cast<size_t>(V), V);
                    }
                    total_emitted += C;
                    ++steps;
                    min_ms = std::min(min_ms, ds.gpu_ms);
                    max_ms = std::max(max_ms, ds.gpu_ms);
                }
            }
            const auto t_dec1 = std::chrono::steady_clock::now();
            const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
            const double agg_tps = (dec_ms > 0.0) ? (total_emitted / (dec_ms / 1000.0)) : 0.0;
            const double per_stream_tps = agg_tps / static_cast<double>(C);

            std::printf(
                "Benchmark (%s, %s)\n"
                "  Batch:   concurrency=%d | shared_prefix=%d tok (COW reused=%d tok)%s\n"
                "  Prompt:  %d tok/stream (%s)\n"
                "  Memory:  weights=%.2f GB (mmap) | cache+spec=%.2f GB\n"
                "  Load:    %.1f ms\n"
                "  Prefill: %d new tok in %.1f ms (%.1f tok/s | effective %.1f tok/s incl. COW)\n"
                "  Decode:  %d tok (%d streams, %d %s) in %.1f ms (%.2f tok/s aggregate | %.2f tok/s/stream | avg %.2f ms/%s | min %.2f ms | max %.2f ms)\n",
                info.arch.c_str(), info.quant_desc.c_str(),
                C, shared_k, total_cow_reused, use_batch_spec ? " | batched-spec" : "",
                bench_prompt_len, prompt_mode,
                info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
                info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                info.load_time_ms,
                total_pf_toks, pf_ms, pf_tps,
                (pf_ms > 0.0) ? ((total_pf_toks + total_cow_reused) / (pf_ms / 1000.0)) : 0.0,
                total_emitted, C, steps, use_batch_spec ? "rounds" : "steps", dec_ms, agg_tps, per_stream_tps,
                dec_ms / std::max(1, steps), use_batch_spec ? "round" : "step", (steps > 0 ? min_ms : 0.0), max_ms
            );
            if (use_batch_spec && total_dft > 0) {
                const double acc_pct = 100.0 * static_cast<double>(total_acc) / static_cast<double>(total_dft);
                const double tok_per_rnd_stream = static_cast<double>(total_emitted) / static_cast<double>(std::max(1, steps) * C);
                std::printf("  Spec:    accepted=%d/%d (%.1f%%) | %.2f tok/round/stream (%d rounds)\n",
                            total_acc, total_dft, acc_pct, tok_per_rnd_stream, steps);
            }
            return 0;
        }

        Sampler sampler(sc);
        const bool use_greedy = sampler.is_greedy();
        if (!use_greedy) {
            for (int id : bench_prompt) sampler.observe(id);
        }

        StepStats pf{};
        int tok_id = 0;
        const auto t_pf0 = std::chrono::steady_clock::now();
        if (use_greedy) {
            model->forward(bench_prompt.data(), bench_prompt_len, &tok_id, &pf);
        } else {
            const float* logits = model->forward(bench_prompt.data(), bench_prompt_len, nullptr, &pf);
            tok_id = sampler.sample(logits, info.vocab_size);
        }
        const auto t_pf1 = std::chrono::steady_clock::now();
        const double pf_wall_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        // Defect 52 (M0): report client-visible wall time for prefill tok/s, not GPU-only ms.
        const double pf_tps = (pf_wall_ms > 0.0)
            ? (static_cast<double>(bench_prompt.size()) / (pf_wall_ms / 1000.0)) : 0.0;

        auto t0 = std::chrono::steady_clock::now();
        double min_ms = 1e9, max_ms = 0.0;
        int emitted = 0, rounds = 0, total_acc = 0, total_dft = 0;
        if (use_greedy) {
            if (model->has_mtp()) {
                std::vector<int> batch;
                while (emitted < gen_tokens_bench && model->position() < info.max_seq_len) {
                    model->set_max_spec_tokens(gen_tokens_bench - emitted);
                    batch.clear();
                    StepStats ds{};
                    model->forward_mtp_greedy(tok_id, batch, &ds);
                    if (batch.empty()) break;
                    tok_id = batch.back();
                    emitted += static_cast<int>(batch.size());
                    total_acc += ds.mtp_accepted;
                    total_dft += ds.mtp_drafted;
                    ++rounds;
                    min_ms = std::min(min_ms, ds.gpu_ms);
                    max_ms = std::max(max_ms, ds.gpu_ms);
                }
                model->set_max_spec_tokens(0);
            } else {
                for (int i = 0; i < gen_tokens_bench && model->position() < info.max_seq_len; ++i) {
                    StepStats ds{};
                    tok_id = model->forward_greedy(tok_id, &ds);
                    ++emitted;
                    ++rounds;
                    min_ms = std::min(min_ms, ds.gpu_ms);
                    max_ms = std::max(max_ms, ds.gpu_ms);
                }
            }
        } else if (model->supports_mtp_sampled()) {
            std::vector<int> batch;
            while (emitted < gen_tokens_bench && model->position() < info.max_seq_len) {
                sampler.observe(tok_id);
                model->set_max_spec_tokens(gen_tokens_bench - emitted);
                batch.clear();
                StepStats ds{};
                model->forward_mtp_sampled(tok_id, sampler, batch, &ds);
                if (batch.empty()) break;
                tok_id = batch.back();
                emitted += static_cast<int>(batch.size());
                total_acc += ds.mtp_accepted;
                total_dft += ds.mtp_drafted;
                ++rounds;
                min_ms = std::min(min_ms, ds.gpu_ms);
                max_ms = std::max(max_ms, ds.gpu_ms);
            }
            model->set_max_spec_tokens(0);
        } else {
            for (int i = 0; i < gen_tokens_bench && model->position() < info.max_seq_len; ++i) {
                sampler.observe(tok_id);
                StepStats ds{};
                const float* lg = model->forward(&tok_id, 1, nullptr, &ds);
                tok_id = sampler.sample(lg, info.vocab_size);
                ++emitted;
                ++rounds;
                min_ms = std::min(min_ms, ds.gpu_ms);
                max_ms = std::max(max_ms, ds.gpu_ms);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double dec_tps = (dec_ms > 0.0) ? (emitted / (dec_ms / 1000.0)) : 0.0;

        std::printf(
            "Benchmark (%s, %s)\n"
            "  Prompt:  %d tok (%s)\n"
            "  Memory:  weights=%.2f GB (mmap) | cache+spec=%.2f GB\n"
            "  Load:    %.1f ms\n"
            "  Prefill: %d tok in %.1f ms wall (%.1f tok/s | gpu %.1f ms)\n"
            "  Decode:  %d tok in %.1f ms (%.2f tok/s | avg %.2f ms/tok | min %.2f ms/rnd | max %.2f ms/rnd)\n",
            info.arch.c_str(), info.quant_desc.c_str(),
            bench_prompt_len, prompt_mode,
            info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
            info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
            info.load_time_ms,
            bench_prompt_len, pf_wall_ms, pf_tps, pf.gpu_ms,
            emitted, dec_ms, dec_tps, dec_ms / std::max(1, emitted),
            (rounds > 0 ? min_ms : 0.0), max_ms
        );
        if (total_dft > 0) {
            std::printf(
                "  Spec:    accepted=%d/%d (%.1f%%) | %.2f tok/round (%d rounds)\n",
                total_acc, total_dft, 100.0 * total_acc / total_dft,
                static_cast<double>(emitted) / std::max(1, rounds), rounds
            );
        }
        if (!use_greedy) {
            std::printf(
                "  Sampler: temp=%.2f | top_k=%d | top_p=%.2f | presence=%.2f | seed=%llu\n",
                sc.temperature, sc.top_k, sc.top_p, sc.presence_penalty,
                static_cast<unsigned long long>(sc.seed)
            );
        }

        if (!cache_dir.empty() && bench_prompt.size() >= 2) {
            PrefixCacheManager pcm(cache_dir, cache_max_bytes);
            model->reset();
            std::vector<int> prefix(bench_prompt.begin(), bench_prompt.end() - 1);
            model->forward(prefix.data(), static_cast<int>(prefix.size()));
            auto ts0 = std::chrono::steady_clock::now();
            pcm.save(*model, prefix);
            model->wait_pending_save();
            auto ts1 = std::chrono::steady_clock::now();
            double save_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            model->reset();
            std::vector<int> restored;
            auto tr0 = std::chrono::steady_clock::now();
            int n_rest = pcm.try_restore(*model, bench_prompt, restored);
            auto tr1 = std::chrono::steady_clock::now();
            double rest_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            const int tail_toks = static_cast<int>(bench_prompt.size()) - n_rest;
            StepStats tail_st{};
            int tail_tok = 0;
            const auto tt0 = std::chrono::steady_clock::now();
            model->forward(bench_prompt.data() + n_rest, tail_toks, &tail_tok, &tail_st);
            const auto tt1 = std::chrono::steady_clock::now();
            const double tail_wall_ms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
            std::printf(
                "  Cache:   saved %zu tok in %.1f ms | restored %d tok in %.1f ms + %d-tok %.1f ms wall = %.1f ms cached TTFT\n",
                prefix.size(), save_ms, n_rest, rest_ms, tail_toks, tail_wall_ms, rest_ms + tail_wall_ms
            );
        }
        return 0;
    }
}

} // namespace mi
