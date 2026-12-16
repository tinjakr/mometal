#pragma once

// Shared pure-C++20 speculative decoding runner utilities:
// - SuffixStreamState: zero-GPU multi-round suffix continuation stream
// - Lossless linear acceptance helpers for greedy & sampled (PLD/MTP) verification
// Shared by Qwen4Model and Qwen38Model so exact EOS / bonus / rollback semantics stay in lockstep.

#include "../core/sampler.hpp"
#include "../core/suffix_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mi::spec {

struct LinearVerifyOutcome {
    int  accepted = 0;
    bool hit_eos  = false;
};

inline bool is_eos_id(int tok, const std::vector<int>& eos_ids) noexcept {
    return std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end();
}

// Greedy linear verification over k draft tokens in `verify_tokens[1..k]` against GPU `argmax_ids[0..k]`.
// Appends accepted tokens plus bonus/correction token into `out_tokens` (stopping on accepted EOS).
inline LinearVerifyOutcome verify_greedy_linear(
    int k,
    const int* verify_tokens,
    const uint32_t* argmax_ids,
    const std::vector<int>& eos_ids,
    std::vector<int>& out_tokens)
{
    LinearVerifyOutcome out{};
    bool stopped = false;
    for (int j = 0; j < k; ++j) {
        const int tok = static_cast<int>(argmax_ids[j]);
        out_tokens.push_back(tok);
        if (verify_tokens[j + 1] != tok) {
            if (is_eos_id(tok, eos_ids)) out.hit_eos = true;
            stopped = true;
            break;
        }
        if (is_eos_id(tok, eos_ids)) {
            out.hit_eos = true;
            stopped = true;
            break;
        }
        ++out.accepted;
    }
    if (!stopped) {
        const int bonus = static_cast<int>(argmax_ids[k]);
        out_tokens.push_back(bonus);
        if (is_eos_id(bonus, eos_ids)) out.hit_eos = true;
    }
    return out;
}

// Lossless sampled verification for deterministic drafts (PLD / MTP) using GPU-compacted candidates
// with lazy fallback to full logits via `lazy_row_logits(row_idx)`.
template <typename LazyLogitsFn>
inline LinearVerifyOutcome verify_sampled_deterministic_linear(
    int k,
    const int* verify_tokens,
    Sampler& sampler,
    const LogitCand* all_cands,
    const uint32_t* cand_cnts,
    uint32_t max_cands,
    int vocab_size,
    LazyLogitsFn&& lazy_row_logits,
    const std::vector<int>& eos_ids,
    std::vector<int>& out_tokens)
{
    LinearVerifyOutcome out{};
    bool stopped = false;
    for (; out.accepted < k; ++out.accepted) {
        const int d = verify_tokens[out.accepted + 1];
        bool ok = false;
        const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(out.accepted) * max_cands) : nullptr;
        const uint32_t cnt = cand_cnts ? cand_cnts[out.accepted] : 0u;
        const int t = sampler.sample_or_accept_draft_dist(
            gc, cnt, all_cands ? max_cands : 0u, lazy_row_logits(out.accepted), vocab_size, d, nullptr, ok);
        out_tokens.push_back(t);
        if (!ok) {
            if (is_eos_id(t, eos_ids)) out.hit_eos = true;
            stopped = true;
            break;
        }
        if (is_eos_id(d, eos_ids)) {
            out.hit_eos = true;
            stopped = true;
            break;
        }
        sampler.observe(d);
    }
    if (!stopped) {
        const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(k) * max_cands) : nullptr;
        const uint32_t cnt = cand_cnts ? cand_cnts[k] : 0u;
        const int bonus = gc
            ? sampler.sample_from_cands(gc, cnt, max_cands, lazy_row_logits(k), vocab_size)
            : sampler.sample(lazy_row_logits(k), vocab_size);
        out_tokens.push_back(bonus);
        if (is_eos_id(bonus, eos_ids)) out.hit_eos = true;
    }
    return out;
}

// Multi-round suffix continuation stream state (shared between Qwen4 and Qwen3.8).
struct SuffixStreamState {
    int buf[SuffixBranch::MAX_CONT] = {};
    int pos = 0;
    int len = 0;
    int expect_anchor = -1;

    void reset() noexcept {
        pos = 0;
        len = 0;
        expect_anchor = -1;
    }

    // Attempts to populate up to `max_k` draft tokens from an active suffix continuation matching `anchor_token`.
    // Returns number of draft tokens written to `out_drafts[0..n-1]` (0 on miss).
    int try_continue(int anchor_token, int max_k, int* out_drafts) const noexcept {
        if (expect_anchor != anchor_token || pos >= len || max_k <= 0 || out_drafts == nullptr) return 0;
        const int avail = std::min(len - pos, max_k);
        for (int j = 0; j < avail; ++j) out_drafts[j] = buf[pos + j];
        return avail;
    }

    // Loads a fresh suffix match continuation; copies `cont[0..cont_len-1]` into `buf`.
    void load(const int* cont, int cont_len) noexcept {
        const int n = std::clamp(cont_len, 0, static_cast<int>(SuffixBranch::MAX_CONT));
        for (int i = 0; i < n; ++i) buf[i] = cont[i];
        pos = 0;
        len = n;
        expect_anchor = -1;
    }

    // Advances stream after a verify round of `k` drafts with `accepted` matches and `bonus_tok`.
    void advance_after_round(bool from_stream, int k, int accepted, bool hit_eos,
                             int bonus_tok, const std::vector<int>& eos_ids) noexcept {
        if (from_stream && accepted == k && !hit_eos && !is_eos_id(bonus_tok, eos_ids) &&
            (pos + k) < len && bonus_tok == buf[pos + k]) {
            pos += k + 1;
            expect_anchor = bonus_tok;
        } else {
            reset();
        }
    }
};

} // namespace mi::spec
