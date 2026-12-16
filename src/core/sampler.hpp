#pragma once

#include "mometal_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace mi {

// ============================================================================
// Philox-4x32-10 counter-based generator for per-position Gumbel draws
// ============================================================================
// Returns a uniform double U = (u52 + 0.5) / 2^52 in [2^-53, 1 - 2^-53], so U is never 0 or 1.
inline double philox4x32_10_u53(uint32_t token_id, uint64_t seq_pos, uint64_t seed) noexcept {
    uint32_t c0 = token_id;
    uint32_t c1 = static_cast<uint32_t>(seq_pos & 0xFFFFFFFFull);
    uint32_t c2 = static_cast<uint32_t>(seq_pos >> 32u);
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
    constexpr uint64_t M0 = 0xD2511F53ull;
    constexpr uint64_t M1 = 0xCD9E8D57ull;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = M0 * static_cast<uint64_t>(c0);
        const uint64_t p1 = M1 * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    // A 52-bit integer plus 0.5 is exactly representable in binary64, so the result is computed
    // without rounding and lies in [2^-53, 1 - 2^-53].
    const uint64_t u52 =
        ((static_cast<uint64_t>(c0) << 20u) ^ (static_cast<uint64_t>(c1) >> 12u)) &
        ((1ull << 52u) - 1ull);
    return (static_cast<double>(u52) + 0.5) * (1.0 / 4503599627370496.0);
}

// Standard Gumbel(0, 1) draw keyed by (token_id, seq_pos, seed). It keeps no state.
inline double philox_gumbel_clock(uint32_t token_id, uint64_t seq_pos, uint64_t seed) noexcept {
    const double u = philox4x32_10_u53(token_id, seq_pos, seed);
    return -std::log(-std::log(u));
}

struct SamplerConfig {
    float temperature = 0.0f;      // 0.0 = greedy
    int   top_k = 40;
    float top_p = 0.95f;
    float presence_penalty = 0.0f;
    float repeat_penalty = 1.0f;
    uint64_t seed = 42;
};

struct DraftDist {
    uint32_t count;
    uint32_t sampled_id;
    float    sampled_q;
    float    q_top1;
    uint32_t alt_id[3];
    uint32_t alt_count;
    LogitCand cands[256];
};
static_assert(sizeof(DraftDist) == 2080u, "DraftDist ABI must remain 2080 bytes");

// Output of Sampler::solve_canot2_marginal for the 2-draft without-replacement scheme (CanOT-2).
struct CanOt2Marginal {
    static constexpr uint32_t MAX_SUPP = 256u;
    uint32_t count = 0;
    int      ids[MAX_SUPP];
    double   w[MAX_SUPP];      // Selection weights w(u) > 0
    double   q_is[MAX_SUPP];   // Induced marginal q_IS(u) = sum_{v!=u} P_pair(u,v) * w(u)/(w(u)+w(v))
    double   total_q = 0.0;    // Unnormalized positive mass of q over the valid support
    bool     valid = false;    // True iff >= 2 distinct positive support tokens with 1 - q(u) > 1e-12

    inline int find_index(int tok) const noexcept {
        // ids[0..count-1] are sorted ascending, so a binary search finds tok.
        uint32_t lo = 0u, hi = count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (ids[mid] < tok) lo = mid + 1u;
            else hi = mid;
        }
        return (lo < count && ids[lo] == tok) ? static_cast<int>(lo) : -1;
    }

    inline double lookup_q_is(int tok) const noexcept {
        const int idx = find_index(tok);
        return (idx >= 0) ? q_is[idx] : 0.0;
    }
};

// Result of Sampler::verify_linear_block.
struct LinearBlockVerifyResult {
    int  accepted_count = 0;      // Number of accepted draft tokens in [0..K]
    int  bonus_token = 0;         // Bonus token at position `accepted_count`
    bool stopped_at_eos = false;  // True iff bonus_token is EOS
};

// Online per-depth calibrator of the draft inverse temperature beta_d in [0.70, 1.35].
// Clipped subgradient ascent on the acceptance alpha_d(beta) = sum_v min(p_d(v), q_{d,beta}(v)).
// Runs on the CPU.
struct OnlineTempCalibrator {
    static constexpr int MAX_DEPTH = 16;
    float beta[MAX_DEPTH];
    float min_beta = 0.70f;
    float max_beta = 1.35f;

    OnlineTempCalibrator() { reset(); }

    void reset(float init_beta = 1.0f) {
        const float b = std::clamp(init_beta, min_beta, max_beta);
        for (int d = 0; d < MAX_DEPTH; ++d) beta[d] = b;
    }

    inline float get(int depth) const noexcept {
        if (depth < 0) return 1.0f;
        return beta[depth < MAX_DEPTH ? depth : (MAX_DEPTH - 1)];
    }

    // Writes q_beta(v) proportional to q(v)^beta over the merged positive support of `q_in`.
    // If beta != 1.0, `sampled_id` was not drawn from `q_out`: the caller must resample it or not reuse it.
    static void apply_beta_rescaling(const DraftDist& q_in, float b, DraftDist& q_out) {
        q_out = q_in;
        const uint32_t qn = (q_in.count <= 256u) ? q_in.count : 256u;
        if (qn == 0u || std::fabs(b - 1.0f) < 1e-4f) return;

        struct Entry { int id; double w; };
        Entry tmp[256];
        uint32_t n = 0u;
        for (uint32_t i = 0; i < qn; ++i) {
            const double v = static_cast<double>(q_in.cands[i].val);
            const int id = static_cast<int>(q_in.cands[i].id);
            if (id < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
            tmp[n++] = Entry{id, v};
        }
        if (n == 0u) return;

        std::sort(tmp, tmp + n, [](const Entry& a, const Entry& c) { return a.id < c.id; });
        uint32_t m = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
            else tmp[m++] = tmp[i];
        }

        double max_log = -1e300;
        double log_w[256];
        const double bd = static_cast<double>(b);
        for (uint32_t i = 0; i < m; ++i) {
            log_w[i] = bd * std::log(std::max(tmp[i].w, 1e-30));
            if (log_w[i] > max_log) max_log = log_w[i];
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            tmp[i].w = std::exp(log_w[i] - max_log);
            sum += tmp[i].w;
        }
        if (!(sum > 0.0)) return;
        const double inv = 1.0 / sum;
        for (uint32_t i = 0; i < m; ++i) tmp[i].w *= inv;

        std::sort(tmp, tmp + m, [](const Entry& a, const Entry& c) { return a.w > c.w; });
        q_out.count = m;
        q_out.q_top1 = static_cast<float>(tmp[0].w);
        q_out.alt_count = 0u;
        for (uint32_t i = 0; i < m; ++i) {
            q_out.cands[i] = LogitCand{static_cast<float>(tmp[i].w), static_cast<uint32_t>(tmp[i].id)};
            if (i > 0u && q_out.alt_count < 3u) {
                q_out.alt_id[q_out.alt_count++] = static_cast<uint32_t>(tmp[i].id);
            }
            if (tmp[i].id == static_cast<int>(q_out.sampled_id)) {
                q_out.sampled_q = static_cast<float>(tmp[i].w);
            }
        }
    }

    // One subgradient ascent step on the acceptance alpha_d(beta) = sum_v min(p_d(v), q_{d,beta}(v)).
    void update_depth(
        int depth,
        const int* p_ids,
        const double* p_vals,
        size_t p_n,
        const DraftDist& q_raw,
        float lr = 0.04f
    ) {
        if (depth < 0 || depth >= MAX_DEPTH || !p_ids || !p_vals || p_n == 0u) return;
        const uint32_t qn = (q_raw.count <= 256u) ? q_raw.count : 256u;
        if (qn < 2u) return;

        struct Entry { int id; double w; };
        Entry tmp[256];
        uint32_t n = 0u;
        double q_sum = 0.0;
        for (uint32_t i = 0; i < qn; ++i) {
            const double v = static_cast<double>(q_raw.cands[i].val);
            const int id = static_cast<int>(q_raw.cands[i].id);
            if (id < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
            tmp[n++] = Entry{id, v};
            q_sum += v;
        }
        if (n < 2u || !(q_sum > 0.0)) return;
        std::sort(tmp, tmp + n, [](const Entry& a, const Entry& c) { return a.id < c.id; });
        uint32_t m = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
            else tmp[m++] = tmp[i];
        }
        if (m < 2u) return;

        const double bd = static_cast<double>(beta[depth]);
        double l_raw[256];
        double qb[256];
        double max_bl = -1e300;
        for (uint32_t i = 0; i < m; ++i) {
            l_raw[i] = std::log(std::max(tmp[i].w / q_sum, 1e-12));
            const double bl = bd * l_raw[i];
            if (bl > max_bl) max_bl = bl;
        }
        double z = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            qb[i] = std::exp(bd * l_raw[i] - max_bl);
            z += qb[i];
        }
        if (!(z > 0.0)) return;
        const double inv_z = 1.0 / z;
        double mean_l = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            qb[i] *= inv_z;
            mean_l += qb[i] * l_raw[i];
        }

        auto lookup_p = [&](int tok) -> double {
            for (size_t j = 0; j < p_n; ++j) {
                if (p_ids[j] == tok) return p_vals[j];
            }
            return 0.0;
        };

        double grad = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            if (qb[i] < lookup_p(tmp[i].id)) {
                grad += qb[i] * (l_raw[i] - mean_l);
            }
        }
        if (!std::isfinite(grad)) return;
        // Clamp the per-step shift for stability.
        const float step = std::clamp(lr * static_cast<float>(grad), -0.05f, 0.05f);
        beta[depth] = std::clamp(beta[depth] + step, min_beta, max_beta);
    }
};

// Persistent heap-allocated scratch arena reused across speculative verification steps (0 allocs/step).
struct VerifyArena {
    struct MergedQ {
        int      ids[257];
        double   probs[257];
        uint32_t count   = 0u;
        bool     is_det  = true;
        int      det_tok = -1;

        inline double lookup(int tok) const noexcept {
            if (is_det) return (tok == det_tok) ? 1.0 : 0.0;
            uint32_t lo = 0u, hi = count;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (ids[mid] < tok) lo = mid + 1u;
                else hi = mid;
            }
            return (lo < count && ids[lo] == tok) ? probs[lo] : 0.0;
        }
    };

    std::vector<uint8_t>             obs_added;
    std::vector<std::vector<int>>    p_ids;
    std::vector<std::vector<double>> p_vals;
    std::vector<double>              b;
    std::vector<double>              rem;
    std::vector<MergedQ>             qs;
    std::vector<int>                 scratch_ids;
    std::vector<double>              scratch_probs;

    void ensure_depth(size_t L) {
        if (obs_added.size() < L) obs_added.resize(L, 0u);
        if (p_ids.size() < L) p_ids.resize(L);
        if (p_vals.size() < L) p_vals.resize(L);
        if (b.size() < L + 1u) b.resize(L + 1u, 1.0);
        if (qs.size() < L) qs.resize(L);
    }
};

class Sampler {
public:
    explicit Sampler(SamplerConfig cfg = {});
    ~Sampler();
    Sampler(const Sampler&);
    Sampler& operator=(const Sampler&);
    Sampler(Sampler&&) noexcept;
    Sampler& operator=(Sampler&&) noexcept;

    void reset(uint64_t seed = 42);
    void observe(int token);
    int sample(const float* logits, int vocab_size);

    // Sample from GPU-compacted candidates. Falls back to the full logits if cand_cnt > max_cands.
    int sample_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
                          const float* full_logits, int vocab_size);

    // Leviathan speculative rejection sampling for a draft token sampled from q(x).
    // Accepts `draft_tok` with probability min(1, p(draft_tok) / q(draft_tok));
    // otherwise samples from the residual distribution norm(max(0, p(y) - q(y))).
    // Uses GPU-compacted target candidates when cand_cnt <= max_cands.
    int sample_or_accept_draft_dist(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        int draft_tok, const DraftDist* draft_dist, bool& accepted
    );

    // SpecInfer multi-child verification of one tree node.
    // Tests child_toks[0] against q0 = child0_dist (or delta if nullptr), then tests distinct
    // backup children child_toks[1..num_children-1] in order against the residual p'(x).
    // Returns the emitted token. chosen_child is the accepted child index, or -1 if all were rejected.
    int verify_tree_node_dist(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        const int* child_toks, int num_children,
        const DraftDist* child0_dist, int& chosen_child
    );

    // Gumbel-max draw over the filtered target support, with Philox noise keyed by (token, seq_pos,
    // gumbel_seed). Equal keys give equal noise, so draws at the same position on different branches are coupled.
    int sample_gumbel_clock(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        uint64_t seq_pos
    );

    // Sample from the conditional draft distribution q(. | not in excluded[0..num_excluded-1]).
    // Used for Kantorovich negative coupling, where excluded holds the deterministic siblings S.
    // If reuse_sampled_if_disjoint is true and q.sampled_id has positive mass in q and is not excluded,
    // returns q.sampled_id. For sampled_id ~ q this is rejection sampling onto V \ excluded.
    // Returns the sampled token id, or -1 if the mass of q outside excluded is <= 1e-11.
    int sample_draft_conditional(
        const DraftDist& q,
        const int* excluded, int num_excluded,
        float& out_q_cond,
        bool reuse_sampled_if_disjoint = false
    );

    // Kantorovich-hybrid (KH-K) proposal generator for width K >= 1 on `DraftDist q`.
    // Selects up to K-1 distinct deterministic modes S (optional extra_det_toks first, then the top modes of q)
    // and one stochastic branch X_K ~ q(. | not in S), reusing q.sampled_id when it is not in S.
    // Verify the result with verify_tree_node_kantorovich(). Its acceptance probability is
    //   sum_{s in S} p(s) + sum_{v not in S} min(p(v), q(v)/(1 - sum_{s in S} q(s))).
    void prepare_kh_proposals(
        const DraftDist& q,
        int width_k,
        const int* extra_det_toks, int num_extra_det,
        int* out_det_toks, int& out_num_det,
        int& out_stoch_tok, float& out_stoch_q,
        bool& out_stoch_reused_sampled,
        bool reuse_sampled_if_disjoint = true
    );

    // Kantorovich negative-coupling verifier.
    // Expects child_toks[0] drawn from q_{\setminus S} = q_1(. | not in S) and deterministic children
    // S = {child_toks[1..num_children-1]}.
    // Acceptance probability: sum_{s in S} p(s) + sum_{v not in S} min(p(v), q_1(v)/(1 - sum_{s in S} q_1(s))).
    int verify_tree_node_kantorovich(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        const int* child_toks, int num_children,
        const DraftDist* draft_dist, int& chosen_child
    );

    // Proposal generator for the 2-draft without-replacement (WoR) scheme, CanOT-2.
    // Draws an ordered WoR pair (X_1, X_2) from q(. | not in excluded): X_1 ~ q_{\setminus S},
    // then X_2 ~ q_{\setminus (S U {X_1})}. Reuses q.sampled_id for X_1 iff reuse_sampled_for_x1 is true
    // and q.sampled_id has positive mass and is not in excluded.
    // Returns true iff 2 distinct positive-mass proposals were drawn, false if the support has fewer than 2 tokens.
    bool prepare_canot2_proposals(
        const DraftDist& q,
        int& out_x1,
        int& out_x2,
        float& out_q1,
        float& out_q2_cond,
        const int* excluded = nullptr,
        int num_excluded = 0,
        bool reuse_sampled_for_x1 = true
    );

    // CanOT-2 fixed-point solver. Computes positive selection weights w(u) with up to max_iters ratio
    // steps (at most 4 when the support exceeds 64 tokens), then evaluates the induced marginal q_IS(u)
    // in closed form from the final w, so q_IS matches w even if the iteration has not converged.
    static void solve_canot2_marginal(
        const int* p_ids,
        const double* p_vals,
        size_t p_keep,
        const DraftDist& q,
        CanOt2Marginal& out,
        const int* excluded = nullptr,
        int num_excluded = 0,
        int max_iters = 10
    );

    // CanOT-2 single-node verifier.
    // Expects child_toks[0..1] to be the WoR pair (X_1, X_2) from draft_dist(. | not in S)
    // and optional child_toks[2..num_children-1] to be deterministic siblings S.
    // Returns the emitted token. chosen_child is the index of the child it matches, or -1 for a bonus token.
    int verify_tree_node_canot2(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        const int* child_toks, int num_children,
        const DraftDist* draft_dist, int& chosen_child
    );

    // Block verification of a depth-K draft chain (Sun et al. 2024, Algorithm 2).
    // A later ratio p_j(x_j)/q_j(x_j) > 1 can offset an earlier budget b_i < 1.
    // The chain is cut at the first draft EOS.
    LinearBlockVerifyResult verify_linear_block(
        int K,
        const int* draft_toks,
        const DraftDist* draft_dists,
        const float* const* logits_rows,
        int vocab_size,
        const LogitCand* const* gpu_cands_rows = nullptr,
        const uint32_t* gpu_cand_counts = nullptr,
        uint32_t max_cands = 0,
        bool observe_tokens = false,
        int eos_token_id = -1
    );

    // Extract the filtered target distribution (temperature, top-k, top-p and active penalties applied)
    // into caller-supplied vectors, which can be reused across calls to avoid reallocation.
    // Returns the keep count. out_probs is renormalized in double precision.
    size_t extract_target_distribution(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        std::vector<int>& out_ids,
        std::vector<double>& out_probs
    );

    // Sample a token from an already-extracted, normalized distribution (ids[0..n-1], probs[0..n-1]).
    int sample_from_dist(const int* ids, const double* probs, size_t n);

    // Gumbel-max sample from an already-extracted distribution, with Philox noise keyed by seq_pos.
    int sample_gumbel_clock_from_dist(
        const int* ids, const double* probs, size_t n, uint64_t seq_pos
    ) const;

    // Uniform [0, 1) draw from the sampler's PRNG. Used by verify_wide_dag_btv.
    double uniform01();

    // Reversible observation helpers for tree traversal with penalties: observe on descend, unobserve on reject.
    bool has_penalties() const noexcept {
        return cfg_.presence_penalty != 0.0f || cfg_.repeat_penalty != 1.0f;
    }
    bool observe_reversible(int token);
    void unobserve_reversible(int token, bool was_new);

    const SamplerConfig& config() const { return cfg_; }
    const std::vector<int>& seen_tokens() const noexcept { return seen_tokens_; }
    uint64_t seen_epoch() const noexcept { return seen_epoch_; }
    uint64_t instance_id() const noexcept { return instance_id_; }
    uint64_t next_seed() { return rng_(); }
    uint64_t gumbel_seed() const { return gumbel_seed_; }
    float compact_margin() const;

    bool is_greedy() const {
        return (cfg_.temperature <= 0.0f || cfg_.top_p == 0.0f) &&
               cfg_.presence_penalty == 0.0f && cfg_.repeat_penalty == 1.0f;
    }

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
    uint64_t gumbel_seed_ = 42;
    uint64_t instance_id_ = 0;
    uint64_t seen_epoch_ = 0;
    std::vector<uint64_t> seen_bits_;
    std::vector<int> seen_tokens_;
    std::vector<std::pair<float, int>> cands_;
    std::vector<double> probs_;
    std::unique_ptr<VerifyArena> arena_;

    VerifyArena& arena() {
        if (!arena_) arena_ = std::make_unique<VerifyArena>();
        return *arena_;
    }

    inline bool is_seen(int token) const noexcept {
        if (token < 0) return false;
        const size_t word = static_cast<size_t>(token) >> 6u;
        if (word >= seen_bits_.size()) return false;
        return ((seen_bits_[word] >> (static_cast<unsigned>(token) & 63u)) & 1ull) != 0ull;
    }

    // Build the filtered target distribution in cands_[0..keep-1], probs_[0..keep-1], normalized to sum 1.
    size_t build_distribution(const float* logits, int vocab_size);
    size_t build_distribution_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt);
    size_t finalize_candidates(float max_v);
};

} // namespace mi
