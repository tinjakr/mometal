#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "sampler.hpp"
#include "suffix_cache.hpp"

namespace mi {

// ============================================================================
// Wide-DAG speculative trees (M <= 192)
// ============================================================================
// Provides:
//   - Structs shared with `shaders/qwen38.metal` (`WideTreePreworkParams`,
//     `WidePathReplayParams`). Layouts must match the shader.
//   - `WideDag`: rooted speculative tree of up to 192 nodes with 192-bit ancestor
//     bitmasks in the layout read by `mometal_unified_attn_p1` (`mask_mode == 1`).
//   - Tree verification (`verify_wide_dag`, `verify_wide_dag_btv`) for greedy (`T == 0`)
//     and sampled (`T > 0`) decoding.
//   - `BetaGeomHazardEstimator` and the `SubmodularTreeDP` tree planner.
// ============================================================================

static constexpr uint32_t WIDE_DAG_MAX_NODES    = 192u;

// Must match UATTN_FLAG_QUEST_PER_QBLOCK in shaders/unified_attn.metal.
static constexpr uint32_t WIDE_UATTN_FLAG_QUEST_PER_QBLOCK = 1u << 5;

struct WideTreePreworkParams {
    uint32_t start_node  = 0;
    uint32_t num_nodes   = 0;
    uint32_t total_nodes = 0;
    uint32_t pad0        = 0;
    int16_t  parent[WIDE_DAG_MAX_NODES]{};
};
static_assert(sizeof(WideTreePreworkParams) == 16 + 192 * 2, "WideTreePreworkParams ABI must be 400 bytes");
static_assert(sizeof(WideTreePreworkParams) <= 4096, "WideTreePreworkParams must fit Metal 4KB setBytes limit");

struct WidePathReplayParams {
    uint32_t len     = 0;
    uint32_t pre_pos = 0;
    uint32_t Hkv     = 0;
    uint32_t D       = 0;
    uint32_t kv_bits = 0;
    uint32_t pad0    = 0;
    uint32_t pad1    = 0;
    uint32_t pad2    = 0;
    uint16_t path[WIDE_DAG_MAX_NODES]{};
};
static_assert(sizeof(WidePathReplayParams) == 32 + 192 * 2, "WidePathReplayParams ABI must be 416 bytes");
static_assert(sizeof(WidePathReplayParams) <= 4096, "WidePathReplayParams must fit Metal 4KB setBytes limit");

// ============================================================================
// Speculative tree (M <= 192)
// ============================================================================
// Per-node verification mode.
enum DraftNodeKind : uint8_t {
    DRAFT_NODE_DET        = 0, // Deterministic proposal (suffix match or top mode)
    DRAFT_NODE_DIST_STD   = 1, // Proposal sampled from draft_dists[dist_idx] (Leviathan / SpecInfer)
    DRAFT_NODE_KANT_NEG   = 2, // Sampled from q_1(. | not in deterministic siblings S)
    DRAFT_NODE_CANOT2     = 3, // X_1 or X_2 of the CanOT-2 without-replacement pair; both use draft_dists[dist_idx]
};

struct WideDag {
    uint32_t n_nodes = 0;
    uint32_t mask_base_pos = 0;
    int32_t  token_id[WIDE_DAG_MAX_NODES]{};
    int16_t  parent[WIDE_DAG_MAX_NODES]{};
    uint16_t depth[WIDE_DAG_MAX_NODES]{};
    uint64_t mask64[WIDE_DAG_MAX_NODES][3]{};
    int16_t  draft_dist_idx[WIDE_DAG_MAX_NODES]{};
    uint8_t  branch_id[WIDE_DAG_MAX_NODES]{};
    float    node_priority[WIDE_DAG_MAX_NODES]{};
    uint8_t  draft_node_kind[WIDE_DAG_MAX_NODES]{};
    uint8_t  wor_rank[WIDE_DAG_MAX_NODES]{};

    WideDag() { reset(0); }

    void reset(uint32_t base_pos = 0) {
        n_nodes = 0;
        mask_base_pos = base_pos;
        std::fill(std::begin(token_id), std::end(token_id), 0);
        std::fill(std::begin(parent), std::end(parent), static_cast<int16_t>(-1));
        std::fill(std::begin(depth), std::end(depth), static_cast<uint16_t>(0));
        std::memset(mask64, 0, sizeof(mask64));
        std::fill(std::begin(draft_dist_idx), std::end(draft_dist_idx), static_cast<int16_t>(-1));
        std::fill(std::begin(branch_id), std::end(branch_id), static_cast<uint8_t>(0));
        std::fill(std::begin(node_priority), std::end(node_priority), 0.0f);
        std::fill(std::begin(draft_node_kind), std::end(draft_node_kind), static_cast<uint8_t>(DRAFT_NODE_DET));
        std::fill(std::begin(wor_rank), std::end(wor_rank), static_cast<uint8_t>(0));
    }

    // Add a node in topological order (`par == -1` for a root, else `0 <= par < n_nodes`).
    // Returns the new node index, or -1 if the tree is full or `par` is invalid.
    int32_t add_node(
        int32_t tok,
        int16_t par,
        int16_t dist_idx = -1,
        uint8_t bid = 0,
        float prio = 0.0f,
        uint8_t node_kind = 0xFFu,
        uint8_t rank = 0u
    ) {
        if (n_nodes >= WIDE_DAG_MAX_NODES) return -1;
        if (par < -1 || par >= static_cast<int32_t>(n_nodes)) return -1;
        if (n_nodes == 0 && par != -1) return -1;

        const uint32_t idx = n_nodes++;
        token_id[idx] = tok;
        parent[idx] = par;
        draft_dist_idx[idx] = dist_idx;
        branch_id[idx] = bid;
        node_priority[idx] = prio;
        draft_node_kind[idx] = (node_kind == 0xFFu)
            ? static_cast<uint8_t>(dist_idx >= 0 ? DRAFT_NODE_DIST_STD : DRAFT_NODE_DET)
            : node_kind;
        wor_rank[idx] = rank;

        if (par < 0) {
            depth[idx] = 0;
            mask64[idx][0] = 0;
            mask64[idx][1] = 0;
            mask64[idx][2] = 0;
        } else {
            depth[idx] = static_cast<uint16_t>(depth[par] + 1u);
            mask64[idx][0] = mask64[par][0];
            mask64[idx][1] = mask64[par][1];
            mask64[idx][2] = mask64[par][2];
        }
        mask64[idx][idx >> 6] |= (1ull << (idx & 63u));
        return static_cast<int32_t>(idx);
    }

    // Return the child of `par` with `token_id == tok`, or -1 if there is none.
    int32_t find_child(int16_t par, int32_t tok) const {
        if (par < 0 || static_cast<uint32_t>(par) >= n_nodes) return -1;
        for (uint32_t i = static_cast<uint32_t>(par + 1); i < n_nodes; ++i) {
            if (parent[i] == par && token_id[i] == tok) return static_cast<int32_t>(i);
        }
        return -1;
    }

    // Fill the `[count, 8] uint32_t` DAG mask table read by `mometal_unified_attn_p1` with
    // `mask_mode == 1u` (shaders/unified_attn.metal): max KV position, sequence position, six mask words.
    // `start_node=0, count=0` covers the full DAG.
    void fill_unified_dag_masks(
        uint32_t* dst,
        uint32_t& out_min_q_pos,
        uint32_t& out_max_kv_pos,
        uint32_t start_node = 0,
        uint32_t count = 0
    ) const {
        if (!dst || start_node >= n_nodes) {
            out_min_q_pos = mask_base_pos;
            out_max_kv_pos = (mask_base_pos > 0u) ? (mask_base_pos - 1u) : 0u;
            return;
        }
        const uint32_t n = (count == 0u)
            ? (n_nodes - start_node)
            : std::min(count, n_nodes - start_node);

        uint32_t mn_qp = (n > 0u) ? UINT32_MAX : mask_base_pos;
        uint32_t mx_kv = (mask_base_pos > 0u) ? (mask_base_pos - 1u) : 0u;

        for (uint32_t local_q = 0u; local_q < n; ++local_q) {
            const uint32_t qt = start_node + local_q;
            uint32_t max_kv = (mask_base_pos > 0u) ? (mask_base_pos - 1u) : 0u;
            for (int w = 2; w >= 0; --w) {
                if (mask64[qt][w] != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(w * 64) +
                                         (63u - static_cast<uint32_t>(__builtin_clzll(mask64[qt][w])));
                    max_kv = mask_base_pos + bit;
                    break;
                }
            }
            const uint32_t seq_qp = mask_base_pos + static_cast<uint32_t>(depth[qt]);
            mn_qp = std::min(mn_qp, seq_qp);
            mx_kv = std::max(mx_kv, max_kv);

            uint32_t* row = dst + static_cast<size_t>(local_q) * 8u;
            row[0] = max_kv;
            row[1] = seq_qp;
            row[2] = static_cast<uint32_t>(mask64[qt][0] & 0xFFFFFFFFull);
            row[3] = static_cast<uint32_t>(mask64[qt][0] >> 32u);
            row[4] = static_cast<uint32_t>(mask64[qt][1] & 0xFFFFFFFFull);
            row[5] = static_cast<uint32_t>(mask64[qt][1] >> 32u);
            row[6] = static_cast<uint32_t>(mask64[qt][2] & 0xFFFFFFFFull);
            row[7] = static_cast<uint32_t>(mask64[qt][2] >> 32u);
        }
        out_min_q_pos = mn_qp;
        out_max_kv_pos = mx_kv;
    }

    // Build `WideTreePreworkParams` (400 bytes) for `qwen_gdn_prework_tree_unified`.
    WideTreePreworkParams build_prework_params(uint32_t start_node = 0, uint32_t count = 0) const {
        WideTreePreworkParams wp{};
        wp.start_node = start_node;
        wp.total_nodes = n_nodes;
        wp.num_nodes = (start_node < n_nodes)
            ? ((count == 0u) ? (n_nodes - start_node) : std::min(count, n_nodes - start_node))
            : 0u;
        for (uint32_t i = 0; i < WIDE_DAG_MAX_NODES; ++i) {
            wp.parent[i] = (i < n_nodes) ? parent[i] : static_cast<int16_t>(-1);
        }
        return wp;
    }
};

// Extract the path from the root to `win_node`, in root-to-leaf order, for KV compaction and GDN replay.
inline WidePathReplayParams extract_winning_path(
    const WideDag& dag,
    uint32_t win_node,
    uint32_t pre_pos = 0,
    uint32_t Hkv = 0,
    uint32_t D = 0,
    uint32_t kv_bits = 16
) {
    WidePathReplayParams pr{};
    pr.pre_pos = pre_pos;
    pr.Hkv = Hkv;
    pr.D = D;
    pr.kv_bits = kv_bits;
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || win_node >= dag.n_nodes) return pr;

    uint16_t rev[WIDE_DAG_MAX_NODES];
    uint32_t len = 0;
    int32_t cur = static_cast<int32_t>(win_node);
    while (cur >= 0 && static_cast<uint32_t>(cur) < dag.n_nodes && len < WIDE_DAG_MAX_NODES) {
        rev[len++] = static_cast<uint16_t>(cur);
        const int32_t next_p = dag.parent[cur];
        if (next_p >= cur) break; // guard against non-topological or cyclic parent links
        cur = next_p;
    }
    pr.len = len;
    for (uint32_t i = 0; i < len; ++i) {
        pr.path[i] = rev[len - 1u - i];
    }
    return pr;
}

// ============================================================================
// Wide-DAG verification by rejection sampling (greedy T = 0 and sampled T > 0)
// ============================================================================
struct WideDagVerifyResult {
    std::vector<uint16_t> accepted_nodes;
    std::vector<int32_t>  emitted_tokens;
    int32_t               bonus_token = 0;
    uint16_t              last_accepted_node = 0;
    int                   num_draft_accepted = 0;
};

inline WideDagVerifyResult verify_wide_dag_greedy_argmax(
    const WideDag& dag,
    const int32_t* node_argmax_tok,
    const std::vector<int>* eos_token_ids = nullptr
) {
    WideDagVerifyResult res{};
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || !node_argmax_tok) return res;

    auto is_eos = [&](int32_t tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t last_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    for (uint32_t u = 0u; u < dag.n_nodes; ++u) {
        first_child[u] = -1;
        last_child[u] = -1;
        next_sib[u] = -1;
    }
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        const int16_t p = dag.parent[u];
        if (p >= 0 && p < static_cast<int32_t>(u)) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (last_child[pu] < 0) first_child[pu] = static_cast<int16_t>(u);
            else next_sib[last_child[pu]] = static_cast<int16_t>(u);
            last_child[pu] = static_cast<int16_t>(u);
        }
    }

    uint16_t cur = 0u;
    res.accepted_nodes.push_back(cur);

    while (true) {
        const int32_t pred = node_argmax_tok[cur];
        int32_t match_child = -1;
        for (int16_t c = first_child[cur]; c >= 0; c = next_sib[c]) {
            if (dag.token_id[c] == pred) {
                match_child = static_cast<int32_t>(c);
                break;
            }
        }
        res.emitted_tokens.push_back(pred);
        if (match_child < 0 || is_eos(pred)) {
            res.bonus_token = pred;
            res.last_accepted_node = cur;
            res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
            return res;
        }
        cur = static_cast<uint16_t>(match_child);
        res.accepted_nodes.push_back(cur);
    }
}

inline WideDagVerifyResult verify_wide_dag(
    const WideDag& dag,
    Sampler& sampler,
    const float* logits_rows,
    int vocab_size,
    const LogitCand* gpu_cands_rows = nullptr,
    const uint32_t* cand_counts = nullptr,
    uint32_t max_cands = 0,
    const DraftDist* draft_dists = nullptr,
    int num_draft_dists = 0,
    bool observe_tokens = false,
    bool use_gumbel_clock = false,
    const std::vector<int>* eos_token_ids = nullptr
) {
    WideDagVerifyResult res{};
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || (!logits_rows && !gpu_cands_rows)) return res;

    auto is_eos = [&](int tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t last_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    for (uint32_t u = 0u; u < dag.n_nodes; ++u) {
        first_child[u] = -1;
        last_child[u] = -1;
        next_sib[u] = -1;
    }
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        const int16_t p = dag.parent[u];
        if (p >= 0 && p < static_cast<int32_t>(u)) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (last_child[pu] < 0) first_child[pu] = static_cast<int16_t>(u);
            else next_sib[last_child[pu]] = static_cast<int16_t>(u);
            last_child[pu] = static_cast<int16_t>(u);
        }
    }

    uint16_t cur = 0u;
    res.accepted_nodes.push_back(cur);

    int child_toks[WIDE_DAG_MAX_NODES];
    uint16_t child_nodes[WIDE_DAG_MAX_NODES];

    while (true) {
        const float* row_logits = logits_rows
            ? (logits_rows + static_cast<size_t>(cur) * static_cast<size_t>(vocab_size))
            : nullptr;
        const LogitCand* row_cands = (gpu_cands_rows && max_cands > 0u)
            ? (gpu_cands_rows + static_cast<size_t>(cur) * static_cast<size_t>(max_cands))
            : nullptr;
        const uint32_t row_cnt = (row_cands && cand_counts) ? cand_counts[cur] : 0u;

        if (sampler.is_greedy()) {
            const int pred = row_cands
                ? sampler.sample_from_cands(row_cands, row_cnt, max_cands, row_logits, vocab_size)
                : sampler.sample(row_logits, vocab_size);
            res.emitted_tokens.push_back(pred);

            int32_t match_child = -1;
            for (int16_t c = first_child[cur]; c >= 0; c = next_sib[c]) {
                if (dag.token_id[c] == pred) {
                    match_child = static_cast<int32_t>(c);
                    break;
                }
            }
            if (match_child < 0 || is_eos(pred)) {
                res.bonus_token = pred;
                res.last_accepted_node = cur;
                res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
                return res;
            }
            if (observe_tokens) sampler.observe(pred);
            cur = static_cast<uint16_t>(match_child);
            res.accepted_nodes.push_back(cur);
            continue;
        }

        // Find children with a valid DraftDist. The paths below need exactly 1 KANT_NEG or exactly 2 CANOT2 children.
        bool any_valid_dist = false;
        uint16_t kant_node = WIDE_DAG_MAX_NODES;
        int kant_count = 0;
        uint16_t canot_nodes[2] = {WIDE_DAG_MAX_NODES, WIDE_DAG_MAX_NODES};
        int canot_count = 0;
        int16_t canot_didx = -1;
        for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
            const uint16_t c = static_cast<uint16_t>(c_i);
            const int16_t didx = dag.draft_dist_idx[c];
            if (draft_dists && didx >= 0 && didx < num_draft_dists) {
                any_valid_dist = true;
                if (dag.draft_node_kind[c] == DRAFT_NODE_KANT_NEG) {
                    if (kant_count == 0) kant_node = c;
                    ++kant_count;
                } else if (dag.draft_node_kind[c] == DRAFT_NODE_CANOT2) {
                    if (canot_count < 2) canot_nodes[canot_count] = c;
                    if (canot_count == 0) canot_didx = didx;
                    else if (canot_didx != didx) canot_didx = -1;
                    ++canot_count;
                }
            }
        }

        // Deterministic node or leaf with use_gumbel_clock: Gumbel-max target draw keyed by
        // seq_pos = mask_base_pos + depth[cur].
        if (!any_valid_dist && use_gumbel_clock) {
            const uint64_t seq_pos = static_cast<uint64_t>(dag.mask_base_pos) +
                                     static_cast<uint64_t>(dag.depth[cur]);
            const int pred = sampler.sample_gumbel_clock(
                row_cands, row_cnt, max_cands, row_logits, vocab_size, seq_pos);
            res.emitted_tokens.push_back(pred);

            int32_t match_child = -1;
            for (int16_t c = first_child[cur]; c >= 0; c = next_sib[c]) {
                if (dag.token_id[c] == pred) {
                    match_child = static_cast<int32_t>(c);
                    break;
                }
            }
            if (match_child < 0 || is_eos(pred)) {
                res.bonus_token = pred;
                res.last_accepted_node = cur;
                res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
                return res;
            }
            if (observe_tokens) sampler.observe(pred);
            cur = static_cast<uint16_t>(match_child);
            res.accepted_nodes.push_back(cur);
            continue;
        }

        int n_ch = 0;
        int chosen_child = -1;
        int chosen_tok = 0;

        if (canot_count == 2 && canot_didx >= 0 &&
            dag.token_id[canot_nodes[0]] != dag.token_id[canot_nodes[1]]) {
            // CanOT-2: X_1, X_2 in slots 0..1, optional deterministic S in 2..n_ch-1.
            const DraftDist* cdist = &draft_dists[canot_didx];
            child_nodes[0] = canot_nodes[0];
            child_toks[0] = dag.token_id[canot_nodes[0]];
            child_nodes[1] = canot_nodes[1];
            child_toks[1] = dag.token_id[canot_nodes[1]];
            n_ch = 2;
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == canot_nodes[0] || c == canot_nodes[1]) continue;
                const int tok = dag.token_id[c];
                bool dup = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                child_nodes[n_ch] = c;
                child_toks[n_ch] = tok;
                ++n_ch;
            }
            chosen_tok = sampler.verify_tree_node_canot2(
                row_cands, row_cnt, max_cands, row_logits, vocab_size,
                child_toks, n_ch, cdist, chosen_child);
        } else if (kant_node < WIDE_DAG_MAX_NODES && kant_count == 1) {
            // Kantorovich negative coupling: the q_{\setminus S} draw in slot 0, deterministic S in 1..n_ch-1.
            const DraftDist* kdist = &draft_dists[dag.draft_dist_idx[kant_node]];
            child_nodes[0] = kant_node;
            child_toks[0] = dag.token_id[kant_node];
            n_ch = 1;
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == kant_node) continue;
                const int tok = dag.token_id[c];
                bool dup = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                child_nodes[n_ch] = c;
                child_toks[n_ch] = tok;
                ++n_ch;
            }
            chosen_tok = sampler.verify_tree_node_kantorovich(
                row_cands, row_cnt, max_cands, row_logits, vocab_size,
                child_toks, n_ch, kdist, chosen_child);
        } else {
            // SpecInfer multi-child verification.
            const DraftDist* child0_dist = nullptr;
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                const int16_t didx = dag.draft_dist_idx[c];
                if (!child0_dist && draft_dists && didx >= 0 && didx < num_draft_dists) {
                    child0_dist = &draft_dists[didx];
                    child_nodes[0] = c;
                    child_toks[0] = dag.token_id[c];
                    n_ch = 1;
                    break;
                }
            }
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (n_ch >= 1 && c == child_nodes[0]) continue;
                const int tok = dag.token_id[c];
                bool dup = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                child_nodes[n_ch] = c;
                child_toks[n_ch] = tok;
                ++n_ch;
            }
            chosen_tok = sampler.verify_tree_node_dist(
                row_cands, row_cnt, max_cands, row_logits, vocab_size,
                child_toks, n_ch, child0_dist, chosen_child);
        }

        res.emitted_tokens.push_back(chosen_tok);

        if (chosen_child < 0 || chosen_child >= n_ch || is_eos(chosen_tok)) {
            res.bonus_token = chosen_tok;
            res.last_accepted_node = cur;
            res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
            return res;
        }

        // Observe only accepted non-EOS draft tokens. The bonus or EOS token is left to the caller.
        if (observe_tokens) sampler.observe(chosen_tok);
        cur = child_nodes[chosen_child];
        res.accepted_nodes.push_back(cur);
    }
}

// ============================================================================
// Block-traversal tree verifier (KH-BTV, CanOT2-BTV, Linear-BTV)
// ============================================================================
// Extends block verification (Sun et al. 2024) from a chain to a rooted WideDag. A node is
// handled by the kind of its children:
//   - DRAFT_NODE_CANOT2   (CanOT2-BTV: ordered without-replacement pair (X_1, X_2) + optional deterministic S_u)
//   - DRAFT_NODE_KANT_NEG (KH-BTV: X_K ~ q_{\setminus S_u} + deterministic siblings S_u)
//   - DRAFT_NODE_DIST_STD (Linear-BTV: a single stochastic child + optional deterministic siblings)
//   - DRAFT_NODE_DET      (deterministic branches and leaves; Gumbel-max draw when b_u == 1 and use_gumbel_clock)
//
// Invariant: btv_dfs(u, b_u) with budget b_u in [0, 1] accepts with probability b_u and rejects
// back to u's parent with probability 1 - b_u.
// The result fields, observe_tokens and EOS handling follow `verify_wide_dag`, which also handles greedy sampling.
inline WideDagVerifyResult verify_wide_dag_btv(
    const WideDag& dag,
    Sampler& sampler,
    const float* logits_rows,
    int vocab_size,
    const LogitCand* gpu_cands_rows = nullptr,
    const uint32_t* cand_counts = nullptr,
    uint32_t max_cands = 0,
    const DraftDist* draft_dists = nullptr,
    int num_draft_dists = 0,
    bool observe_tokens = false,
    bool use_gumbel_clock = false,
    const std::vector<int>* eos_token_ids = nullptr
) {
    if (sampler.is_greedy()) {
        return verify_wide_dag(
            dag, sampler, logits_rows, vocab_size, gpu_cands_rows, cand_counts, max_cands,
            draft_dists, num_draft_dists, observe_tokens, use_gumbel_clock, eos_token_ids);
    }

    WideDagVerifyResult res{};
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || (!logits_rows && !gpu_cands_rows)) return res;

    auto is_eos = [&](int tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t last_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    for (uint32_t u = 0u; u < dag.n_nodes; ++u) {
        first_child[u] = -1;
        last_child[u] = -1;
        next_sib[u] = -1;
    }
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        const int16_t p = dag.parent[u];
        if (p >= 0 && p < static_cast<int32_t>(u)) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (last_child[pu] < 0) first_child[pu] = static_cast<int16_t>(u);
            else next_sib[last_child[pu]] = static_cast<int16_t>(u);
            last_child[pu] = static_cast<int16_t>(u);
        }
    }

    struct MergedDraftQ {
        int ids[256];
        double probs[256];
        uint32_t count = 0u;

        bool build(const DraftDist& q, const int* excluded, int num_excluded) {
            count = 0u;
            const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
            if (qn == 0u) return false;
            auto is_ex = [&](int tok) -> bool {
                for (int i = 0; i < num_excluded; ++i) {
                    if (excluded[i] == tok) return true;
                }
                return false;
            };
            struct Item { int id; double w; };
            Item tmp[256];
            uint32_t raw_n = 0u;
            double q_sum = 0.0;
            for (uint32_t i = 0; i < qn; ++i) {
                const double v = static_cast<double>(q.cands[i].val);
                const int tok = static_cast<int>(q.cands[i].id);
                if (tok < 0 || !std::isfinite(v) || !(v > 0.0) || is_ex(tok)) continue;
                tmp[raw_n++] = Item{tok, v};
                q_sum += v;
            }
            if (raw_n == 0u || !(q_sum > 1e-12)) return false;
            std::sort(tmp, tmp + raw_n, [](const Item& a, const Item& b) { return a.id < b.id; });
            uint32_t m = 0u;
            for (uint32_t i = 0; i < raw_n; ++i) {
                if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
                else tmp[m++] = tmp[i];
            }
            const double inv = 1.0 / q_sum;
            for (uint32_t i = 0; i < m; ++i) {
                ids[i] = tmp[i].id;
                probs[i] = tmp[i].w * inv;
            }
            count = m;
            return true;
        }

        double lookup(int tok) const noexcept {
            if (count == 0u || tok < ids[0] || tok > ids[count - 1u]) return 0.0;
            uint32_t lo = 0u, hi = count;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (ids[mid] < tok) lo = mid + 1u;
                else hi = mid;
            }
            return (lo < count && ids[lo] == tok) ? probs[lo] : 0.0;
        }
    };

    const bool track_pen = observe_tokens && sampler.has_penalties();
    std::vector<int> p_id_arena;
    std::vector<double> p_val_arena;
    p_id_arena.reserve(1024);
    p_val_arena.reserve(1024);
    std::vector<int> tmp_ids;
    std::vector<double> tmp_vals;
    std::vector<double> rem_scratch;
    tmp_ids.reserve(256);
    tmp_vals.reserve(256);
    rem_scratch.reserve(256);

    std::vector<uint16_t> rev_nodes;
    rev_nodes.reserve(32);
    int32_t final_bonus = 0;

    auto btv_dfs = [&](auto&& self, uint16_t u, double b_u) -> bool {
        const float* row_logits = logits_rows
            ? (logits_rows + static_cast<size_t>(u) * static_cast<size_t>(vocab_size))
            : nullptr;
        const LogitCand* row_cands = (gpu_cands_rows && max_cands > 0u)
            ? (gpu_cands_rows + static_cast<size_t>(u) * static_cast<size_t>(max_cands))
            : nullptr;
        const uint32_t row_cnt = (row_cands && cand_counts) ? cand_counts[u] : 0u;

        // Extract the target distribution p_u into the arena slice [p_off .. p_off + p_n).
        const size_t p_off = p_id_arena.size();
        const size_t p_n = sampler.extract_target_distribution(
            row_cands, row_cnt, max_cands, row_logits, vocab_size, tmp_ids, tmp_vals);
        if (p_n == 0u) {
            if (u == 0u || b_u >= 1.0 || sampler.uniform01() < b_u) {
                final_bonus = 0;
                rev_nodes.push_back(u);
                return true;
            }
            return false;
        }
        p_id_arena.insert(p_id_arena.end(), tmp_ids.begin(), tmp_ids.end());
        p_val_arena.insert(p_val_arena.end(), tmp_vals.begin(), tmp_vals.end());

        auto cleanup_arena = [&]() {
            p_id_arena.resize(p_off);
            p_val_arena.resize(p_off);
        };

        auto lookup_p = [&](int tok) -> double {
            const int* ids = p_id_arena.data() + p_off;
            const double* vals = p_val_arena.data() + p_off;
            for (size_t i = 0; i < p_n; ++i) {
                if (ids[i] == tok) return vals[i];
            }
            return 0.0;
        };

        // Classify the children of u: CanOT-2 pair, KH-K, DIST_STD, or none (deterministic node or leaf).
        uint16_t kant_node = WIDE_DAG_MAX_NODES;
        int kant_count = 0;
        uint16_t canot_nodes[2] = {WIDE_DAG_MAX_NODES, WIDE_DAG_MAX_NODES};
        int canot_count = 0;
        int16_t canot_didx = -1;
        uint16_t std_node = WIDE_DAG_MAX_NODES;

        for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
            const uint16_t c = static_cast<uint16_t>(c_i);
            const int16_t didx = dag.draft_dist_idx[c];
            if (draft_dists && didx >= 0 && didx < num_draft_dists) {
                const uint8_t kind = dag.draft_node_kind[c];
                if (kind == DRAFT_NODE_CANOT2) {
                    if (canot_count < 2) canot_nodes[canot_count] = c;
                    if (canot_count == 0) canot_didx = didx;
                    else if (canot_didx != didx) canot_didx = -1;
                    ++canot_count;
                } else if (kind == DRAFT_NODE_KANT_NEG) {
                    if (kant_count == 0) kant_node = c;
                    ++kant_count;
                } else if (kind == DRAFT_NODE_DIST_STD && std_node == WIDE_DAG_MAX_NODES) {
                    std_node = c;
                }
            }
        }

        // Deterministic node or leaf (case D): accept with probability b_u, reject with 1 - b_u.
        auto run_pure_det = [&]() -> bool {
            if (u != 0u && b_u < 1.0 && sampler.uniform01() >= b_u) {
                cleanup_arena();
                return false;
            }
            const int* ids = p_id_arena.data() + p_off;
            const double* vals = p_val_arena.data() + p_off;
            const int y = (b_u >= 1.0 && use_gumbel_clock)
                ? sampler.sample_gumbel_clock_from_dist(
                      ids, vals, p_n,
                      static_cast<uint64_t>(dag.mask_base_pos) + static_cast<uint64_t>(dag.depth[u]))
                : sampler.sample_from_dist(ids, vals, p_n);
            if (!is_eos(y)) {
                for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                    const uint16_t c = static_cast<uint16_t>(c_i);
                    if (dag.token_id[c] == y) {
                        const bool obs = track_pen ? sampler.observe_reversible(y) : false;
                        const bool ok = self(self, c, 1.0);
                        if (ok) {
                            rev_nodes.push_back(u);
                            cleanup_arena();
                            return true;
                        }
                        if (obs) sampler.unobserve_reversible(y, true);
                        break;
                    }
                }
            }
            final_bonus = y;
            rev_nodes.push_back(u);
            cleanup_arena();
            return true;
        };

        // Block-verification step for a stochastic child `c_star` with marginal `q_star_fn(tok)`
        // and deterministic siblings `det_nodes[0..n_det-1]`.
        auto run_stochastic_btv = [&](uint16_t c_star, double q_x, auto&& q_star_fn,
                                      const uint16_t* det_nodes, const int* det_toks, int n_det) -> bool {
            const int x_star = dag.token_id[c_star];
            const double p_x = lookup_p(x_star);
            const double b_child = (q_x > 0.0 && p_x > 0.0) ? std::min(1.0, b_u * p_x / q_x) : 0.0;

            if (b_child > 0.0) {
                if (is_eos(x_star)) {
                    if (b_child >= 1.0 || sampler.uniform01() < b_child) {
                        final_bonus = x_star;
                        rev_nodes.push_back(u);
                        cleanup_arena();
                        return true;
                    }
                } else {
                    const bool obs = track_pen ? sampler.observe_reversible(x_star) : false;
                    if (self(self, c_star, b_child)) {
                        rev_nodes.push_back(u);
                        cleanup_arena();
                        return true;
                    }
                    if (obs) sampler.unobserve_reversible(x_star, true);
                }
            }

            // The stochastic child was rejected. Residual step at node u:
            // P_rej = (1 - b_u) + Z_u, where Z_u = sum_y max(0, b_u * p_u(y) - q_star(y)).
            const int* ids = p_id_arena.data() + p_off;
            const double* vals = p_val_arena.data() + p_off;
            rem_scratch.resize(p_n);
            double Z_u = 0.0;
            for (size_t i = 0; i < p_n; ++i) {
                const double w = b_u * vals[i] - q_star_fn(ids[i]);
                if (w > 0.0) {
                    rem_scratch[i] = w;
                    Z_u += w;
                } else {
                    rem_scratch[i] = 0.0;
                }
            }

            const double rej_parent = std::max(0.0, 1.0 - b_u);
            const double denom = rej_parent + Z_u;
            if (denom <= 1e-15) {
                if (u != 0u && b_u < 1.0) {
                    cleanup_arena();
                    return false;
                }
                final_bonus = sampler.sample_from_dist(ids, vals, p_n);
                rev_nodes.push_back(u);
                cleanup_arena();
                return true;
            }

            const double r = sampler.uniform01() * denom;
            if (u != 0u && b_u < 1.0 && r >= Z_u) {
                // Reject u back to its parent. Overall this has probability 1 - b_u.
                cleanup_arena();
                return false;
            }

            // Draw from the residual. Enter a deterministic sibling if the draw is its token, otherwise stop at u.
            int y_star = ids[0];
            if (Z_u > 1e-15) {
                const double r_draw = (r >= Z_u) ? (sampler.uniform01() * Z_u) : r;
                double acc = 0.0;
                for (size_t i = 0; i < p_n; ++i) {
                    if (rem_scratch[i] <= 0.0) continue;
                    y_star = ids[i];
                    acc += rem_scratch[i];
                    if (r_draw <= acc) break;
                }
            } else {
                y_star = sampler.sample_from_dist(ids, vals, p_n);
            }

            if (!is_eos(y_star)) {
                for (int d = 0; d < n_det; ++d) {
                    if (det_toks[d] == y_star) {
                        const bool obs = track_pen ? sampler.observe_reversible(y_star) : false;
                        const bool ok = self(self, det_nodes[d], 1.0);
                        if (ok) {
                            rev_nodes.push_back(u);
                            cleanup_arena();
                            return true;
                        }
                        if (obs) sampler.unobserve_reversible(y_star, true);
                        break;
                    }
                }
            }
            final_bonus = y_star;
            rev_nodes.push_back(u);
            cleanup_arena();
            return true;
        };

        // Case A: CanOT2-BTV. Two DRAFT_NODE_CANOT2 children that share a valid dist_idx, plus optional S_u.
        if (canot_count == 2 && canot_didx >= 0 &&
            dag.token_id[canot_nodes[0]] != dag.token_id[canot_nodes[1]]) {
            uint16_t det_nodes[WIDE_DAG_MAX_NODES];
            int det_toks[WIDE_DAG_MAX_NODES];
            int n_det = 0;
            bool collided = false;
            const int x1 = dag.token_id[canot_nodes[0]];
            const int x2 = dag.token_id[canot_nodes[1]];
            for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == canot_nodes[0] || c == canot_nodes[1]) continue;
                const int tok = dag.token_id[c];
                if (tok == x1 || tok == x2) { collided = true; break; }
                bool dup = false;
                for (int j = 0; j < n_det; ++j) { if (det_toks[j] == tok) { dup = true; break; } }
                if (dup) continue;
                det_nodes[n_det] = c;
                det_toks[n_det] = tok;
                ++n_det;
            }
            if (!collided) {
                CanOt2Marginal marg;
                Sampler::solve_canot2_marginal(
                    p_id_arena.data() + p_off, p_val_arena.data() + p_off, p_n,
                    draft_dists[canot_didx], marg,
                    n_det > 0 ? det_toks : nullptr, n_det, 10);
                const int idx1 = marg.valid ? marg.find_index(x1) : -1;
                const int idx2 = marg.valid ? marg.find_index(x2) : -1;
                if (marg.valid && idx1 >= 0 && idx2 >= 0) {
                    const double w1 = marg.w[idx1];
                    const double w2 = marg.w[idx2];
                    const bool pick1 = (sampler.uniform01() * (w1 + w2) < w1);
                    const uint16_t c_star = pick1 ? canot_nodes[0] : canot_nodes[1];
                    const double q_x = marg.q_is[pick1 ? idx1 : idx2];
                    if (q_x > 0.0) {
                        return run_stochastic_btv(
                            c_star, q_x,
                            [&](int tok) -> double { return marg.lookup_q_is(tok); },
                            det_nodes, det_toks, n_det);
                    }
                }
            }
            return run_pure_det();
        }

        // Case B: KH-BTV. One DRAFT_NODE_KANT_NEG child plus deterministic siblings S_u.
        if (kant_count == 1 && kant_node < WIDE_DAG_MAX_NODES) {
            uint16_t det_nodes[WIDE_DAG_MAX_NODES];
            int det_toks[WIDE_DAG_MAX_NODES];
            int n_det = 0;
            const int xk = dag.token_id[kant_node];
            bool collided = false;
            for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == kant_node) continue;
                const int tok = dag.token_id[c];
                if (tok == xk) { collided = true; break; }
                bool dup = false;
                for (int j = 0; j < n_det; ++j) { if (det_toks[j] == tok) { dup = true; break; } }
                if (dup) continue;
                det_nodes[n_det] = c;
                det_toks[n_det] = tok;
                ++n_det;
            }
            MergedDraftQ q_ns;
            if (!collided && q_ns.build(draft_dists[dag.draft_dist_idx[kant_node]], det_toks, n_det)) {
                const double q_x = q_ns.lookup(xk);
                if (q_x > 0.0) {
                    return run_stochastic_btv(
                        kant_node, q_x,
                        [&](int tok) -> double { return q_ns.lookup(tok); },
                        det_nodes, det_toks, n_det);
                }
            }
            return run_pure_det();
        }

        // Case C: Linear-BTV. One DIST_STD child plus optional deterministic siblings with other tokens.
        if (std_node < WIDE_DAG_MAX_NODES) {
            uint16_t det_nodes[WIDE_DAG_MAX_NODES];
            int det_toks[WIDE_DAG_MAX_NODES];
            int n_det = 0;
            const int xs = dag.token_id[std_node];
            for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == std_node) continue;
                const int tok = dag.token_id[c];
                if (tok == xs) continue;
                bool dup = false;
                for (int j = 0; j < n_det; ++j) { if (det_toks[j] == tok) { dup = true; break; } }
                if (dup) continue;
                det_nodes[n_det] = c;
                det_toks[n_det] = tok;
                ++n_det;
            }
            MergedDraftQ q_std;
            if (q_std.build(draft_dists[dag.draft_dist_idx[std_node]], nullptr, 0)) {
                const double q_x = q_std.lookup(xs);
                if (q_x > 0.0) {
                    return run_stochastic_btv(
                        std_node, q_x,
                        [&](int tok) -> double { return q_std.lookup(tok); },
                        det_nodes, det_toks, n_det);
                }
            }
            return run_pure_det();
        }

        // Case D: leaf or deterministic node.
        return run_pure_det();
    };

    (void)btv_dfs(btv_dfs, 0u, 1.0);

    // Reverse rev_nodes into root-to-leaf order and fill emitted_tokens and the result fields.
    if (rev_nodes.empty()) {
        res.accepted_nodes.push_back(0u);
        res.emitted_tokens.push_back(final_bonus);
        res.bonus_token = final_bonus;
        res.last_accepted_node = 0u;
        res.num_draft_accepted = 0;
        return res;
    }

    res.accepted_nodes.assign(rev_nodes.rbegin(), rev_nodes.rend());
    res.emitted_tokens.reserve(res.accepted_nodes.size());
    for (size_t i = 1u; i < res.accepted_nodes.size(); ++i) {
        const int32_t tok = dag.token_id[res.accepted_nodes[i]];
        res.emitted_tokens.push_back(tok);
        if (observe_tokens && !track_pen) {
            sampler.observe(tok);
        }
    }
    res.emitted_tokens.push_back(final_bonus);
    res.bonus_token = final_bonus;
    res.last_accepted_node = res.accepted_nodes.back();
    res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
    return res;
}

// ============================================================================
// Online beta-geometric hazard estimator and
// priority-queue tree DP (SubmodularTreeDP)
// ============================================================================
// SubmodularTreeDP maximizes E[emit(T)] / T_ms[|T|] over rooted subtrees T with |T| <= M_max,
// for any latency curve T_ms[1..192].
class BetaGeomHazardEstimator {
public:
    struct Config {
        float init_fails  = 2.0f;   // Prior hazard 2/70, an expected span of 35 tokens
        float init_trials = 70.0f;
        float decay       = 0.96f;  // < 0.99: per-round decay, used as decay^(1/16) per token. Otherwise per token.
        float min_trials  = 30.0f;  // Floor on the effective sample size
        float lcb_z       = 0.5f;   // Upper hazard bound: h_mean + lcb_z * h_std
        float min_hazard  = 0.002f;
        float max_hazard  = 0.95f;  // Ceiling for hazard_ucb(), clamped to [0.75, 0.999]
    };

    BetaGeomHazardEstimator() : cfg_{} { reset(); }
    explicit BetaGeomHazardEstimator(Config cfg) : cfg_(cfg) { reset(); }

    void reset() {
        h_fails_  = cfg_.init_fails;
        h_trials_ = cfg_.init_trials;
    }

    // Record one speculative span outcome (0 <= accepted_len <= planned_len).
    // A full accept is right-censored: `plan` survival trials and no failure. A mismatch counts `acc + 1`
    // trials and one failure. The decay is per token, so the half-life in tokens does not depend on span length.
    void observe(int accepted_len, int planned_len) {
        const int acc = std::max(0, accepted_len);
        const int plan = std::max(1, planned_len);
        const bool censored = (acc >= plan);
        const float hit_end = censored ? 0.0f : 1.0f;
        const float n_trials = censored ? static_cast<float>(plan) : static_cast<float>(acc + 1);
        const float tok_decay = (cfg_.decay >= 0.99f)
            ? std::min(cfg_.decay, 0.9999f)
            : std::pow(std::clamp(cfg_.decay, 0.50f, 0.99f), 1.0f / 16.0f);
        const float w_dec = std::pow(tok_decay, n_trials);
        h_fails_  = h_fails_  * w_dec + hit_end;
        h_trials_ = h_trials_ * w_dec + n_trials;
        if (h_trials_ < cfg_.min_trials) {
            const float scale = cfg_.min_trials / std::max(h_trials_, 1e-6f);
            h_fails_  *= scale;
            h_trials_  = cfg_.min_trials;
        }
    }

    float hazard_mean() const {
        return std::clamp(h_fails_ / std::max(h_trials_, 1e-6f), 0.0f, 1.0f);
    }

    float hazard_ucb() const {
        const float hm = hazard_mean();
        const float var = std::max(1e-9f, hm * (1.0f - hm) / std::max(h_trials_, 1.0f));
        const float hu = hm + cfg_.lcb_z * std::sqrt(var);
        // The effective cap is max_hazard clamped to [0.75, 0.999].
        const float eff_max = std::min(std::max(cfg_.max_hazard, 0.75f), 0.999f);
        return std::clamp(hu, cfg_.min_hazard, eff_max);
    }

    // Per-step survival probability p_step = 1 - hazard_ucb().
    float step_survival_prob() const {
        return 1.0f - hazard_ucb();
    }

    float fails() const { return h_fails_; }
    float trials() const { return h_trials_; }

private:
    Config cfg_;
    float  h_fails_  = 2.0f;
    float  h_trials_ = 70.0f;
};

static constexpr uint32_t DP_MAX_CANDS = 512u;

struct DpCandidate {
    double   joint_p     = 0.0;
    int32_t  token_id    = 0;
    int16_t  parent      = -1;
    uint16_t depth       = 0;
    int16_t  first_child = -1;
    int16_t  next_sib    = -1;
    int16_t  dist_idx    = -1;
    uint8_t  branch_id   = 0;
    uint8_t  node_kind   = DRAFT_NODE_DET;
    uint8_t  wor_rank    = 0;
};

struct DpSolveResult {
    uint32_t best_m             = 1u;
    uint32_t popped_count       = 0u;
    double   best_expected_emit = 1.0;
    double   best_tps           = 0.0;
    uint16_t chosen[WIDE_DAG_MAX_NODES]{}; // Candidate indices in pop order, which is topological
};

// ============================================================================
// Draft entropy, suffix fusion and the M=1 skip gate
// ============================================================================

// Shannon entropy H(q) in nats over the merged positive support of DraftDist `q`.
inline float compute_draft_entropy(const DraftDist& q) {
    const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
    if (qn <= 1u) return 0.0f;
    struct Item { int id; double w; };
    Item tmp[256];
    uint32_t raw_n = 0u;
    double sum = 0.0;
    for (uint32_t i = 0; i < qn; ++i) {
        const double v = static_cast<double>(q.cands[i].val);
        const int tok = static_cast<int>(q.cands[i].id);
        if (tok < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
        tmp[raw_n++] = Item{tok, v};
        sum += v;
    }
    if (raw_n <= 1u || !(sum > 1e-12)) return 0.0f;
    std::sort(tmp, tmp + raw_n, [](const Item& a, const Item& b) { return a.id < b.id; });
    uint32_t m = 0u;
    for (uint32_t i = 0; i < raw_n; ++i) {
        if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
        else tmp[m++] = tmp[i];
    }
    const double inv = 1.0 / sum;
    double h = 0.0;
    for (uint32_t i = 0; i < m; ++i) {
        const double p = tmp[i].w * inv;
        if (p > 1e-15) h -= p * std::log(p);
    }
    return static_cast<float>(h);
}

// Mixture of the DFlash draft distribution and the suffix distribution:
//   q_mix(v) = (1 - w) * q_df(v) + w * q_hpyp(v)
// where w = sigmoid(0.55*(mlen - 4) + 0.35*log(1 + count) + 0.80*cursor_locked + 0.45*(H(q_df) - 1.0) - 0.60).
// When w > 0 and sampler != nullptr, out_fused.sampled_id is redrawn from q_mix, because the verifiers
// need a sampled token that comes from the distribution they are given.
// Returns the applied suffix weight w in [0, 0.96].
inline float fuse_dflash_hpyp_dist(
    const DraftDist& q_df,
    const HpypSuffixDist& hpyp,
    DraftDist& out_fused,
    Sampler* sampler = nullptr,
    int min_match_len = 4
) {
    out_fused = q_df;
    if (hpyp.n_cands <= 0 || hpyp.best_match_len < min_match_len) {
        return 0.0f;
    }

    const float H_df = compute_draft_entropy(q_df);
    const float z = 0.55f * static_cast<float>(hpyp.best_match_len - 4)
                  + 0.35f * std::log(1.0f + static_cast<float>(std::max(0, hpyp.total_count)))
                  + (hpyp.cursor_locked ? 0.80f : 0.0f)
                  + 0.45f * (H_df - 1.0f)
                  - 0.60f;
    const float w = std::clamp(1.0f / (1.0f + std::exp(-std::clamp(z, -12.0f, 12.0f))), 0.0f, 0.96f);
    if (!(w > 1e-5f)) return 0.0f;

    struct Entry { int id; double p; };
    Entry merged[256 + HpypSuffixDist::MAX_CANDS];
    uint32_t raw_n = 0u;

    const uint32_t qn = (q_df.count <= 256u) ? q_df.count : 256u;
    double df_sum = 0.0;
    for (uint32_t i = 0; i < qn; ++i) {
        const double v = static_cast<double>(q_df.cands[i].val);
        const int tok = static_cast<int>(q_df.cands[i].id);
        if (tok >= 0 && std::isfinite(v) && v > 0.0) df_sum += v;
    }
    if (df_sum > 1e-12) {
        const double scale_df = (1.0 - static_cast<double>(w)) / df_sum;
        for (uint32_t i = 0; i < qn; ++i) {
            const double v = static_cast<double>(q_df.cands[i].val);
            const int tok = static_cast<int>(q_df.cands[i].id);
            if (tok >= 0 && std::isfinite(v) && v > 0.0) {
                merged[raw_n++] = Entry{tok, v * scale_df};
            }
        }
    }

    double h_sum = 0.0;
    for (int i = 0; i < hpyp.n_cands && i < HpypSuffixDist::MAX_CANDS; ++i) {
        const double v = static_cast<double>(hpyp.cands[i].prob);
        if (hpyp.cands[i].tok >= 0 && std::isfinite(v) && v > 0.0) h_sum += v;
    }
    if (h_sum > 1e-12) {
        const double scale_h = ((df_sum > 1e-12) ? static_cast<double>(w) : 1.0) / h_sum;
        for (int i = 0; i < hpyp.n_cands && i < HpypSuffixDist::MAX_CANDS; ++i) {
            const double v = static_cast<double>(hpyp.cands[i].prob);
            if (hpyp.cands[i].tok >= 0 && std::isfinite(v) && v > 0.0) {
                merged[raw_n++] = Entry{hpyp.cands[i].tok, v * scale_h};
            }
        }
    }
    if (raw_n == 0u) return 0.0f;

    std::sort(merged, merged + raw_n, [](const Entry& a, const Entry& b) { return a.id < b.id; });
    uint32_t m = 0u;
    for (uint32_t i = 0; i < raw_n; ++i) {
        if (m > 0u && merged[m - 1u].id == merged[i].id) merged[m - 1u].p += merged[i].p;
        else merged[m++] = merged[i];
    }

    std::sort(merged, merged + m, [](const Entry& a, const Entry& b) { return a.p > b.p; });
    if (m > 256u) m = 256u;
    double tot = 0.0;
    for (uint32_t i = 0; i < m; ++i) tot += merged[i].p;
    if (!(tot > 1e-12)) return 0.0f;
    const double inv_tot = 1.0 / tot;

    out_fused.count = m;
    out_fused.q_top1 = static_cast<float>(merged[0].p * inv_tot);
    out_fused.alt_count = 0u;
    for (uint32_t i = 0; i < m; ++i) {
        const float pf = static_cast<float>(merged[i].p * inv_tot);
        out_fused.cands[i] = LogitCand{pf, static_cast<uint32_t>(merged[i].id)};
        if (i > 0u && out_fused.alt_count < 3u) {
            out_fused.alt_id[out_fused.alt_count++] = static_cast<uint32_t>(merged[i].id);
        }
    }

    if (sampler != nullptr) {
        const double r = sampler->uniform01();
        double acc = 0.0;
        uint32_t chosen = 0u;
        for (uint32_t i = 0; i < m; ++i) {
            chosen = i;
            acc += merged[i].p * inv_tot;
            if (r <= acc) break;
        }
        out_fused.sampled_id = static_cast<uint32_t>(merged[chosen].id);
        out_fused.sampled_q = out_fused.cands[chosen].val;
    } else {
        out_fused.sampled_id = static_cast<uint32_t>(merged[0].id);
        out_fused.sampled_q = out_fused.cands[0].val;
    }
    return w;
}

// Online gate that skips speculation (M=1) when plain decoding is expected to be faster.
// Keeps a decayed Beta posterior of the draft acceptance rate and an EMA of the bonus-token entropy,
// and compares the expected tokens per millisecond of M=1 with M in {2, 4, 8, 16}.
class BayesRiskM1Gate {
public:
    struct Config {
        float init_alpha = 5.0f;
        float init_beta = 3.0f;        // Prior mean acceptance = 0.625
        float decay = 0.80f;           // Per-round forgetting factor for the posterior
        float min_mass = 3.0f;
        float max_mass = 16.0f;        // Cap on alpha + beta, which bounds the effective window
        float lcb_z = 0.35f;
        float entropy_thresh = 3.2f;   // Entropy threshold in nats
        float entropy_penalty = 0.08f; // Acceptance discount per nat above the threshold
        int   probe_interval = 4;      // Speculate again after this many consecutive skips
    };

    BayesRiskM1Gate() : cfg_{} { reset(); }
    explicit BayesRiskM1Gate(const Config& cfg) : cfg_(cfg) { reset(); }

    void reset() {
        alpha_ = cfg_.init_alpha;
        beta_ = cfg_.init_beta;
        entropy_ema_ = 1.0f;
        consec_skips_ = 0;
    }

    void observe(int accepted_drafts, int max_drafts, float bonus_entropy = -1.0f) {
        const float d = std::clamp(cfg_.decay, 0.5f, 0.99f);
        alpha_ *= d;
        beta_ *= d;
        if (max_drafts > 0) {
            const int acc = std::clamp(accepted_drafts, 0, max_drafts);
            const int fails = (acc < max_drafts) ? 1 : 0; // Right-censored geometric trials
            alpha_ += static_cast<float>(acc);
            beta_ += static_cast<float>(fails);
        }
        const float mass = alpha_ + beta_;
        if (mass < cfg_.min_mass && mass > 1e-6f) {
            const float s = cfg_.min_mass / mass;
            alpha_ *= s;
            beta_ *= s;
        } else if (mass > cfg_.max_mass) {
            const float s = cfg_.max_mass / mass;
            alpha_ *= s;
            beta_ *= s;
        }
        if (bonus_entropy >= 0.0f && std::isfinite(bonus_entropy)) {
            entropy_ema_ = 0.70f * entropy_ema_ + 0.30f * bonus_entropy;
        }
        consec_skips_ = 0;
    }

    void observe_m1_skip(float bonus_entropy = -1.0f) {
        if (bonus_entropy >= 0.0f && std::isfinite(bonus_entropy)) {
            entropy_ema_ = 0.70f * entropy_ema_ + 0.30f * bonus_entropy;
        }
        ++consec_skips_;
    }

    float accept_mean() const {
        const float m = alpha_ + beta_;
        return (m > 1e-6f) ? std::clamp(alpha_ / m, 0.02f, 0.98f) : 0.5f;
    }

    int consec_skips() const { return consec_skips_; }

    float accept_lcb() const {
        const float m = alpha_ + beta_;
        const float mu = accept_mean();
        const float var = (mu * (1.0f - mu)) / (m + 1.0f);
        return std::clamp(mu - cfg_.lcb_z * std::sqrt(std::max(var, 0.0f)), 0.02f, 0.98f);
    }

    bool should_skip_to_m1(
        float t1_ms,
        float t4_ms,
        float t8_ms,
        float t16_ms = 0.0f,
        float prev_bonus_entropy = -1.0f,
        float margin = 1.0f,
        float t2_ms = 0.0f
    ) const {
        if (cfg_.probe_interval > 0 && consec_skips_ >= cfg_.probe_interval) {
            return false; // Periodic probe, so speculation resumes if acceptance has recovered
        }
        const float t1 = std::max(t1_ms, 1e-3f);
        const float t4 = std::max(t4_ms, t1);
        const float t8 = std::max(t8_ms, t4);

        float a = accept_lcb();
        const float ent = (prev_bonus_entropy >= 0.0f && std::isfinite(prev_bonus_entropy))
            ? (0.5f * prev_bonus_entropy + 0.5f * entropy_ema_)
            : entropy_ema_;
        if (ent > cfg_.entropy_thresh) {
            a = std::max(0.02f, a - cfg_.entropy_penalty * (ent - cfg_.entropy_thresh));
        }

        auto geom_yield = [](float p, int K) -> float {
            if (p >= 0.999f) return static_cast<float>(K + 1);
            return (1.0f - std::pow(p, static_cast<float>(K + 1))) / (1.0f - p);
        };
        const float tp1 = 1.0f / t1;
        float best_spec_tp = std::max(geom_yield(a, 3) / t4, geom_yield(a, 7) / t8);
        if (t2_ms > 0.0f) {
            best_spec_tp = std::max(best_spec_tp, geom_yield(a, 1) / std::max(t2_ms, t1));
        }
        if (t16_ms > 0.0f) {
            best_spec_tp = std::max(best_spec_tp, geom_yield(a, 15) / std::max(t16_ms, t8));
        }
        return tp1 > (best_spec_tp * margin);
    }

private:
    Config cfg_;
    float alpha_ = 6.0f;
    float beta_ = 4.0f;
    float entropy_ema_ = 1.0f;
    int   consec_skips_ = 0;
};

enum class BtvTreeMode : uint8_t {
    AUTO       = 0, // Choose Linear-BTV, KH-BTV or CanOT2-BTV from quantities known before the root draw
    LINEAR_BTV = 1, // Linear-BTV: one stochastic chain
    KH_BTV     = 2, // KH-BTV: deterministic modes S plus the KANT_NEG branch X_K, with chains below both
    CANOT2_BTV = 3, // CanOT2-BTV: ordered without-replacement pair (X_1, X_2), with a chain below each
    GREEDY_PQ  = 4, // Best-first priority-queue expansion (T == 0)
};

struct BtvTreeResult {
    DpSolveResult dp{};
    BtvTreeMode   selected_mode = BtvTreeMode::LINEAR_BTV;
    int           num_dists = 0;       // DraftDist slots written into out_dists[0..num_dists-1]
    float         root_hpyp_weight = 0.0f;
    int           midblock_grafts = 0; // SuffixCache fusions applied at depths 1..4
};

struct DpBranchSpec {
    const int*   toks            = nullptr;
    int          len             = 0;
    float        p_first         = 0.90f; // Conditional probability of the first token
    float        p_step          = 0.97f; // Per-step continuation probability (unused when step_probs != nullptr)
    const float* step_probs      = nullptr; // Optional per-position conditional probabilities [0..len-1]
    uint8_t      branch_id       = 0;
    int16_t      first_dist_idx  = -1;
    uint8_t      first_node_kind = DRAFT_NODE_DET;
    uint8_t      first_wor_rank  = 0;
};

// Candidate tree and priority-queue tree DP, O(M log M). The pool and the heap are fixed-size arrays.
class SubmodularTreeDP {
public:
    SubmodularTreeDP() { reset(0); }

    void reset(int32_t root_tok = 0, uint8_t root_bid = 0) {
        n_cands_ = 1u;
        DpCandidate& r = pool_[0];
        r = DpCandidate{};
        r.joint_p = 1.0;
        r.token_id = root_tok;
        r.parent = -1;
        r.depth = 0;
        r.first_child = -1;
        r.next_sib = -1;
        r.dist_idx = -1;
        r.branch_id = root_bid;
        r.node_kind = DRAFT_NODE_DET;
        r.wor_rank = 0;
    }

    uint32_t num_candidates() const { return n_cands_; }
    const DpCandidate& candidate(uint32_t idx) const { return pool_[idx]; }

    // Return the child of `par` with token_id == tok, or -1 if there is none.
    int32_t find_child(int16_t par, int32_t tok) const {
        if (par < 0 || static_cast<uint32_t>(par) >= n_cands_) return -1;
        int16_t c = pool_[par].first_child;
        while (c >= 0) {
            if (pool_[c].token_id == tok) return static_cast<int32_t>(c);
            c = pool_[c].next_sib;
        }
        return -1;
    }

    static inline double safe_clamp(double v, double lo, double hi) noexcept {
        if (!std::isfinite(v)) return lo;
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    // Add a candidate child under `par` with joint probability `child_joint_p`, or merge into a sibling
    // with the same token_id. Clamps so that joint_p(child) <= joint_p(parent), which solve() relies on.
    int32_t add_candidate_joint(
        int32_t tok,
        int16_t par,
        double child_joint_p,
        uint8_t bid = 0,
        int16_t dist_idx = -1,
        uint8_t node_kind = 0xFFu,
        uint8_t rank = 0u,
        bool merge_if_exists = true
    ) {
        if (par < 0 || static_cast<uint32_t>(par) >= n_cands_) return -1;
        const double par_jp = safe_clamp(pool_[par].joint_p, 0.0, 1.0);
        const double jp = safe_clamp(child_joint_p, 0.0, par_jp);
        const uint8_t resolved_kind = (node_kind == 0xFFu)
            ? static_cast<uint8_t>(dist_idx >= 0 ? DRAFT_NODE_DIST_STD : DRAFT_NODE_DET)
            : node_kind;

        if (merge_if_exists) {
            const int32_t existing = find_child(par, tok);
            if (existing >= 0) {
                DpCandidate& ex = pool_[existing];
                // Combine the probabilities: max for the same branch, noisy-OR within the
                // parent's mass for different branches.
                if (ex.branch_id == bid || par_jp <= 1e-12) {
                    ex.joint_p = std::max(ex.joint_p, jp);
                } else {
                    const double a = safe_clamp(ex.joint_p / par_jp, 0.0, 1.0);
                    const double b = safe_clamp(jp / par_jp, 0.0, 1.0);
                    ex.joint_p = par_jp * (a + b - a * b);
                }
                // A deterministic node may be upgraded to DIST_STD and take the DraftDist index.
                // It is not turned into KANT_NEG.
                if (ex.dist_idx < 0 && dist_idx >= 0 && resolved_kind == DRAFT_NODE_DIST_STD) {
                    ex.dist_idx = dist_idx;
                    ex.node_kind = DRAFT_NODE_DIST_STD;
                    ex.wor_rank = rank;
                }
                return existing;
            }
        }

        if (n_cands_ >= DP_MAX_CANDS) return -1;
        const int16_t idx = static_cast<int16_t>(n_cands_++);
        DpCandidate& n = pool_[idx];
        n = DpCandidate{};
        n.joint_p = jp;
        n.token_id = tok;
        n.parent = par;
        n.depth = static_cast<uint16_t>(pool_[par].depth + 1u);
        n.first_child = -1;
        n.next_sib = pool_[par].first_child;
        pool_[par].first_child = idx;
        n.dist_idx = dist_idx;
        n.branch_id = bid;
        n.node_kind = resolved_kind;
        n.wor_rank = rank;
        return static_cast<int32_t>(idx);
    }

    // Attach a linear chain below `par`, merging with existing prefixes. The chain carries its own
    // joint probability, so a merged prefix does not raise the probabilities after the chains diverge.
    int32_t attach_branch(int16_t par, const DpBranchSpec& spec, int max_depth_cap = 191) {
        if (par < 0 || static_cast<uint32_t>(par) >= n_cands_ || !spec.toks || spec.len <= 0) {
            return par;
        }
        int32_t cur = par;
        double branch_jp = safe_clamp(pool_[par].joint_p, 0.0, 1.0);
        const int lim = std::min(spec.len, max_depth_cap);
        for (int i = 0; i < lim; ++i) {
            if (pool_[cur].depth >= static_cast<uint16_t>(max_depth_cap)) break;
            const double cp = safe_clamp(
                spec.step_probs
                    ? static_cast<double>(spec.step_probs[i])
                    : static_cast<double>(i == 0 ? spec.p_first : spec.p_step),
                0.0, 1.0);
            branch_jp *= cp;
            if (!(branch_jp > 1e-12)) break;
            const int16_t didx = (i == 0) ? spec.first_dist_idx : static_cast<int16_t>(-1);
            const uint8_t nk = (i == 0) ? spec.first_node_kind : static_cast<uint8_t>(DRAFT_NODE_DET);
            const uint8_t rk = (i == 0) ? spec.first_wor_rank : static_cast<uint8_t>(0u);
            cur = add_candidate_joint(spec.toks[i], static_cast<int16_t>(cur), branch_jp,
                                      spec.branch_id, didx, nk, rk, true);
            if (cur < 0) break;
        }
        return cur;
    }

    // Best-first selection over `pool_[0..n_cands_-1]`. joint_p never rises from parent to child, so the first
    // m pops form a rooted subtree with the largest total joint_p of any m-node subtree. Returns the m in
    // [M_min, M_max] with the best total / T_ms[m]. T_ms[1..M_max] is the verify latency in ms per tree size.
    DpSolveResult solve(
        const float* T_ms,
        uint32_t M_max = WIDE_DAG_MAX_NODES,
        uint32_t M_min = 1u
    ) const {
        DpSolveResult res{};
        if (n_cands_ == 0u || !T_ms || M_max == 0u) return res;
        const uint32_t cap = std::min(M_max, std::min(n_cands_, WIDE_DAG_MAX_NODES));
        const uint32_t lo = std::clamp(M_min, 1u, cap);

        struct HeapItem {
            double   joint_p;
            uint16_t depth;
            uint16_t cand_idx;
        };
        struct HeapCmp {
            bool operator()(const HeapItem& a, const HeapItem& b) const {
                if (a.joint_p != b.joint_p) return a.joint_p < b.joint_p;
                if (a.depth != b.depth) return a.depth > b.depth;
                return a.cand_idx > b.cand_idx;
            }
        };

        HeapItem heap_buf[DP_MAX_CANDS];
        uint32_t hsz = 0u;
        auto push = [&](const HeapItem& it) {
            if (hsz >= DP_MAX_CANDS) return;
            heap_buf[hsz++] = it;
            std::push_heap(heap_buf, heap_buf + hsz, HeapCmp{});
        };
        auto pop = [&]() -> HeapItem {
            std::pop_heap(heap_buf, heap_buf + hsz, HeapCmp{});
            return heap_buf[--hsz];
        };

        push(HeapItem{pool_[0].joint_p, pool_[0].depth, 0u});
        double cum_e = 0.0;
        double best_tps = -1.0;
        double best_e = 1.0;
        uint32_t best_m = lo;
        uint32_t count = 0u;

        while (hsz > 0u && count < cap) {
            const HeapItem u = pop();
            res.chosen[count++] = u.cand_idx;
            cum_e += u.joint_p;

            if (count >= lo) {
                const double t_ms = static_cast<double>(T_ms[count]);
                const double tps = (t_ms > 1e-9) ? (1000.0 * cum_e / t_ms) : 0.0;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_e = cum_e;
                    best_m = count;
                }
            }

            int16_t c = pool_[u.cand_idx].first_child;
            while (c >= 0) {
                if (pool_[c].joint_p > 1e-12) {
                    push(HeapItem{pool_[c].joint_p, pool_[c].depth, static_cast<uint16_t>(c)});
                }
                c = pool_[c].next_sib;
            }
        }

        res.popped_count = count;
        if (count == 0u) {
            res.best_m = 0u;
            res.best_expected_emit = 0.0;
            res.best_tps = 0.0;
        } else if (count < lo) {
            res.best_m = count;
            res.best_expected_emit = cum_e;
            const double t_ms = static_cast<double>(T_ms[count]);
            res.best_tps = (t_ms > 1e-9) ? (1000.0 * cum_e / t_ms) : 0.0;
        } else {
            res.best_m = std::min(best_m, count);
            res.best_expected_emit = best_e;
            res.best_tps = std::max(0.0, best_tps);
        }
        return res;
    }

    // Write the chosen prefix `sol.chosen[0..sol.best_m-1]` into `dst`. The pop order is topological.
    void materialize(const DpSolveResult& sol, WideDag& dst, uint32_t base_pos) const {
        dst.reset(base_pos);
        const uint32_t m_lim = std::min(sol.best_m, WIDE_DAG_MAX_NODES);
        if (m_lim == 0u || n_cands_ == 0u) return;

        int16_t cand_to_dag[DP_MAX_CANDS];
        std::fill(cand_to_dag, cand_to_dag + n_cands_, static_cast<int16_t>(-1));

        for (uint32_t i = 0; i < m_lim; ++i) {
            const uint16_t ci = sol.chosen[i];
            if (ci >= n_cands_) break;
            const DpCandidate& cn = pool_[ci];
            const int16_t dag_par = (cn.parent < 0)
                ? static_cast<int16_t>(-1)
                : cand_to_dag[cn.parent];
            if (i > 0u && dag_par < 0) continue;
            const int32_t idx = dst.add_node(
                cn.token_id,
                dag_par,
                cn.dist_idx,
                cn.branch_id,
                static_cast<float>(cn.joint_p),
                cn.node_kind,
                cn.wor_rank
            );
            if (idx < 0) break;
            cand_to_dag[ci] = static_cast<int16_t>(idx);
        }
    }

    // ========================================================================
    // BTV tree builder (Linear-BTV, KH-BTV, CanOT2-BTV, greedy PQ)
    // ========================================================================
    //   - Each stochastic node stores its `DraftDist` in `out_dists[0..max_out_dists-1]`, fetched with
    //     `bigram_dist_fn(int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool`.
    //     When `out_dists` is full, a chain continues with DRAFT_NODE_DET nodes.
    //   - For T > 0 the mode depends only on values known before the root draw:
    //       - Linear-BTV when M_budget <= 2 or q0 has fewer than two modes
    //       - otherwise KH-BTV when `extra_det_toks` are given
    //       - otherwise by estimated yield: Linear-BTV if its yield is highest, CanOT2-BTV if its yield
    //         exceeds that of KH-BTV and q0_top1 < 0.50, else KH-BTV
    //   - For T == 0 the frontier node with the highest joint_p is expanded first.
    //   - The tree size is the m in [M_min, M_max] with the best estimated yield / T_ms[m].
    //   - Optional SuffixCache fusion at the root and at depths 1..4, and optional
    //     OnlineTempCalibrator rescaling per depth.
    // The result is to be verified with `verify_wide_dag_btv(..., out_dists, res.num_dists)`.
    template <typename BigramDistFn>
    BtvTreeResult build_dflash_btv_tree(
        WideDag& dst,
        int32_t root_tok,
        uint32_t base_pos,
        int spine_len,
        const float* T_ms,
        bool sampled,
        Sampler* sampler,
        const DraftDist* dflash_dists,
        DraftDist* out_dists,
        int max_out_dists,
        BigramDistFn&& bigram_dist_fn,
        uint32_t M_max = 8u,
        uint32_t M_min = 1u,
        const int* extra_det_toks = nullptr,
        int num_extra_det = 0,
        const SuffixCache* suffix_cache = nullptr,
        const std::vector<int>* token_history = nullptr,
        int32_t cursor_hint = -1,
        bool cursor_from_sess = true,
        BtvTreeMode forced_mode = BtvTreeMode::AUTO,
        const OnlineTempCalibrator* temp_cal = nullptr,
        float est_accept_rate = -1.0f
    ) {
        BtvTreeResult res{};
        const int len = std::clamp(spine_len, 0, 15);
        const uint32_t cap = std::clamp(M_max, 1u, WIDE_DAG_MAX_NODES);
        const uint32_t lo = std::clamp(M_min, 1u, cap);

        dst.reset(base_pos);
        const int32_t root_id = dst.add_node(root_tok, -1, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
        res.dp.best_m = 1u;
        res.dp.best_expected_emit = 1.0;
        res.dp.best_tps = (T_ms && T_ms[1] > 0.0f) ? (1.0 / static_cast<double>(T_ms[1])) : 1.0;
        if (root_id < 0 || cap <= 1u || len <= 0) {
            return res;
        }

        // Normalized top-K modes of a DraftDist. Merges duplicate ids and drops non-finite or non-positive values.
        auto extract_sorted_modes = [](const DraftDist& q, int* ids, float* probs, int max_k) -> int {
            const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
            if (qn == 0u || max_k <= 0) return 0;
            struct Item { int id; double w; };
            Item tmp[256];
            uint32_t raw_n = 0u;
            double sum = 0.0;
            for (uint32_t i = 0; i < qn; ++i) {
                const double v = static_cast<double>(q.cands[i].val);
                const int tok = static_cast<int>(q.cands[i].id);
                if (tok < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
                tmp[raw_n++] = Item{tok, v};
                sum += v;
            }
            if (raw_n == 0u || !(sum > 1e-12)) return 0;
            std::sort(tmp, tmp + raw_n, [](const Item& a, const Item& b) { return a.id < b.id; });
            uint32_t m = 0u;
            for (uint32_t i = 0; i < raw_n; ++i) {
                if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
                else tmp[m++] = tmp[i];
            }
            std::sort(tmp, tmp + m, [](const Item& a, const Item& b) { return a.w > b.w; });
            const int take = std::min<int>(static_cast<int>(m), max_k);
            const double inv = 1.0 / sum;
            for (int i = 0; i < take; ++i) {
                ids[i] = tmp[i].id;
                probs[i] = static_cast<float>(tmp[i].w * inv);
            }
            return take;
        };

        // 1. Root distribution q0: DFlash 2, with optional OnlineTempCalibrator rescaling and SuffixCache fusion.
        DraftDist q0{};
        bool has_q0 = false;
        bool q0_can_reuse_sampled = false;
        if (dflash_dists && dflash_dists[0].count > 0u) {
            q0 = dflash_dists[0];
            has_q0 = true;
            q0_can_reuse_sampled = true;
        }
        if (has_q0 && temp_cal != nullptr && std::fabs(temp_cal->get(0) - 1.0f) >= 1e-4f) {
            OnlineTempCalibrator::apply_beta_rescaling(q0, temp_cal->get(0), q0);
            q0_can_reuse_sampled = false;
        }
        float q0_pre_hpyp_top1 = 0.0f;
        if (has_q0) {
            int pre_id[1]{};
            float pre_p[1]{};
            if (extract_sorted_modes(q0, pre_id, pre_p, 1) > 0) {
                q0_pre_hpyp_top1 = pre_p[0];
            }
        }
        bool h0_trusted_for_sizing = false;
        if (suffix_cache != nullptr && token_history != nullptr) {
            const HpypSuffixDist h0 = suffix_cache->lookup_hpyp_dist(
                *token_history, root_tok, nullptr, 0, cursor_hint, cursor_from_sess, 16);
            if (h0.n_cands > 0 && h0.best_match_len >= 4) {
                h0_trusted_for_sizing = (h0.best_match_len >= 8 || h0.cursor_locked);
                if (has_q0) {
                    res.root_hpyp_weight = fuse_dflash_hpyp_dist(
                        q0, h0, q0, (sampled && sampler) ? sampler : nullptr, 4);
                    if (res.root_hpyp_weight > 0.0f) {
                        q0_can_reuse_sampled = (sampled && sampler != nullptr);
                    }
                } else {
                    q0.count = static_cast<uint32_t>(std::min(h0.n_cands, HpypSuffixDist::MAX_CANDS));
                    q0.q_top1 = h0.cands[0].prob;
                    q0.sampled_id = static_cast<uint32_t>(h0.cands[0].tok);
                    q0.sampled_q = h0.cands[0].prob;
                    q0.alt_count = 0u;
                    for (uint32_t i = 0; i < q0.count; ++i) {
                        q0.cands[i] = LogitCand{h0.cands[i].prob, static_cast<uint32_t>(h0.cands[i].tok)};
                        if (i > 0u && q0.alt_count < 3u) {
                            q0.alt_id[q0.alt_count++] = static_cast<uint32_t>(h0.cands[i].tok);
                        }
                    }
                    has_q0 = (q0.count > 0u);
                    res.root_hpyp_weight = 1.0f;
                    q0_can_reuse_sampled = false;
                }
            }
        }
        if (!has_q0) return res;

        int q0_ids[8]{};
        float q0_probs[8]{};
        const int n_q0_modes = extract_sorted_modes(q0, q0_ids, q0_probs, 8);
        if (n_q0_modes <= 0) return res;
        const float q0_top1 = q0_probs[0];
        const float q0_top2 = (n_q0_modes >= 2) ? q0_probs[1] : 0.0f;
        // For M_budget sizing, cap the fused top-1 at its value before fusion unless the match has >= 8 tokens
        // or is cursor-locked. A 4 to 7 token match may be a chance collision and should not enlarge the tree.
        const float q0_sizing_top1 =
            (res.root_hpyp_weight > 0.0f && q0_pre_hpyp_top1 > 0.0f && !h0_trusted_for_sizing)
                ? std::min(q0_top1, q0_pre_hpyp_top1)
                : q0_top1;

        // 2. Choose M_budget in [M_min, M_max] from the estimated yield of each mode.
        //    Constraint for T > 0: when `sampled` is true, `dflash_dists[1..len-1]` must not be read here.
        //    `DFlashEngine::select_sampled()` generates them conditioned on the draw
        //    `X_0 = dflash_dists[0].sampled_id`, so `M_budget`, `mode` and `root_k` may depend only on `q0`,
        //    `extra_det_toks`, `T_ms` and the `est_accept_rate` of earlier rounds.
        const bool is_greedy_pq = (!sampled || !sampler || forced_mode == BtvTreeMode::GREEDY_PQ);
        const bool has_est_alpha = (est_accept_rate > 0.02f && est_accept_rate < 0.99f && std::isfinite(est_accept_rate));
        // T == 0: the caller already calibrates the temperature of `dflash_dists` (cal_temp up to 2.5 in
        // src/models/qwen38/qwen38.mm), so q0 and c_probs are not calibrated again here. A gamma in [1, 1.30] is
        // applied only when est_accept_rate < 0.35.
        const float greedy_gamma = (!sampled && has_est_alpha)
            ? std::clamp(1.0f + 0.85f * std::max(0.0f, 0.35f - est_accept_rate), 1.0f, 1.30f)
            : 1.0f;
        double alpha_d[16]{};
        for (int d = 0; d < len; ++d) {
            float qm = (d == 0) ? q0_sizing_top1
                : ((!sampled && dflash_dists && dflash_dists[d].count > 0u)
                       ? static_cast<float>(safe_clamp(static_cast<double>(dflash_dists[d].q_top1), 0.05, 0.99))
                       : static_cast<float>(std::max(0.10, static_cast<double>(q0_sizing_top1) * std::pow(0.92, static_cast<double>(d)))));
            double a = sampled ? safe_clamp(1.0 - 0.68 * (1.0 - static_cast<double>(qm)), 0.08, 0.98)
                               : safe_clamp(std::pow(static_cast<double>(qm), static_cast<double>(greedy_gamma)), 0.03, 0.99);
            if (has_est_alpha) {
                if (sampled) {
                    // Blend the caller's measured acceptance rate (0.70) with the estimate from q0 (0.30).
                    const double depth_decay = std::pow(0.96, static_cast<double>(d));
                    const double emp_a = safe_clamp(static_cast<double>(est_accept_rate) * depth_decay, 0.05, 0.98);
                    a = 0.70 * emp_a + 0.30 * a;
                } else {
                    const double depth_decay = std::pow(0.95, static_cast<double>(d));
                    a = safe_clamp(a * depth_decay, 0.03, 0.98);
                }
            }
            if (sampled && d >= 1) {
                // Small lift for BTV recovery at depth >= 1. The lift is at most 1.2, the result at most 0.985.
                const double btv_lift = 1.0 + 0.05 * static_cast<double>(std::min(d, 4)) * (1.0 - a);
                a = std::min(0.985, a * btv_lift);
            }
            alpha_d[d] = a;
        }

        // Estimated expected yield of Linear-BTV, KH-BTV and CanOT2-BTV at budget m.
        auto chain_tail_yield = [&](int extra_len, double decay_fac) -> double {
            double y = 1.0, surv = 1.0;
            const int lim = std::min(extra_len, len - 1);
            for (int d = 1; d <= lim; ++d) {
                surv *= std::min(0.985, alpha_d[d] * decay_fac);
                y += surv;
            }
            return y;
        };
        auto eval_mode_yields = [&](uint32_t m, double& out_lin, double& out_kh, double& out_ot2) {
            out_lin = 1.0; out_kh = 1.0; out_ot2 = 1.0;
            if (m < 2u) return;
            const int rem = static_cast<int>(m - 1u);
            // Linear-BTV: one chain of depth min(len, rem)
            double surv = 1.0;
            const int dlim = std::min(len, rem);
            for (int d = 0; d < dlim; ++d) {
                surv *= alpha_d[d];
                out_lin += surv;
            }
            out_kh = out_lin;
            out_ot2 = out_lin;
            if (m < 3u || n_q0_modes < 2) return;
            const double a0 = alpha_d[0];
            const double q1m = static_cast<double>(q0_sizing_top1);
            // KH-BTV: mode s_0 (length 1 + extra_p) and residual X_K (length 1 + extra_s)
            const int rem_kh = rem - 2;
            const int extra_p = (rem_kh <= 1) ? rem_kh : std::min(len - 1, (rem_kh * 2 + 2) / 3);
            const int extra_s = rem_kh - extra_p;
            const double p_s0 = q1m;
            const double p_xk = sampled ? std::min(1.0 - p_s0, (1.0 - q1m) * std::min(0.98, a0 + 0.12 * q1m))
                                        : static_cast<double>(q0_top2);
            out_kh = 1.0 + p_s0 * chain_tail_yield(extra_p, 1.0) + p_xk * chain_tail_yield(extra_s, 0.92);
            // CanOT2-BTV: ordered pair (X_1, X_2) without replacement, lengths (1 + extra1, 1 + extra2)
            const int rem_ot = rem - 2;
            const int extra1 = (rem_ot + 1) / 2;
            const int extra2 = rem_ot - extra1;
            const double a0_ot2 = std::min(0.99, a0 + (1.0 - a0) * (1.0 - q1m) * 0.58);
            const double w_slot1 = 0.56;
            out_ot2 = 1.0 + (a0_ot2 * w_slot1) * chain_tail_yield(extra1, 1.0)
                          + (a0_ot2 * (1.0 - w_slot1)) * chain_tail_yield(extra2, 0.92);
        };

        uint32_t M_budget = cap;
        if (T_ms != nullptr && !is_greedy_pq) {
            double best_tp = -1.0;
            double best_el = 1.0;
            uint32_t best_m = lo;
            for (uint32_t m = lo; m <= cap; ++m) {
                const double tm = static_cast<double>(T_ms[m]);
                if (!(tm > 1e-9)) continue;
                double e_lin = 1.0, e_kh = 1.0, e_ot2 = 1.0;
                eval_mode_yields(m, e_lin, e_kh, e_ot2);
                const double el = std::max({e_lin, e_kh, e_ot2});
                const double tp = el / tm;
                if (tp > best_tp + 1e-12 || (std::fabs(tp - best_tp) <= 1e-12 && m > best_m)) {
                    best_tp = tp;
                    best_el = el;
                    best_m = m;
                }
            }
            M_budget = best_m;
            res.dp.best_m = best_m;
            res.dp.best_expected_emit = best_el;
            res.dp.best_tps = best_tp;
        } else {
            res.dp.best_m = cap;
        }

        if (!is_greedy_pq && M_budget <= 1u) {
            return res; // M=1: the tree is the root only
        }

        // Fetch the DraftDist for a child at `child_depth_idx` (the DAG depth of parent_node, >= 1), with
        // optional OnlineTempCalibrator rescaling and SuffixCache fusion at depths 1..4.
        // `parent_on_gpu_spine` is true only when the whole ancestor path of `parent_node` equals
        // `dflash_dists[0..child_depth_idx-1].sampled_id`. Otherwise `dflash_dists[d].sampled_id` must
        // not be reused: it was drawn for a different prefix.
        auto fetch_child_dist = [&](int child_depth_idx, int32_t parent_node, bool allow_spine_fb,
                                    bool parent_on_gpu_spine, DraftDist& out_q, bool& out_can_reuse) -> bool {
            out_can_reuse = false;
            bool ok = false;
            if (child_depth_idx >= 1 && child_depth_idx < len) {
                ok = bigram_dist_fn(child_depth_idx, dst.token_id[parent_node], out_q);
                if (!ok && allow_spine_fb && dflash_dists && dflash_dists[child_depth_idx].count > 0u) {
                    out_q = dflash_dists[child_depth_idx];
                    ok = true;
                    out_can_reuse = parent_on_gpu_spine;
                }
                if (ok && temp_cal != nullptr && std::fabs(temp_cal->get(child_depth_idx) - 1.0f) >= 1e-4f) {
                    OnlineTempCalibrator::apply_beta_rescaling(out_q, temp_cal->get(child_depth_idx), out_q);
                    out_can_reuse = false;
                }
                // SuffixCache fusion at depths 1..4.
                if (suffix_cache != nullptr && token_history != nullptr &&
                    child_depth_idx >= 1 && child_depth_idx <= 4) {
                    int path_rev[8]{};
                    int plen = 0;
                    int32_t cur = parent_node;
                    while (cur > 0 && plen < 8) {
                        path_rev[plen++] = dst.token_id[cur];
                        cur = dst.parent[cur];
                    }
                    int path_fwd[8]{};
                    for (int i = 0; i < plen; ++i) path_fwd[i] = path_rev[plen - 1 - i];
                    if (plen == child_depth_idx) {
                        const HpypSuffixDist hm = suffix_cache->lookup_hpyp_dist(
                            *token_history, root_tok, path_fwd, plen, cursor_hint, cursor_from_sess, 16);
                        if (hm.n_cands > 0 && hm.best_match_len >= 6) {
                            if (ok) {
                                const float wm = fuse_dflash_hpyp_dist(
                                    out_q, hm, out_q, (sampled && sampler) ? sampler : nullptr, 6);
                                if (wm > 0.0f) {
                                    ++res.midblock_grafts;
                                    out_can_reuse = (sampled && sampler != nullptr);
                                }
                            } else {
                                out_q.count = static_cast<uint32_t>(
                                    std::min(hm.n_cands, HpypSuffixDist::MAX_CANDS));
                                out_q.q_top1 = hm.cands[0].prob;
                                out_q.sampled_id = static_cast<uint32_t>(hm.cands[0].tok);
                                out_q.sampled_q = hm.cands[0].prob;
                                out_q.alt_count = 0u;
                                for (uint32_t i = 0; i < out_q.count; ++i) {
                                    out_q.cands[i] = LogitCand{
                                        hm.cands[i].prob, static_cast<uint32_t>(hm.cands[i].tok)};
                                    if (i > 0u && out_q.alt_count < 3u) {
                                        out_q.alt_id[out_q.alt_count++] =
                                            static_cast<uint32_t>(hm.cands[i].tok);
                                    }
                                }
                                ok = (out_q.count > 0u);
                                out_can_reuse = false;
                                if (ok) ++res.midblock_grafts;
                            }
                        }
                    }
                }
            }
            return ok && out_q.count > 0u;
        };

        // 3. T == 0: best-first expansion up to `cap` nodes by calibrated joint probability. `cum_el[m]` is
        //    the expected token count of the first m nodes. The tree is cut to the m in [lo, n_built] with
        //    the largest cum_el[m] / T_ms[m].
        if (is_greedy_pq) {
            res.selected_mode = BtvTreeMode::GREEDY_PQ;
            struct Frontier {
                int16_t parent_dag;
                int32_t tok;
                int     depth;       // DAG depth of candidate (1..len)
                float   joint_p;     // Calibrated reach probability: orders the frontier and feeds cum_el
                uint8_t bid;
                bool    is_spine;
            };
            static constexpr int MAX_FRONT = 256;
            Frontier front[MAX_FRONT];
            int n_front = 0;

            auto push_front = [&](int16_t par, int32_t tok, int depth, float jp, uint8_t bid, bool sp) {
                if (tok < 0 || depth > len || !(jp > 1e-7f) || n_front >= MAX_FRONT) return;
                for (int i = 0; i < n_front; ++i) {
                    if (front[i].parent_dag == par && front[i].tok == tok) {
                        if (jp > front[i].joint_p) front[i].joint_p = jp;
                        return;
                    }
                }
                front[n_front++] = Frontier{par, tok, depth, jp, bid, sp};
            };

            // Root calibration: with an untrusted suffix match the root probabilities are scaled so that top-1
            // does not exceed its value before fusion. cal_prob applies q^greedy_gamma and a 0.95 depth decay.
            const float hpyp_root_cap =
                (res.root_hpyp_weight > 0.0f && q0_pre_hpyp_top1 > 0.0f && !h0_trusted_for_sizing && q0_top1 > 1e-6f)
                    ? std::min(1.0f, q0_pre_hpyp_top1 / q0_top1)
                    : 1.0f;
            auto cal_prob = [&](float p_raw, int depth_idx) -> float {
                const float pc = (greedy_gamma > 1.001f) ? std::pow(std::clamp(p_raw, 0.0f, 1.0f), greedy_gamma) : p_raw;
                return (depth_idx > 0 && has_est_alpha) ? (pc * std::pow(0.95f, static_cast<float>(depth_idx))) : pc;
            };

            // Seed the frontier with extra_det_toks and the top modes of q0.
            int seed_bid = 0;
            if (extra_det_toks && num_extra_det > 0) {
                const float det_base = h0_trusted_for_sizing
                    ? 0.90f
                    : std::clamp(cal_prob(q0_sizing_top1, 0) + 0.03f, 0.25f, 0.85f);
                for (int i = 0; i < num_extra_det && i < 4; ++i) {
                    if (extra_det_toks[i] >= 0) {
                        push_front(0, extra_det_toks[i], 1,
                                   std::max(0.10f, det_base - 0.05f * static_cast<float>(i)),
                                   static_cast<uint8_t>(seed_bid++), i == 0);
                    }
                }
            }
            for (int i = 0; i < std::min(n_q0_modes, 6); ++i) {
                push_front(0, q0_ids[i], 1, cal_prob(q0_probs[i] * hpyp_root_cap, 0), static_cast<uint8_t>(i), i == 0);
            }

            double cum_el[WIDE_DAG_MAX_NODES + 1]{};
            cum_el[1] = 1.0;

            while (dst.n_nodes < cap && n_front > 0) {
                int best_i = 0;
                for (int i = 1; i < n_front; ++i) {
                    if (front[i].joint_p > front[best_i].joint_p) best_i = i;
                }
                const Frontier cur = front[best_i];
                front[best_i] = front[--n_front];

                if (dst.find_child(cur.parent_dag, cur.tok) >= 0) continue;
                const int32_t nid = dst.add_node(
                    cur.tok, cur.parent_dag, -1, cur.bid, cur.joint_p, DRAFT_NODE_DET, 0u);
                if (nid < 0) break;
                cum_el[dst.n_nodes] = cum_el[dst.n_nodes - 1u] + static_cast<double>(cur.joint_p);

                if (cur.depth < len && dst.n_nodes < cap) {
                    DraftDist cq{};
                    bool dummy_reuse = false;
                    if (fetch_child_dist(cur.depth, nid, cur.is_spine, false, cq, dummy_reuse)) {
                        int c_ids[4]{};
                        float c_probs[4]{};
                        const int nc = extract_sorted_modes(cq, c_ids, c_probs, 4);
                        for (int k = 0; k < nc; ++k) {
                            push_front(static_cast<int16_t>(nid), c_ids[k], cur.depth + 1,
                                       cur.joint_p * cal_prob(c_probs[k], cur.depth), cur.bid, cur.is_spine && (k == 0));
                        }
                    }
                }
            }

            const uint32_t n_built = dst.n_nodes;
            uint32_t best_m = n_built;
            double best_el = cum_el[n_built];
            double best_tp = (T_ms && T_ms[n_built] > 0.0f) ? (best_el / static_cast<double>(T_ms[n_built])) : best_el;
            if (T_ms != nullptr && n_built >= 1u) {
                const uint32_t m_lo = std::min(lo, n_built);
                best_tp = -1.0;
                best_m = m_lo;
                for (uint32_t m = m_lo; m <= n_built; ++m) {
                    const double tm = static_cast<double>(T_ms[m]);
                    if (!(tm > 1e-9)) continue;
                    const double tp = cum_el[m] / tm;
                    if (tp > best_tp + 1e-12 || (std::fabs(tp - best_tp) <= 1e-12 && m > best_m)) {
                        best_tp = tp;
                        best_el = cum_el[m];
                        best_m = m;
                    }
                }
                // The prefix [0..best_m-1] is closed under parents (parent[u] < u, mask64 bits <= u).
                dst.n_nodes = best_m;
            }
            res.dp.best_m = dst.n_nodes;
            res.dp.best_expected_emit = best_el;
            res.dp.best_tps = best_tp;
            return res;
        }

        // 4. T > 0: choose the mode by estimated yield, using only q0_top1, extra_det_toks and the
        //    est_accept_rate of earlier rounds (see the constraint in step 2).
        const bool has_extra_det = (extra_det_toks != nullptr && num_extra_det > 0);
        BtvTreeMode mode = forced_mode;
        if (mode == BtvTreeMode::AUTO) {
            if (M_budget <= 2u || n_q0_modes < 2) {
                mode = BtvTreeMode::LINEAR_BTV;
            } else if (has_extra_det) {
                mode = BtvTreeMode::KH_BTV;
            } else {
                double e_lin = 1.0, e_kh = 1.0, e_ot2 = 1.0;
                eval_mode_yields(M_budget, e_lin, e_kh, e_ot2);
                if (e_lin >= e_kh && e_lin >= e_ot2) {
                    mode = BtvTreeMode::LINEAR_BTV;
                } else if (e_ot2 > e_kh && q0_top1 < 0.50f) {
                    mode = BtvTreeMode::CANOT2_BTV;
                } else {
                    mode = BtvTreeMode::KH_BTV;
                }
            }
        }

        // Copy q into the next free slot of out_dists[]. Returns -1 when it is full.
        auto alloc_dist = [&](const DraftDist& q) -> int16_t {
            if (!out_dists || res.num_dists >= max_out_dists) return -1;
            const int slot = res.num_dists++;
            out_dists[slot] = q;
            return static_cast<int16_t>(slot);
        };

        // Extend a stochastic chain below `start_node`, one DraftDist per node.
        const int gpu_sampled_0 = (dflash_dists && dflash_dists[0].count > 0u)
            ? static_cast<int>(dflash_dists[0].sampled_id) : -1;
        auto extend_btv_chain = [&](int32_t start_node, int start_child_depth, int extra_steps,
                                    uint8_t bid, bool allow_spine_fb, bool start_on_gpu_spine) -> int32_t {
            int32_t cur = start_node;
            int d = start_child_depth;
            bool on_gpu_spine = start_on_gpu_spine;
            for (int step = 0; step < extra_steps && d < len && dst.n_nodes < M_budget && cur >= 0; ++step, ++d) {
                DraftDist cq{};
                bool can_reuse = false;
                if (!fetch_child_dist(d, cur, allow_spine_fb, on_gpu_spine, cq, can_reuse)) break;
                const int16_t didx = alloc_dist(cq);
                if (didx >= 0) {
                    float q_tok = 0.0f;
                    const int tok = sampler->sample_draft_conditional(cq, nullptr, 0, q_tok, can_reuse);
                    if (tok < 0 || dst.find_child(static_cast<int16_t>(cur), tok) >= 0) break;
                    cur = dst.add_node(
                        tok, static_cast<int16_t>(cur), didx, bid, q_tok, DRAFT_NODE_DIST_STD, 0u);
                    on_gpu_spine = (on_gpu_spine && can_reuse && dflash_dists &&
                                    tok == static_cast<int>(dflash_dists[d].sampled_id));
                } else {
                    // out_dists is full: continue with the top-1 mode as a deterministic node.
                    int tids[1]{};
                    float tps[1]{};
                    if (extract_sorted_modes(cq, tids, tps, 1) <= 0) break;
                    if (dst.find_child(static_cast<int16_t>(cur), tids[0]) >= 0) break;
                    cur = dst.add_node(
                        tids[0], static_cast<int16_t>(cur), -1, bid, tps[0], DRAFT_NODE_DET, 0u);
                    on_gpu_spine = false;
                }
            }
            return cur;
        };

        // q0 takes slot 0 of out_dists.
        const int16_t root_didx = alloc_dist(q0);
        if (root_didx < 0) {
            // No out_dists capacity: fall back to the top-1 mode as a deterministic node.
            res.selected_mode = BtvTreeMode::LINEAR_BTV;
            dst.add_node(q0_ids[0], 0, -1, 0u, q0_top1, DRAFT_NODE_DET, 0u);
            res.dp.best_m = dst.n_nodes;
            return res;
        }

        // CanOT2-BTV. Falls back to LINEAR_BTV when prepare_canot2_proposals returns false.
        if (mode == BtvTreeMode::CANOT2_BTV && M_budget >= 3u) {
            int x1 = -1, x2 = -1;
            float q1 = 0.0f, q2c = 0.0f;
            if (sampler->prepare_canot2_proposals(q0, x1, x2, q1, q2c, nullptr, 0, q0_can_reuse_sampled)) {
                res.selected_mode = BtvTreeMode::CANOT2_BTV;
                const int32_t n1 = dst.add_node(x1, 0, root_didx, 0u, q1, DRAFT_NODE_CANOT2, 0u);
                const int32_t n2 = dst.add_node(x2, 0, root_didx, 16u, q2c, DRAFT_NODE_CANOT2, 1u);
                const bool n1_gpu_spine = (q0_can_reuse_sampled && x1 == gpu_sampled_0);
                const int rem = static_cast<int>(M_budget - dst.n_nodes);
                if (rem > 0) {
                    const int extra1 = (rem + 1) / 2; // branch lengths: M=8 -> 4+3, M=4 -> 2+1, M=16 -> 8+7
                    const int extra2 = rem - extra1;
                    const int32_t end1 = extend_btv_chain(n1, 1, extra1, 0u, true, n1_gpu_spine);
                    (void)extend_btv_chain(n2, 1, extra2, 16u, false, false);
                    // Give the slots that branch 2 did not use to branch 1.
                    if (dst.n_nodes < M_budget && end1 >= 0) {
                        const int left = static_cast<int>(M_budget - dst.n_nodes);
                        (void)extend_btv_chain(end1, static_cast<int>(dst.depth[end1]), left, 0u, true, false);
                    }
                }
                res.dp.best_m = dst.n_nodes;
                return res;
            }
            mode = BtvTreeMode::LINEAR_BTV;
        }

        if (mode == BtvTreeMode::KH_BTV && M_budget >= 3u) {
            res.selected_mode = BtvTreeMode::KH_BTV;
            const int safe_extra_det = has_extra_det ? std::min(num_extra_det, 8) : 0;
            int root_k = (M_budget >= 10u && q0_top1 < 0.58f && q0_top2 >= 0.12f) ? 3 : 2;
            if (safe_extra_det > 0) root_k = std::max(root_k, safe_extra_det + 1);
            root_k = std::clamp(root_k, 2, std::min<int>(4, static_cast<int>(M_budget - 1u)));

            int det_toks[8]{};
            int n_det = 0;
            int stoch_tok = -1;
            float stoch_q = 0.0f;
            bool reused_s = false;
            sampler->prepare_kh_proposals(
                q0, root_k, extra_det_toks, safe_extra_det,
                det_toks, n_det, stoch_tok, stoch_q, reused_s, q0_can_reuse_sampled);

            int32_t det_nodes[8]{};
            int added_det = 0;
            for (int i = 0; i < n_det && dst.n_nodes < M_budget; ++i) {
                if (dst.find_child(0, det_toks[i]) >= 0) continue;
                const uint8_t bid = static_cast<uint8_t>(i * 16);
                const float pr = (i < n_q0_modes) ? q0_probs[i] : 0.1f;
                const int32_t nid = dst.add_node(
                    det_toks[i], 0, -1, bid, pr, DRAFT_NODE_DET, static_cast<uint8_t>(i));
                if (nid >= 0) det_nodes[added_det++] = nid;
            }

            int32_t stoch_node = -1;
            if (stoch_tok >= 0 && dst.n_nodes < M_budget && dst.find_child(0, stoch_tok) < 0) {
                stoch_node = dst.add_node(
                    stoch_tok, 0, root_didx, 112u, stoch_q, DRAFT_NODE_KANT_NEG, 0u);
            }

            // The primary chain continues under det_nodes[0]. Shorter chains continue under X_K (stoch_node)
            // and under the other deterministic modes.
            const int rem = static_cast<int>(M_budget - dst.n_nodes);
            if (rem > 0) {
                int extra_prim = 0;
                int extra_stoch = 0;
                int extra_other = 0;
                if (added_det > 0 && stoch_node >= 0) {
                    if (added_det == 1) {
                        // About two thirds of the remainder go to the primary chain, limited by len - 1.
                        // M=8 (rem=5): primary +4, stoch +1. M=4 (rem=1): primary +1, stoch +0.
                        // M=16 (rem=13): primary +9, stoch +4 when len >= 10.
                        extra_prim = (rem <= 1) ? rem : std::min(len - 1, (rem * 2 + 2) / 3);
                        extra_stoch = rem - extra_prim;
                    } else {
                        extra_prim = std::min(len - 1, std::max(1, rem / 2));
                        const int left = rem - extra_prim;
                        extra_stoch = (left + 1) / 2;
                        extra_other = left - extra_stoch;
                    }
                } else if (added_det > 0) {
                    extra_prim = rem;
                } else if (stoch_node >= 0) {
                    extra_stoch = rem;
                }

                const bool prim_gpu_spine =
                    (added_det > 0 && q0_can_reuse_sampled && dst.token_id[det_nodes[0]] == gpu_sampled_0);
                int32_t end_prim = (added_det > 0)
                    ? extend_btv_chain(det_nodes[0], 1, extra_prim, 0u, true, prim_gpu_spine)
                    : -1;
                if (stoch_node >= 0 && extra_stoch > 0) {
                    (void)extend_btv_chain(stoch_node, 1, extra_stoch, 112u, false, false);
                }
                for (int i = 1; i < added_det && extra_other > 0 && dst.n_nodes < M_budget; ++i) {
                    const int share = std::max(1, extra_other / (added_det - i));
                    const uint32_t before = dst.n_nodes;
                    (void)extend_btv_chain(det_nodes[i], 1, share, static_cast<uint8_t>(i * 16), false, false);
                    extra_other -= static_cast<int>(dst.n_nodes - before);
                }
                if (dst.n_nodes < M_budget && end_prim >= 0) {
                    const int left = static_cast<int>(M_budget - dst.n_nodes);
                    (void)extend_btv_chain(end_prim, static_cast<int>(dst.depth[end_prim]), left, 0u, true, false);
                }
            }
            res.dp.best_m = dst.n_nodes;
            return res;
        }

        // LINEAR_BTV, also the fallback: one stochastic chain of up to M_budget - 1 nodes.
        res.selected_mode = BtvTreeMode::LINEAR_BTV;
        float q_x0 = 0.0f;
        const int x0 = sampler->sample_draft_conditional(q0, nullptr, 0, q_x0, q0_can_reuse_sampled);
        if (x0 >= 0) {
            const int32_t n0 = dst.add_node(x0, 0, root_didx, 0u, q_x0, DRAFT_NODE_DIST_STD, 0u);
            const bool n0_gpu_spine = (q0_can_reuse_sampled && x0 == gpu_sampled_0);
            if (n0 >= 0 && dst.n_nodes < M_budget) {
                (void)extend_btv_chain(n0, 1, static_cast<int>(M_budget - dst.n_nodes), 0u, true, n0_gpu_spine);
            }
        }
        res.dp.best_m = dst.n_nodes;
        return res;
    }

private:
    uint32_t    n_cands_ = 0u;
    DpCandidate pool_[DP_MAX_CANDS]{};
};

} // namespace mi
