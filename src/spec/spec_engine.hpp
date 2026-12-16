#pragma once

#include "../core/sampler.hpp"
#include "bitscreen_head.hpp"
#include "dyn_horizon.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mi::spec {

// Architectural speculative capabilities per model family.
// Guardrail: Wide-DAG is strictly gated on supports_tree_gdn (Qwen3.8 dense GDN = true; Qwen4 MoE = false).
struct SpecCapabilities {
    bool supports_tree_gdn = false;  // true only for dense tree-tape GDN models (Qwen3.8)
    bool supports_dflash2  = false;
    bool supports_mtp      = false;
    bool supports_pld      = true;

    constexpr bool supports_wide_dag() const noexcept {
        return supports_tree_gdn;
    }

    static constexpr SpecCapabilities qwen38(bool has_dflash2, bool has_mtp) noexcept {
        return SpecCapabilities{true, has_dflash2, has_mtp, true};
    }

    static constexpr SpecCapabilities qwen4_moe(bool has_dflash2, bool has_mtp) noexcept {
        return SpecCapabilities{false, has_dflash2, has_mtp, true};
    }
};

// Incremental 31 KB packed GPU SeenBitset host mirror: (V + 31) / 32 uint32 words.
// Syncs O(delta) new seen tokens per step and resets cleanly on Sampler epoch/instance change.
class SeenBitsetMirror {
public:
    static constexpr size_t word_count_for(uint32_t vocab_size) noexcept {
        return (static_cast<size_t>(vocab_size) + 31u) >> 5u;
    }

    static constexpr size_t byte_size_for(uint32_t vocab_size) noexcept {
        return word_count_for(vocab_size) * sizeof(uint32_t);
    }

    void reset(uint32_t* gpu_words, uint32_t vocab_size) noexcept {
        if (gpu_words != nullptr) {
            for (int tok : set_tokens_) {
                if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size) {
                    gpu_words[static_cast<uint32_t>(tok) >> 5u] &= ~(1u << (static_cast<uint32_t>(tok) & 31u));
                }
            }
        }
        set_tokens_.clear();
        sampler_id_ = 0;
        seen_epoch_ = 0;
        synced_n_ = 0;
    }

    // Incrementally syncs Sampler::seen_tokens() into `gpu_words` (zero-copy MTLBuffer contents).
    void sync(const Sampler* sampler, uint32_t* gpu_words, uint32_t vocab_size) {
        if (sampler == nullptr || gpu_words == nullptr || vocab_size == 0u) return;
        const uint64_t sid = sampler->instance_id();
        const uint64_t ep  = sampler->seen_epoch();
        const auto& toks   = sampler->seen_tokens();
        if (sid != sampler_id_ || ep != seen_epoch_ || toks.size() < synced_n_) {
            reset(gpu_words, vocab_size);
            sampler_id_ = sid;
            seen_epoch_ = ep;
        }
        for (size_t i = synced_n_; i < toks.size(); ++i) {
            const int tok = toks[i];
            if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size) {
                const uint32_t u = static_cast<uint32_t>(tok);
                const uint32_t bit = 1u << (u & 31u);
                if ((gpu_words[u >> 5u] & bit) == 0u) {
                    gpu_words[u >> 5u] |= bit;
                    set_tokens_.push_back(tok);
                }
            }
        }
        synced_n_ = toks.size();
    }

    size_t set_count() const noexcept { return set_tokens_.size(); }

private:
    std::vector<int> set_tokens_;
    uint64_t sampler_id_ = 0;
    uint64_t seen_epoch_ = 0;
    size_t   synced_n_   = 0;
};

} // namespace mi::spec
