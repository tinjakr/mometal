// Host n-gram hash for Qwen4 per-layer embeddings (PLE), pure C++20.
// Bit-exact with the reference int64 arithmetic in mlx-lm layers.py.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4m {

struct PleHashConfig {
    uint64_t vocab_size = 248320;
    uint64_t ngram_vocab_size_base = 524288;
    uint64_t seed = 42;
    uint32_t ngram_size = 5;
    uint32_t heads_per_ngram = 4;
    uint32_t ple_index = 0;
    int64_t eos = 248044;
};

inline uint64_t ple_splitmix64(uint64_t v) {
    constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull;
    constexpr uint64_t kM1 = 0xBF58476D1CE4E5B9ull;
    constexpr uint64_t kM2 = 0x94D049BB133111EBull;
    v = v + kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}

inline bool ple_is_prime(uint64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

inline uint64_t ple_nth_prime_after(uint64_t start, uint32_t count) {
    uint64_t p = start;
    for (uint32_t i = 0; i < count; ++i) {
        p += 1;
        while (!ple_is_prime(p)) p += 1;
    }
    return p;
}

inline std::vector<uint64_t> ple_ngram_multipliers(uint64_t vocab_size, uint32_t ngram_size, uint64_t seed) {
    constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull;
    const uint64_t i63 = (1ull << 63) - 1ull;
    uint64_t half = i63 / (vocab_size > 0 ? vocab_size : 1ull) / 2ull;
    if (half < 1) half = 1;
    std::vector<uint64_t> m(ngram_size);
    for (uint32_t i = 0; i < ngram_size; ++i)
        m[i] = 2ull * (ple_splitmix64(seed + kGamma * (i + 1ull)) % half) + 1ull;
    return m;
}

struct PleHash {
    PleHashConfig cfg;
    uint32_t heads = 0;
    std::vector<uint64_t> sizes;
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> mults;

    explicit PleHash(const PleHashConfig& c) : cfg(c) {
        constexpr uint64_t kPrime1 = 10007ull;
        if (c.ngram_size < 2 || c.heads_per_ngram < 1 || c.vocab_size < 1)
            throw std::invalid_argument("PleHash: bad n-gram config");
        heads = (c.ngram_size - 1) * c.heads_per_ngram;
        uint64_t total = 0;
        for (uint32_t h = 0; h < heads; ++h) {
            const uint32_t g = c.ple_index * heads + h;
            const uint64_t s = ple_nth_prime_after(c.ngram_vocab_size_base - 1, g + 1);
            sizes.push_back(s);
            offsets.push_back(total);
            total += s;
        }
        mults = ple_ngram_multipliers(c.vocab_size, c.ngram_size, c.seed + kPrime1 * c.ple_index);
    }

    void rows(const int32_t* tokens, uint32_t M, std::vector<int64_t>& hist, uint32_t* rows_out) const {
        const uint32_t n = cfg.ngram_size, hpn = cfg.heads_per_ngram;
        const int64_t eos = cfg.eos;
        if (hist.size() != n - 1)
            throw std::invalid_argument("PleHash::rows: history must hold ngram_size - 1 tokens");
        for (uint32_t m = 0; m < M; ++m)
            if (tokens[m] < 0 || static_cast<uint64_t>(tokens[m]) >= cfg.vocab_size)
                throw std::invalid_argument("PleHash::rows: token " + std::to_string(tokens[m]) + " outside the vocabulary");
        std::vector<int64_t> win(hist);
        win.insert(win.end(), tokens, tokens + M);
        std::vector<int64_t> t(n);
        for (uint32_t m = 0; m < M; ++m) {
            const size_t cur = n - 1 + m;
            t[0] = win[cur];
            t[1] = win[cur - 1];
            for (uint32_t s = 2; s < n; ++s) t[s] = (t[s - 1] == eos) ? eos : win[cur - s];
            uint64_t mixed = static_cast<uint64_t>(t[0]) * mults[0];
            for (uint32_t s = 1; s < n; ++s) {
                mixed ^= static_cast<uint64_t>(t[s]) * mults[s];
                for (uint32_t j = 0; j < hpn; ++j) {
                    const uint32_t h = (s - 1) * hpn + j;
                    rows_out[static_cast<size_t>(h) * M + m] = static_cast<uint32_t>(mixed % sizes[h]);
                }
            }
        }
        hist.assign(win.end() - (n - 1), win.end());
    }
};

} // namespace q4m
