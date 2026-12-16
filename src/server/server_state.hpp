// ServerState: shared model lock, multimodal image metadata LRU cache, inflight body budget, and prefix cache handle.
#pragma once

#include "batch_scheduler.hpp"
#include "prefix_cache.hpp"
#include "server.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mi::server_detail {

struct ImageUrlKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    size_t len = 0;
    bool cacheable = false;
};

inline ImageUrlKey compute_image_url_key(const std::string& url) {
    ImageUrlKey k{};
    // Only content-addressed URIs (data: and miframe://) are cached: their content cannot change.
    if (url.rfind("data:", 0) != 0 && url.rfind("miframe://", 0) != 0) return k;
    k.cacheable = true;
    k.len = url.size();
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(url.size());
    const unsigned char* p = reinterpret_cast<const unsigned char*>(url.data());
    const size_t n = url.size();
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h1 ^= w;
        h1 *= 1099511628211ull;
        h1 ^= (h1 >> 29);
        h2 ^= (w + 0x9E3779B97F4A7C15ull);
        h2 *= 0x94D049BB133111EBull;
        h2 ^= (h2 >> 31);
        i += 8;
    }
    while (i < n) {
        h1 ^= p[i];
        h1 *= 1099511628211ull;
        h2 ^= static_cast<uint64_t>(p[i]) + 0x517CC1B727220A95ull;
        h2 *= 0xBF58476D1CE4E5B9ull;
        ++i;
    }
    k.h1 = h1;
    k.h2 = h2;
    return k;
}

struct ServerState {
    static constexpr size_t MAX_TOTAL_INFLIGHT_BODY_BYTES = 128ull * 1024ull * 1024ull;

    struct ImageMetaEntry {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        size_t url_len = 0;
        uint64_t content_hash = 0;
        int num_tokens = 0;
        uint64_t lru_tick = 0;
    };

    Model& model;
    const Tokenizer& tok;
    const ServerConfig& cfg;
    std::string model_id;
    PrefixCacheManager disk_cache;
    std::mutex infer_mtx;
    std::mutex tok_cache_mtx;
    std::vector<Tokenizer::PrefixCacheEntry> tok_cache;
    uint64_t tok_cache_tick = 0;
    std::mutex img_cache_mtx;
    std::vector<ImageMetaEntry> img_meta_cache;
    uint64_t img_cache_tick = 0;
    std::vector<int> state_tokens;
    std::vector<uint64_t> state_image_hashes;
    std::atomic<int> active_conns{0};
    std::atomic<size_t> inflight_body_bytes{0};
    std::atomic<int> urgent_requests{0};
    std::atomic<int> cached_position{0};
    std::atomic<int64_t> last_req_end_ns{0};
    std::atomic<uint64_t> req_seq{0};
    // Per-field counters for constrained-output 400 rejections (NORTH_STAR.md 4.9 / gate CONSTRAIN).
    std::atomic<uint64_t> constrain_400_response_format{0};
    std::atomic<uint64_t> constrain_400_output_config_format{0};
    std::atomic<uint64_t> constrain_400_text_format{0};
    uint64_t server_epoch = 0;
    std::unique_ptr<BatchScheduler> batch_scheduler;

    ServerState(Model& m, const Tokenizer& t, const ServerConfig& c, std::string mid)
        : model(m), tok(t), cfg(c), model_id(std::move(mid)), disk_cache(c.cache_dir, c.cache_max_bytes) {
        int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        last_req_end_ns.store(now_ns, std::memory_order_relaxed);
        server_epoch = static_cast<uint64_t>(now_ns) & 0xFFFFFu;
    }

    ~ServerState() {
        if (batch_scheduler) batch_scheduler->stop();
    }

    bool lookup_image_meta(const ImageUrlKey& k, uint64_t& out_hash, int& out_num_tokens) {
        if (!k.cacheable) return false;
        std::lock_guard<std::mutex> lk(img_cache_mtx);
        for (auto& e : img_meta_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.lru_tick = ++img_cache_tick;
                out_hash = e.content_hash;
                out_num_tokens = e.num_tokens;
                return true;
            }
        }
        return false;
    }

    // Stores lightweight image metadata (content hash + token count) so follow-up turns can tokenize
    // without touching the vision tower when inside a cached prefix. Raw embeddings live exclusively
    // in QwenVisionTower's single canonical SHA-256 LRU cache (no duplicate embedding cache here).
    void store_image_meta(const ImageUrlKey& k, uint64_t content_hash, int num_tokens) {
        if (!k.cacheable) return;
        constexpr size_t kMaxMetaEntries = 256;

        std::lock_guard<std::mutex> lk(img_cache_mtx);
        const uint64_t tick = ++img_cache_tick;

        for (auto& e : img_meta_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.content_hash = content_hash;
                e.num_tokens = num_tokens;
                e.lru_tick = tick;
                return;
            }
        }
        ImageMetaEntry me{k.h1, k.h2, k.len, content_hash, num_tokens, tick};
        if (img_meta_cache.size() >= kMaxMetaEntries) {
            auto victim = std::min_element(img_meta_cache.begin(), img_meta_cache.end(),
                                           [](const ImageMetaEntry& a, const ImageMetaEntry& b) {
                                               return a.lru_tick < b.lru_tick;
                                           });
            *victim = me;
        } else {
            img_meta_cache.push_back(me);
        }
    }
};


} // namespace mi::server_detail
