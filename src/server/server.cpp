#include "server.hpp"
#include "../core/options.hpp"
#include "api_schemas.hpp"
#include "http_codec.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#define MOMETAL_USE_KQUEUE 1
#include <sys/event.h>
#endif
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mi {

namespace {


using namespace server_detail;

struct PrefixRestoreResult {
    int start_idx = 0;
    size_t reused_images = 0;
    double restore_ms = 0.0;
    const char* src = "none";
};

struct ResolvedImagesState {
    std::vector<ImageUrlKey> keys;
    std::vector<uint64_t> hashes;
    std::vector<bool> meta_known;
    std::vector<EncodedImage> encoded;
    std::vector<bool> has_encoded;
    bool all_meta_known = true;
};

// Looks up cached image metadata without holding infer_mtx. An image whose hash and token count are
// known does not have to be encoded again when its tokens are inside a reused prefix.
void pre_resolve_cached_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs
) {
    const size_t n = pending_images.size();
    rs.keys.resize(n);
    rs.hashes.assign(n, 0);
    rs.meta_known.assign(n, false);
    rs.encoded.resize(n);
    rs.has_encoded.assign(n, false);
    rs.all_meta_known = true;
    for (size_t i = 0; i < n; ++i) {
        rs.keys[i] = compute_image_url_key(pending_images[i].url);
        uint64_t ch = 0;
        int ntoks = 0;
        if (st.lookup_image_meta(rs.keys[i], ch, ntoks)) {
            rs.hashes[i] = ch;
            rs.meta_known[i] = true;
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = ntoks;
        } else {
            rs.all_meta_known = false;
        }
    }
}

// Encodes only the images whose metadata is not cached. The caller must hold infer_mtx when !rs.all_meta_known.
bool encode_missing_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    if (pending_images.empty() || rs.all_meta_known) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    const size_t max_tokens = static_cast<size_t>(st.model.info().max_seq_len);
    size_t new_tokens = 0;
    for (size_t i = 0; i < pending_images.size(); ++i) {
        if (rs.meta_known[i]) continue;
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            // Stop as soon as the images alone cannot fit, instead of encoding the rest first.
            new_tokens += static_cast<size_t>(enc_img.num_tokens());
            if (new_tokens > max_tokens) {
                err_msg = "Images need more than max_seq_len (" + std::to_string(max_tokens) + ") tokens";
                return false;
            }
            st.store_image_meta(rs.keys[i], enc_img.content_hash, enc_img.num_tokens());
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = enc_img.num_tokens();
            rs.hashes[i] = enc_img.content_hash;
            rs.meta_known[i] = true;
            rs.encoded[i] = std::move(enc_img);
            rs.has_encoded[i] = true;
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    rs.all_meta_known = true;
    return true;
}

// Builds EncodedImages only for images [reused_images, N). Images inside the reused prefix are not encoded.
bool materialize_uncached_images(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    ResolvedImagesState& rs,
    size_t reused_images,
    std::vector<EncodedImage>& new_images,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    new_images.clear();
    if (reused_images >= pending_images.size()) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    new_images.reserve(pending_images.size() - reused_images);
    for (size_t i = reused_images; i < pending_images.size(); ++i) {
        if (rs.has_encoded[i]) {
            new_images.push_back(std::move(rs.encoded[i]));
            rs.has_encoded[i] = false;
            continue;
        }
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            st.store_image_meta(rs.keys[i], enc_img.content_hash, enc_img.num_tokens());
            new_images.push_back(std::move(enc_img));
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    return true;
}

// Binary wire protocol ('MIVF' v1) over a local chmod-0600 Unix domain socket for zero-copy
// IOSurface or raw BGRA/RGBA frame (single or true T=2 temporal pair) ingestion.
struct VisionSockReqHeader {
    uint32_t magic;            // 'MIVF' = 0x4656494Du
    uint32_t version;          // 1
    uint32_t flags;            // bit 0: is_bgra; bit 1: is_iosurface; bit 2: has_client_hash (Mode A)
    uint32_t target_max_edge;  // 0 = default (1280), else [256..2048]
    uint32_t iosurface_id0;    // Mode A: frame0 IOSurfaceID
    uint32_t iosurface_id1;    // Mode A: frame1 IOSurfaceID (0 or == id0 -> T=1; distinct -> T=2 pair)
    uint32_t src_width;        // Mode B: width  | Mode A (flags & 4): client_hash lo32
    uint32_t src_height;       // Mode B: height | Mode A (flags & 4): client_hash hi32
    uint32_t row_bytes0;       // Mode B: frame0 stride
    uint32_t row_bytes1;       // Mode B: frame1 stride
    uint32_t frame0_len;       // Mode B: raw bytes of frame0 following header
    uint32_t frame1_len;       // Mode B: raw bytes of frame1 following frame0 (0 -> T=1; >0 -> T=2 pair)
};
static_assert(sizeof(VisionSockReqHeader) == 48, "VisionSockReqHeader must be 48 bytes");

constexpr uint32_t kVisionSockMagic = 0x4656494Du; // "MIVF" LE
constexpr size_t   kVisionSockMaxFrameBytes = 32ull * 1024ull * 1024ull;

bool recv_exact_vision(int fd, void* dst, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    const auto deadline = SteadyClock::now() + std::chrono::seconds(15);
    while (got < len) {
        bool timed_out = false;
        ssize_t n = recv_some_interruptible(fd, reinterpret_cast<char*>(p + got), len - got, deadline, timed_out);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

bool send_vision_json_reply(int fd, const Json& obj) {
    std::string body = obj.dump();
    uint32_t len = static_cast<uint32_t>(body.size());
    return send_all_timeout(fd, reinterpret_cast<const char*>(&len), sizeof(len), 5000) &&
           send_all_timeout(fd, body.data(), body.size(), 5000);
}

void handle_vision_sock_client(ServerState& st, int fd) {
    struct FdClose {
        int fd;
        ~FdClose() { if (fd >= 0) close(fd); }
    } guard{fd};

    std::vector<uint8_t> buf0;
    std::vector<uint8_t> buf1;
    while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
        VisionSockReqHeader hdr{};
        if (!recv_exact_vision(fd, &hdr, sizeof(hdr))) break;

        auto reply_err = [&](const std::string& msg) -> bool {
            Json::Object o;
            o["ok"] = false;
            o["error"] = msg;
            return send_vision_json_reply(fd, Json(std::move(o)));
        };

        if (hdr.magic != kVisionSockMagic || hdr.version != 1u) {
            reply_err("Invalid MIVF vision frame header");
            break;
        }
        const bool is_bgra = (hdr.flags & 1u) != 0u;
        const bool is_iosurface = (hdr.flags & 2u) != 0u;

        RawFramePairSpec spec{};
        spec.target_max_edge = hdr.target_max_edge;
        spec.is_bgra = is_bgra;

        if (is_iosurface) {
            if (hdr.frame0_len != 0u || hdr.frame1_len != 0u || hdr.iosurface_id0 == 0u) {
                if (!reply_err("Invalid IOSurface MIVF header")) break;
                continue;
            }
            spec.iosurface_id0 = hdr.iosurface_id0;
            spec.iosurface_id1 = hdr.iosurface_id1;
            if ((hdr.flags & 4u) != 0u) {
                spec.client_hash = static_cast<uint64_t>(hdr.src_width) |
                                   (static_cast<uint64_t>(hdr.src_height) << 32);
            }
        } else {
            if (hdr.frame0_len == 0u || hdr.frame0_len > kVisionSockMaxFrameBytes ||
                hdr.frame1_len > kVisionSockMaxFrameBytes) {
                reply_err("Invalid raw frame payload length");
                break;
            }
            buf0.resize(hdr.frame0_len);
            if (!recv_exact_vision(fd, buf0.data(), buf0.size())) break;
            spec.frame0_bytes = buf0.data();
            spec.frame0_len = buf0.size();
            if (hdr.frame1_len > 0u) {
                buf1.resize(hdr.frame1_len);
                if (!recv_exact_vision(fd, buf1.data(), buf1.size())) break;
                spec.frame1_bytes = buf1.data();
                spec.frame1_len = buf1.size();
            }
            spec.src_width = hdr.src_width;
            spec.src_height = hdr.src_height;
            spec.row_bytes0 = hdr.row_bytes0;
            spec.row_bytes1 = hdr.row_bytes1;
        }

        if (!st.model.has_vision()) {
            if (!reply_err("Active model does not have a vision tower")) break;
            continue;
        }

        try {
            IngestedFrameResult res;
            {
                struct VisionUrgentGuard {
                    std::atomic<int>& counter;
                    bool active = true;
                    explicit VisionUrgentGuard(std::atomic<int>& c) : counter(c) {
                        counter.fetch_add(1, std::memory_order_acq_rel);
                    }
                    void release() {
                        if (active) {
                            counter.fetch_sub(1, std::memory_order_acq_rel);
                            active = false;
                        }
                    }
                    ~VisionUrgentGuard() { release(); }
                } urgent_guard(st.urgent_requests);
                std::lock_guard<std::mutex> lk(st.infer_mtx);
                urgent_guard.release();
                res = st.model.ingest_raw_frame_pair(spec);
                st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                         std::memory_order_relaxed);
            }
            const ImageUrlKey key = compute_image_url_key(res.miframe_url);
            st.store_image_meta(key, res.content_hash, res.num_tokens);

            Json::Object o;
            o["ok"] = true;
            o["url"] = res.miframe_url;
            o["tokens"] = static_cast<int64_t>(res.num_tokens);
            o["grid_t"] = static_cast<int64_t>(res.grid_t);
            o["grid_h"] = static_cast<int64_t>(res.grid_h);
            o["grid_w"] = static_cast<int64_t>(res.grid_w);
            o["temporal_pair"] = res.temporal_pair;
            o["zero_copy"] = res.zero_copy;
            o["cache_hit"] = res.cache_hit;
            o["vis_ms"] = res.vis_ms;
            if (!send_vision_json_reply(fd, Json(std::move(o)))) break;
        } catch (const std::exception& ex) {
            if (!reply_err(ex.what())) break;
        } catch (...) {
            if (!reply_err("Unknown error ingesting vision frame")) break;
        }
    }
}

// Restores the longest matching prefix: the live model state first, then the RAM snapshots, then the disk cache.
// With `allow_exact_match` (/prewarm), a state that already covers the whole prompt is accepted too.
PrefixRestoreResult restore_prefix_state(
    ServerState& st,
    const std::vector<int>& prompt_ids,
    const std::vector<uint64_t>& req_image_hashes,
    bool allow_exact_match,
    bool& model_dirty
) {
    PrefixRestoreResult out{};
    const bool live_synced = !st.state_tokens.empty() &&
                             st.state_tokens.size() == static_cast<size_t>(st.model.position());

    if (allow_exact_match && live_synced &&
        st.state_tokens.size() == prompt_ids.size() &&
        std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
        req_image_hashes == st.state_image_hashes) {
        out.start_idx = static_cast<int>(prompt_ids.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        return out;
    }

    auto live_img_spans_valid = [&](size_t prefix_len) -> bool {
        const int img_tok = st.model.image_token_id();
        if (img_tok < 0 || (req_image_hashes.empty() && st.state_image_hashes.empty())) return true;
        if (prefix_len > 0 && prefix_len < prompt_ids.size() &&
            prompt_ids[prefix_len - 1] == img_tok && prompt_ids[prefix_len] == img_tok) {
            return false; // the cut would split an <|image_pad|> span
        }
        size_t spans = 0;
        for (size_t k = 0; k < prefix_len; ++k) {
            if (prompt_ids[k] == img_tok && (k == 0 || prompt_ids[k - 1] != img_tok)) ++spans;
        }
        return spans == st.state_image_hashes.size();
    };

    const bool can_reuse = live_synced &&
                           prompt_ids.size() > st.state_tokens.size() &&
                           std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
                           req_image_hashes.size() >= st.state_image_hashes.size() &&
                           std::equal(st.state_image_hashes.begin(), st.state_image_hashes.end(),
                                      req_image_hashes.begin()) &&
                           live_img_spans_valid(st.state_tokens.size());

    model_dirty = true;
    if (can_reuse) {
        out.start_idx = static_cast<int>(st.state_tokens.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        return out;
    }

    // The restore calls match only states shorter than the probe. A -1 sentinel lets a full-length state match.
    std::vector<int> sentinel_probe;
    const std::vector<int>* probe_ids = &prompt_ids;
    if (allow_exact_match) {
        sentinel_probe = prompt_ids;
        sentinel_probe.push_back(-1);
        probe_ids = &sentinel_probe;
    }

    // 1) RAM snapshots, before the reset and the disk cache
    bool ram_hit = false;
    if (probe_ids->size() >= 2) {
        auto tr0 = std::chrono::steady_clock::now();
        std::vector<int> restored;
        std::vector<uint64_t> restored_imgs;
        int n_ram = st.model.restore_best_ram_snapshot(*probe_ids, restored,
                                                       req_image_hashes, &restored_imgs);
        const bool len_ok = allow_exact_match
            ? (static_cast<size_t>(n_ram) <= prompt_ids.size())
            : (static_cast<size_t>(n_ram) < prompt_ids.size());
        if (n_ram > 0 && len_ok &&
            restored.size() == static_cast<size_t>(n_ram) &&
            static_cast<int>(restored.size()) == st.model.position()) {
            out.restore_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tr0).count();
            st.state_tokens = std::move(restored);
            st.state_image_hashes = std::move(restored_imgs);
            out.reused_images = st.state_image_hashes.size();
            out.start_idx = n_ram;
            out.src = "ram";
            ram_hit = true;
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (st.disk_cache.enabled()) {
                st.disk_cache.touch_prefix(st.model, st.state_tokens, st.state_image_hashes);
            }
        }
    }

    // 2) Otherwise reset, then try the disk prefix cache if it is enabled
    if (!ram_hit) {
        st.model.reset_seq(Model::kDefaultSeq);
        st.state_tokens.clear();
        st.state_image_hashes.clear();
        st.cached_position.store(0, std::memory_order_relaxed);
        if (st.disk_cache.enabled()) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> restored;
            std::vector<uint64_t> restored_imgs;
            int n_rest = st.disk_cache.try_restore(st.model, *probe_ids, restored,
                                                   req_image_hashes, &restored_imgs);
            const bool len_ok = allow_exact_match
                ? (static_cast<size_t>(n_rest) <= prompt_ids.size())
                : (static_cast<size_t>(n_rest) < prompt_ids.size());
            if (n_rest > 0 && len_ok &&
                restored.size() == static_cast<size_t>(n_rest) &&
                static_cast<int>(restored.size()) == st.model.position()) {
                out.restore_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
                st.state_tokens = std::move(restored);
                st.state_image_hashes = std::move(restored_imgs);
                out.reused_images = st.state_image_hashes.size();
                out.start_idx = n_rest;
                out.src = "disk";
                st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            } else if (n_rest > 0 || st.model.position() != 0) {
                st.model.reset_seq(Model::kDefaultSeq);
                st.cached_position.store(0, std::memory_order_relaxed);
            }
        }
    }
    return out;
}

bool is_mid_image_cut(const std::vector<int>& prompt_ids, int img_tok, int pos) {
    return img_tok >= 0 && pos > 0 && pos < static_cast<int>(prompt_ids.size()) &&
           prompt_ids[static_cast<size_t>(pos - 1)] == img_tok &&
           prompt_ids[static_cast<size_t>(pos)] == img_tok;
}

size_t count_images_in_span(const std::vector<int>& prompt_ids,
                            const std::vector<uint64_t>& req_image_hashes,
                            int img_tok, int from, int to) {
    if (req_image_hashes.empty() || img_tok < 0) return 0;
    size_t cnt = 0;
    for (int k = from; k < to; ++k) {
        if (prompt_ids[static_cast<size_t>(k)] == img_tok &&
            (k == from || prompt_ids[static_cast<size_t>(k - 1)] != img_tok)) {
            ++cnt;
        }
    }
    return cnt;
}

const float* run_prefill_segment(Model& model, const int* toks, int n,
                                 std::vector<EncodedImage>& new_images,
                                 size_t img_off, size_t img_cnt,
                                 int* out_am, StepStats* stats) {
    if (img_cnt > 0 && img_off < new_images.size()) {
        size_t avail = std::min(img_cnt, new_images.size() - img_off);
        std::vector<EncodedImage> seg_imgs;
        seg_imgs.reserve(avail);
        for (size_t k = 0; k < avail; ++k) seg_imgs.push_back(std::move(new_images[img_off + k]));
        return model.forward_multimodal(toks, n, seg_imgs, out_am, stats);
    }
    return model.forward(toks, n, out_am, stats);
}

// Text of the exception being handled. Metal and CoreML can throw Objective-C exceptions, which are not std::exception.
std::string current_exception_message() {
    try {
        throw;
    } catch (const std::exception& ex) {
        return ex.what();
    } catch (...) {
        return "unknown error";
    }
}

// After a failure part-way through a solo request, reset ONLY kDefaultSeq without wiping active batch slots
// or shared read-only RAM snapshots (Defect #20, NORTH_STAR.md 4.9).
void reset_model_state(ServerState& st) {
    st.model.reset_seq(Model::kDefaultSeq);
    st.state_tokens.clear();
    st.state_image_hashes.clear();
    st.cached_position.store(0, std::memory_order_relaxed);
}

// Result of a prewarm. Filled in under infer_mtx; serialized and sent after infer_mtx is released.
struct PrewarmOutcome {
    bool is_error = false;
    int err_status = 500;
    const char* err_status_text = "Internal Server Error";
    const char* err_anth_type = "api_error";
    std::string err_msg;
    const char* status = "preempted";
    int prefilled = 0;
    int cached = 0;
    int position = 0;

    static PrewarmOutcome done(const char* status, int prefilled, int cached, int position) {
        PrewarmOutcome o;
        o.status = status;
        o.prefilled = prefilled;
        o.cached = cached;
        o.position = position;
        return o;
    }
    static PrewarmOutcome error(int status, const char* status_text, const char* anth_type, std::string msg) {
        PrewarmOutcome o;
        o.is_error = true;
        o.err_status = status;
        o.err_status_text = status_text;
        o.err_anth_type = anth_type;
        o.err_msg = std::move(msg);
        return o;
    }
    static PrewarmOutcome bad_request(std::string msg) {
        return error(400, "Bad Request", "invalid_request_error", std::move(msg));
    }
};

struct PrewarmCut {
    int pos = 0;
    int pin_priority = 1;
};

// RAM snapshot positions for a prewarm that resumes at start_idx, in ascending order: sys_prefix_len with
// pin_priority=2, cache breakpoints with 1. Cuts under 64 tokens apart are merged; at most 3 are kept, to limit
// slot use.
std::vector<PrewarmCut> plan_prewarm_cuts(size_t sys_prefix_len, const std::vector<size_t>& cache_breakpoints,
                                          size_t prompt_len, int start_idx) {
    std::vector<PrewarmCut> raw_cuts;
    if (sys_prefix_len >= 128 && sys_prefix_len < prompt_len &&
        static_cast<int>(sys_prefix_len) > start_idx) {
        raw_cuts.push_back(PrewarmCut{static_cast<int>(sys_prefix_len), 2});
    }
    for (size_t bp : cache_breakpoints) {
        if (bp >= 16 && bp < prompt_len && static_cast<int>(bp) > start_idx) {
            raw_cuts.push_back(PrewarmCut{static_cast<int>(bp), 1});
        }
    }
    std::sort(raw_cuts.begin(), raw_cuts.end(),
              [](const PrewarmCut& a, const PrewarmCut& b) { return a.pos < b.pos; });
    std::vector<PrewarmCut> cut_positions;
    for (const auto& c : raw_cuts) {
        if (!cut_positions.empty() && c.pos == cut_positions.back().pos) {
            cut_positions.back().pin_priority = std::max(cut_positions.back().pin_priority, c.pin_priority);
        } else if (!cut_positions.empty() && (c.pos - cut_positions.back().pos) < 64) {
            if (c.pin_priority > cut_positions.back().pin_priority) cut_positions.back() = c;
        } else {
            cut_positions.push_back(c);
        }
    }
    if (cut_positions.size() > 3) {
        std::vector<PrewarmCut> trimmed;
        trimmed.push_back(cut_positions.front());
        trimmed.push_back(cut_positions[cut_positions.size() - 2]);
        trimmed.push_back(cut_positions.back());
        cut_positions = std::move(trimmed);
    }
    return cut_positions;
}

// Shared fixed prefill chunk grid for served, prewarm, & batched paths (NORTH_STAR.md 4.9 / Defect #24):
// Qwen4 with Neural Engine uses its model-preferred 3-slot grid (3072 aligned / 4096 unaligned on M4 Max,
// 1536 on tight-RAM hosts, 1024 for 2-slot packs) so served & prewarm prefill reach 3-slot ANE cleanly;
// GPU-only models use their preferred chunk size (default 512).
inline int prefill_chunk_grid_for_model(const Model& m) {
    const int pref = m.preferred_prefill_chunk_tokens();
    if (m.info().arch == "qwen4" && m.has_ane()) return (pref > 512) ? pref : 3072;
    return pref;
}

// Handles POST /v1/messages/prewarm (Anthropic) and POST /v1/prewarm (OpenAI). Prefills the prompt in chunks
// (256 tokens by default, or the ANE grid chunk on Qwen4 ANE) and stops when an inference request is waiting,
// the client disconnects or shutdown begins.
// The prefix reached, whole or partial, stays as the live state and is saved as a RAM snapshot.
void handle_prewarm_request(ServerState& st, int fd, const std::string& body, bool is_anthropic,
                            bool client_keep_alive, const std::string& cors, bool resp_keep_alive,
                            bool& out_conn_ok) {
    out_conn_ok = true;
    auto send_err = [&](int status, const char* status_text, const char* anth_type, const std::string& msg) {
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors, resp_keep_alive);
    };

    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_err(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    if (!req.is_object()) {
        send_err(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    std::string effort = "none";
    bool system_before_tools = is_anthropic;
    bool suppress_tools = false;
    std::string parse_err;

    if (is_anthropic) {
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err, /*allow_empty_messages=*/true,
                                              /*forced_tool_name_out=*/nullptr, st.cfg.strip_attribution)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    } else {
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/true, st.cfg.default_effort)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    }

    // add_generation_prompt defaults to false, so the prewarmed state is a prefix both of the generation
    // request that follows and of a request with more messages appended.
    bool add_gen_prompt = false;
    if (req.contains("add_generation_prompt") && req["add_generation_prompt"].is_bool()) {
        add_gen_prompt = req["add_generation_prompt"].as_bool();
    }

    auto send_prewarm_ok = [&](const char* status, int prefilled_tokens, int cached_tokens, int position) {
        Json::Object resp;
        resp["status"] = status;
        resp["prefilled_tokens"] = static_cast<int64_t>(prefilled_tokens);
        resp["cached_tokens"] = static_cast<int64_t>(cached_tokens);
        resp["position"] = static_cast<int64_t>(position);
        out_conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
    };

    auto should_cancel = [&]() -> bool {
        return st.urgent_requests.load(std::memory_order_acquire) > 0 ||
               is_client_disconnected(fd, client_keep_alive) ||
               g_shutdown_requested.load(std::memory_order_relaxed);
    };

    // Return before taking infer_mtx if an inference request is already waiting or the client has gone.
    if (should_cancel()) {
        send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
        return;
    }

    // Resolve cached image metadata and tokenize outside infer_mtx, so both can overlap another request's GPU work.
    ResolvedImagesState img_state;
    pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);

    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    const bool pre_tokenized = pending_images.empty() || img_state.all_meta_known;
    if (pre_tokenized) {
        pre_prompt_ids = encode_chat_cached(
            st, msgs, add_gen_prompt, effort, tools_json, &pre_sys_prefix_len,
            system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
        if (pre_prompt_ids.empty()) {
            send_err(400, "Bad Request", "invalid_request_error", "empty prewarm prompt");
            return;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_err(400, "Bad Request", "invalid_request_error",
                     "Prompt length (" + std::to_string(pre_prompt_ids.size()) +
                     ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            return;
        }
        if (should_cancel()) {
            send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
            return;
        }
    }

    // Runs under infer_mtx. model_dirty is true while st.model and st.state_tokens may disagree.
    auto prewarm_locked = [&](bool& model_dirty) -> PrewarmOutcome {
        double vis_ms = 0.0;
        std::string img_err;
        bool img_cancelled = false;
        if (!encode_missing_image_meta(st, pending_images, msgs, img_state,
                                       vis_ms, img_err, should_cancel, &img_cancelled)) {
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, 0, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        size_t sys_prefix_len = pre_sys_prefix_len;
        std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
        std::vector<int> prompt_ids;
        if (pre_tokenized) {
            prompt_ids = std::move(pre_prompt_ids);
        } else {
            prompt_ids = encode_chat_cached(
                st, msgs, add_gen_prompt, effort, tools_json, &sys_prefix_len,
                system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
            if (prompt_ids.empty()) return PrewarmOutcome::bad_request("empty prewarm prompt");
            if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                return PrewarmOutcome::bad_request(
                    "Prompt length (" + std::to_string(prompt_ids.size()) +
                    ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            }
        }

        const auto& req_image_hashes = img_state.hashes;
        const bool live_synced = !st.state_tokens.empty() &&
                                 st.state_tokens.size() == static_cast<size_t>(st.model.position());

        // If prompt_ids equals the live state or is a prefix of it, keep the live state: a prewarm
        // that arrives late must not roll back a longer conversation.
        if (live_synced &&
            prompt_ids.size() <= st.state_tokens.size() &&
            std::equal(prompt_ids.begin(), prompt_ids.end(), st.state_tokens.begin()) &&
            req_image_hashes.size() <= st.state_image_hashes.size() &&
            std::equal(req_image_hashes.begin(), req_image_hashes.end(), st.state_image_hashes.begin())) {
            if (prompt_ids.size() == st.state_tokens.size() && st.state_tokens.size() >= 16) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            return PrewarmOutcome::done("prewarmed", 0, static_cast<int>(prompt_ids.size()), st.model.position());
        }

        // Save the live state as a RAM snapshot (pin_priority=1) before switching branches.
        if (live_synced && st.state_tokens.size() >= 32) {
            st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
        }

        auto t0 = std::chrono::steady_clock::now();
        PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                      /*allow_exact_match=*/true, model_dirty);
        const int start_idx = pr.start_idx;
        const size_t reused_images = pr.reused_images;
        const char* restore_src = pr.src;

        if (start_idx == static_cast<int>(prompt_ids.size())) {
            if (st.state_tokens.size() >= 16 &&
                static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            model_dirty = false;
            return PrewarmOutcome::done("prewarmed", 0, start_idx, start_idx);
        }

        std::vector<EncodedImage> new_images;
        if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                         new_images, vis_ms, img_err, should_cancel, &img_cancelled)) {
            // restore_prefix_state left st.model and state_tokens consistent at start_idx.
            model_dirty = false;
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, start_idx, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        const int img_tok = st.model.image_token_id();
        const std::vector<PrewarmCut> cut_positions =
            plan_prewarm_cuts(sys_prefix_len, cache_breakpoints, prompt_ids.size(), start_idx);

        // The model polls should_cancel during prefill; the loop checks it between chunks.
        st.model.set_prefill_cancel_check(should_cancel);

        const int prewarm_chunk_toks =
            (st.model.info().arch == "qwen4" && st.model.has_ane())
                ? prefill_chunk_grid_for_model(st.model)
                : 256;
        const int target_end = static_cast<int>(prompt_ids.size());
        int cur_pos = start_idx;
        size_t img_cursor = 0;
        size_t next_cut_idx = 0;
        bool preempted = false;

        while (cur_pos < target_end) {
            if (should_cancel()) {
                preempted = true;
                break;
            }
            while (next_cut_idx < cut_positions.size() && cut_positions[next_cut_idx].pos <= cur_pos) {
                ++next_cut_idx;
            }
            int seg_limit = (next_cut_idx < cut_positions.size()) ? cut_positions[next_cut_idx].pos : target_end;
            int chunk_end = std::min(seg_limit, cur_pos + prewarm_chunk_toks);
            // Do not end a chunk inside a run of image tokens.
            if (img_tok >= 0 && chunk_end < target_end &&
                prompt_ids[static_cast<size_t>(chunk_end)] == img_tok &&
                prompt_ids[static_cast<size_t>(chunk_end - 1)] == img_tok) {
                while (chunk_end < target_end && prompt_ids[static_cast<size_t>(chunk_end)] == img_tok) {
                    ++chunk_end;
                }
            }

            StepStats seg_stats{};
            const size_t chunk_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, chunk_end);
            run_prefill_segment(st.model, prompt_ids.data() + cur_pos, chunk_end - cur_pos,
                                new_images, img_cursor, chunk_imgs, nullptr, &seg_stats);

            const int actual_pos = std::clamp(st.model.position(), cur_pos, chunk_end);
            if (st.model.was_prefill_cancelled() || actual_pos < chunk_end) {
                cur_pos = actual_pos;
                preempted = true;
                break;
            }
            cur_pos = chunk_end;
            img_cursor += chunk_imgs;

            if (next_cut_idx < cut_positions.size() && cur_pos == cut_positions[next_cut_idx].pos) {
                std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                const size_t n_hashes = std::min(req_image_hashes.size(),
                                                 reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, cur_pos));
                std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                if (cur_pos == st.model.position()) {
                    st.model.save_ram_snapshot(seg_toks, seg_hashes, cut_positions[next_cut_idx].pin_priority);
                }
                ++next_cut_idx;
            }
        }

        // Keep the prefix reached, whole or partial, as the live state and a RAM snapshot
        // (pin_priority=1). A cut inside an image span is not kept; the state is reset.
        const int final_pos = std::clamp(cur_pos, 0, target_end);
        int saved_pos = 0;
        int reported_cached = start_idx;
        if (is_mid_image_cut(prompt_ids, img_tok, final_pos)) {
            st.model.reset_seq(Model::kDefaultSeq);
            st.state_tokens.clear();
            st.state_image_hashes.clear();
            st.cached_position.store(0, std::memory_order_relaxed);
            model_dirty = false;
            reported_cached = 0;
        } else {
            const size_t final_imgs = std::min(req_image_hashes.size(),
                                               reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, final_pos));
            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + final_pos);
            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + final_imgs);
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (final_pos >= 16 && final_pos == st.model.position()) {
                const int final_prio = (sys_prefix_len >= 128 && final_pos == static_cast<int>(sys_prefix_len)) ? 2 : 1;
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, final_prio);
            }
            model_dirty = false;
            saved_pos = final_pos;
        }

        const int prefilled = std::max(0, saved_pos - reported_cached);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[prewarm] %s prompt=%zu (cached=%d[%s], prefilled=%d, pos=%d, api=%s, %.1f ms)\n",
                     preempted ? "preempted" : "prewarmed",
                     prompt_ids.size(), reported_cached, restore_src, prefilled, saved_pos,
                     is_anthropic ? "anthropic" : "openai", ms);
        std::fflush(stderr);

        return PrewarmOutcome::done(preempted ? "preempted" : "prewarmed", prefilled, reported_cached, saved_pos);
    };

    PrewarmOutcome outcome;
    {
        std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
        struct PrewarmGuards {
            ServerState& st;
            ~PrewarmGuards() {
                st.model.set_prefill_cancel_check({});
                st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                         std::memory_order_relaxed);
            }
        } guards{st};

        // Check again once the lock is held, so a request that arrived in the meantime is not delayed.
        if (should_cancel()) {
            outcome = PrewarmOutcome::done("preempted", 0, 0, st.model.position());
        } else {
            bool model_dirty = false;
            try {
                outcome = prewarm_locked(model_dirty);
            } catch (...) {
                if (model_dirty) reset_model_state(st);
                outcome = PrewarmOutcome::error(500, "Internal Server Error", "api_error", current_exception_message());
            }
        }
    } // infer_lk is released here, before JSON serialization and the blocking send()

    if (outcome.is_error) {
        send_err(outcome.err_status, outcome.err_status_text, outcome.err_anth_type, outcome.err_msg);
    } else {
        send_prewarm_ok(outcome.status, outcome.prefilled, outcome.cached, outcome.position);
    }
}

// GET or HEAD /health
bool handle_health(ServerState& st, int fd, const std::string& method, const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    Json::Object obj;
    obj["status"] = "ok";
    obj["arch"] = st.model.info().arch;
    obj["model"] = st.model_id;
    obj["position"] = st.cached_position.load(std::memory_order_relaxed);
    obj["context_limit"] = st.model.info().max_seq_len;
    obj["strip_attribution"] = st.cfg.strip_attribution;
    obj["ane_offload_calls"] = static_cast<int64_t>(st.model.ane_offload_calls());
    obj["ane_offload_tokens"] = static_cast<int64_t>(st.model.ane_offload_tokens());
    obj["template_status"] = st.tok.template_status();
    obj["stt"] = (st.cfg.stt != nullptr);
    if (st.cfg.stt != nullptr) {
        obj["stt_model"] = st.cfg.stt->model_id();
        obj["stt_arch"] = st.cfg.stt->arch();
    }
    if (!st.tok.template_sha256().empty()) {
        obj["template_sha256"] = st.tok.template_sha256();
    }
    if (!st.tok.template_warning().empty()) {
        obj["template_warning"] = st.tok.template_warning();
    }
    Json::Object c400;
    c400["response_format"] = static_cast<int64_t>(st.constrain_400_response_format.load(std::memory_order_relaxed));
    c400["output_config_format"] = static_cast<int64_t>(st.constrain_400_output_config_format.load(std::memory_order_relaxed));
    c400["text_format"] = static_cast<int64_t>(st.constrain_400_text_format.load(std::memory_order_relaxed));
    obj["constrain_400_counts"] = std::move(c400);
    return send_json_response(fd, 200, "OK", Json(std::move(obj)).dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

// GET or HEAD /v1/models
bool handle_models(ServerState& st, int fd, const std::string& method, const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    Json::Object caps;
    caps["tools"] = true;
    caps["strict_tools"] = false;
    caps["streaming"] = true;
    caps["vision"] = st.model.has_vision();
    Json::Object m;
    m["id"] = st.model_id;
    m["object"] = "model";
    m["owned_by"] = "mometal";
    m["context_length"] = st.model.info().max_seq_len;
    m["max_model_len"] = st.model.info().max_seq_len;
    m["strict_tools"] = false;
    m["capabilities"] = std::move(caps);
    Json::Array data;
    data.push_back(Json(std::move(m)));
    if (st.cfg.stt != nullptr) {
        Json::Object scaps;
        scaps["audio_transcription"] = true;
        Json::Object sm;
        sm["id"] = st.cfg.stt->model_id();
        sm["object"] = "model";
        sm["owned_by"] = "mometal";
        sm["capabilities"] = std::move(scaps);
        data.push_back(Json(std::move(sm)));
    }
    Json::Object resp;
    resp["object"] = "list";
    resp["data"] = std::move(data);
    return send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

// POST /v1/audio/transcriptions (OpenAI multipart/form-data or raw audio/wav) and POST /transcribe (raw WAV).
bool handle_audio_transcription(ServerState& st, int fd, const std::string& content_type,
                                const std::string& body, const std::string& cors, bool keep_alive) {
    if (st.cfg.stt == nullptr) {
        return send_json_response(
            fd, 503, "Service Unavailable",
            make_openai_error_json("Speech-to-text is not enabled (start mometal serve with --stt <model>)",
                                   "server_error"),
            cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }

    std::string_view audio_bytes;
    std::string language = "auto";
    std::string transcript_mode = "clean";
    std::string response_format = "json";

    const std::string ct_low = to_lower_ascii(content_type);
    if (ct_low.find("multipart/form-data") != std::string::npos) {
        std::vector<MultipartPart> parts;
        std::string parse_err;
        if (!parse_multipart_form_data(content_type, body, parts, parse_err)) {
            return send_json_response(
                fd, 400, "Bad Request",
                make_openai_error_json("Invalid multipart/form-data: " + parse_err),
                cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
        }
        bool found_file = false;
        for (const auto& part : parts) {
            if (part.name == "file" || part.name == "audio") {
                audio_bytes = part.data;
                found_file = true;
            } else if (part.name == "language") {
                std::string v = trim_ows(part.data);
                if (!v.empty()) language = std::move(v);
            } else if (part.name == "mode" || part.name == "transcript_mode") {
                std::string v = to_lower_ascii(trim_ows(part.data));
                if (v == "clean" || v == "verbatim") transcript_mode = std::move(v);
            } else if (part.name == "response_format") {
                std::string v = to_lower_ascii(trim_ows(part.data));
                if (!v.empty()) response_format = std::move(v);
            }
        }
        if (!found_file || audio_bytes.empty()) {
            return send_json_response(
                fd, 400, "Bad Request",
                make_openai_error_json("Missing non-empty 'file' audio part in multipart/form-data"),
                cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
        }
    } else {
        if (body.empty()) {
            return send_json_response(
                fd, 400, "Bad Request",
                make_openai_error_json("Empty audio request body"),
                cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
        }
        audio_bytes = body;
    }

    try {
        const SttResult res = st.cfg.stt->transcribe_wav_bytes(
            reinterpret_cast<const uint8_t*>(audio_bytes.data()), audio_bytes.size(),
            language, transcript_mode, /*max_tokens=*/512);
        std::fprintf(stderr,
                     "[mometal] STT %.2fs -> %d tok in %.1f ms (fe %.1f, enc %.1f, dec %.1f): \"%s\"\n",
                     res.audio_seconds, res.tokens, res.total_ms, res.frontend_ms, res.encode_ms, res.decode_ms,
                     res.text.c_str());

        if (response_format == "text") {
            std::ostringstream oss;
            oss << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/plain; charset=utf-8\r\n"
                << cors_header_lines(cors)
                << "Content-Length: " << res.text.size() << "\r\n";
            if (keep_alive) {
                oss << "Connection: keep-alive\r\n"
                    << "Keep-Alive: timeout=" << KEEPALIVE_IDLE_TIMEOUT_SEC
                    << ", max=" << MAX_KEEPALIVE_REQUESTS << "\r\n\r\n";
            } else {
                oss << "Connection: close\r\n\r\n";
            }
            oss << res.text;
            std::string wire = oss.str();
            return send_all_timeout(fd, wire.data(), wire.size(), 30000);
        }

        Json::Object out;
        out["text"] = res.text;
        out["language"] = res.language;
        out["model"] = res.model_id;
        out["duration"] = res.audio_seconds;
        out["stt_ms"] = res.total_ms;
        out["frontend_ms"] = res.frontend_ms;
        out["encode_ms"] = res.encode_ms;
        out["decode_ms"] = res.decode_ms;
        out["tokens"] = res.tokens;
        return send_json_response(fd, 200, "OK", Json(std::move(out)).dump(), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    } catch (const std::exception& ex) {
        const std::string msg = ex.what();
        const int code = (msg.rfind("WAV decode failed:", 0) == 0) ? 400 : 500;
        const char* reason = (code == 400) ? "Bad Request" : "Internal Server Error";
        const char* etype = (code == 400) ? "invalid_request_error" : "server_error";
        return send_json_response(fd, code, reason, make_openai_error_json(msg, etype), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
}

// POST /v1/messages/count_tokens. Does not take infer_mtx; images are sized from their dimensions, not encoded.
bool handle_count_tokens(ServerState& st, int fd, std::string& body, const std::string& cors, bool keep_alive) {
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        return send_json_response(fd, 400, "Bad Request",
                                  make_anthropic_error_json(std::string("Invalid JSON: ") + ex.what()), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        return send_json_response(fd, 400, "Bad Request", make_anthropic_error_json("JSON body must be an object"),
                                  cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    std::vector<ChatMessage> cnt_msgs;
    std::vector<PendingImageRef> cnt_imgs;
    std::vector<std::string> cnt_tools;
    std::vector<size_t> cnt_tool_bps;
    std::string cnt_effort;
    bool cnt_suppress_tools = false;
    std::string cnt_err;
    if (!parse_anthropic_messages_payload(req, cnt_msgs, cnt_imgs, cnt_tools, cnt_tool_bps,
                                          cnt_effort, cnt_suppress_tools, cnt_err,
                                          /*allow_empty_messages=*/false, /*forced_tool_name_out=*/nullptr,
                                          st.cfg.strip_attribution)) {
        return send_json_response(fd, 400, "Bad Request", make_anthropic_error_json(cnt_err), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    if (!cnt_imgs.empty()) {
        if (!st.model.has_vision()) {
            return send_json_response(fd, 400, "Bad Request",
                                      make_anthropic_error_json("Model does not support image inputs"), cors,
                                      /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
        }
        ResolvedImagesState cnt_img_state;
        pre_resolve_cached_image_meta(st, cnt_imgs, cnt_msgs, cnt_img_state);
        if (!cnt_img_state.all_meta_known) {
            // The token count comes from the image dimensions: no infer_mtx and no image encoding.
            for (size_t i = 0; i < cnt_imgs.size(); ++i) {
                if (cnt_img_state.meta_known[i]) continue;
                try {
                    int n_toks = st.model.count_image_tokens_url(cnt_imgs[i].url);
                    cnt_msgs[cnt_imgs[i].msg_idx].parts[cnt_imgs[i].part_idx].image_tokens = n_toks;
                } catch (const std::exception& ex) {
                    return send_json_response(fd, 400, "Bad Request",
                                              make_anthropic_error_json(std::string("Image decode failed: ") + ex.what()),
                                              cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
                }
            }
        }
    }
    std::vector<size_t> cnt_bps;
    auto ids = encode_chat_cached(st, cnt_msgs, true, cnt_effort, cnt_tools, nullptr,
                                  /*system_before_tools=*/true, &cnt_bps, cnt_tool_bps);
    Json::Object resp;
    resp["input_tokens"] = static_cast<int64_t>(ids.size());
    return send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                              /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
}

// One generation request: /v1/chat/completions, /v1/completions or /v1/messages.
// parse() runs before infer_mtx is taken, run_locked() holds it for prefill and decode, and send_response()
// serializes and sends the result after it is released. Each returns false when the request ends there.
struct GenerationRequest {
    ServerState& st;
    int& fd;
    const ApiMode api_mode;
    const bool is_chat;
    const bool is_anthropic;
    const bool is_responses;
    const bool client_keep_alive;
    const bool resp_keep_alive;
    const std::string& cors;

    GenerationRequest(ServerState& st_, int& fd_, ApiMode api_mode_, bool client_keep_alive_,
                      bool resp_keep_alive_, const std::string& cors_)
        : st(st_), fd(fd_), api_mode(api_mode_), is_chat(api_mode_ != ApiMode::OPENAI_COMPLETION),
          is_anthropic(api_mode_ == ApiMode::ANTHROPIC_MESSAGES),
          is_responses(api_mode_ == ApiMode::OPENAI_RESPONSES),
          client_keep_alive(client_keep_alive_), resp_keep_alive(resp_keep_alive_), cors(cors_) {}

    bool parse(std::string& body);
    bool run_locked();
    bool run_batched();
    bool send_response();

    void send_api_error(int status, const char* status_text, const char* anth_type, const std::string& msg) {
        const bool ka = resp_keep_alive && status >= 400 && status < 500;
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors, ka);
    }

    bool start_sse_stream() {
        if (!stream || headers_sent) return conn_ok;
        std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n";
        sse_hdr += cors_header_lines(cors);
        sse_hdr += "Connection: close\r\n\r\n";
        sse_writer.start(fd);
        if (!sse_writer.enqueue(std::move(sse_hdr))) {
            conn_ok = false;
            return false;
        }
        headers_sent = true;
        return true;
    }

    // Request options and prompt, set by parse().
    std::string resp_model_id;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 0;
    bool max_tokens_explicit = false;
    int max_thinking_tokens = -1; // -1 = unlimited; 0 = close <think> at prefill suffix (preserves prefix KV); >0 = force </think> after N reasoning tokens
    bool think_prefill_closed = false;
    CachePromptMode cache_prompt = CachePromptMode::FULL;
    JobPriority priority = JobPriority::INTERACTIVE;
    int n_choices = 1;
    SamplerConfig sc;
    std::vector<std::string> stop_seqs;
    std::string effort = "none";
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    bool system_before_tools = false;
    bool suppress_tools = false;
    std::string forced_tool_name;
    std::string forced_tool_prefix;
    ToolSchemaMap tool_schemas;
    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<int> completion_prompt_ids;
    bool thinking_enabled = false;
    bool allow_tool_parsing = false;
    ResolvedImagesState img_state;
    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    bool pre_tokenized = false;
    // A non-streaming keep-alive client that closes its side has gone away.
    bool detect_fin = false;

    // Anthropic content blocks in output order, so a non-streaming response keeps thinking, text and tool_use order.
    struct AnthOutBlock {
        enum class Kind { THINKING, TEXT, TOOL_USE } kind;
        std::string text;
        ToolCall tool;
    };

    // Additional choices [1..n_choices-1] produced by batched tree-forking (OpenAI n > 1).
    struct ChoiceOut {
        std::string finish_reason = "length";
        std::string full_reasoning;
        std::string full_content;
        std::vector<ToolCall> emitted_tools;
        int gen_count = 0;
    };

    // Outputs filled in under infer_mtx; serialized and sent after infer_mtx is released.
    bool has_deferred_error = false;
    int deferred_err_status = 500;
    const char* deferred_err_status_text = "Internal Server Error";
    const char* deferred_err_anth_type = "api_error";
    std::string deferred_err_msg;
    bool headers_sent = false;
    bool conn_ok = true;
    bool completed_ok = false;
    bool want_disk_save = false;
    std::vector<int> disk_save_tokens;
    // The writer thread is joined after infer_mtx is released (run_locked has returned) and before the
    // connection guard in handle_connection closes fd.
    AsyncSseWriter sse_writer;

    size_t prompt_len_out = 0;
    int start_idx_out = 0;
    int max_cache_created_pos_out = 0;
    int gen_count_out = 0;
    std::string req_id_out;
    int64_t created_out = 0;
    std::string finish_reason_out = "length";
    bool hit_stop_out = false;
    std::string matched_stop_seq_out;
    std::string full_reasoning_out;
    std::string full_content_out;
    std::vector<ToolCall> emitted_tools_out;
    std::vector<AnthOutBlock> anth_blocks_out;
    std::vector<ChoiceOut> extra_choices_out;
    bool batch_stream_finish_emitted = false;
    std::string deferred_final_sse;

    // Anthropic SSE block state, shared by decode and the final framing done after the lock is released
    enum class AnthBlock { NONE, THINKING, TEXT };
    AnthBlock anth_open_out = AnthBlock::NONE;
    int anth_block_idx_out = 0;

    static void append_close_anth_block(std::string& dst, AnthBlock& open, int& block_idx) {
        if (open == AnthBlock::NONE) return;
        if (open == AnthBlock::THINKING) {
            Json::Object sd;
            sd["type"] = "signature_delta";
            sd["signature"] = "mometal";
            Json::Object ev;
            ev["type"] = "content_block_delta";
            ev["index"] = block_idx;
            ev["delta"] = std::move(sd);
            dst += "event: content_block_delta\ndata: ";
            Json(std::move(ev)).dump_into(dst);
            dst += "\n\n";
        }
        Json::Object stop_ev;
        stop_ev["type"] = "content_block_stop";
        stop_ev["index"] = block_idx;
        dst += "event: content_block_stop\ndata: ";
        Json(std::move(stop_ev)).dump_into(dst);
        dst += "\n\n";
        ++block_idx;
        open = AnthBlock::NONE;
    }

    mi::text::OutputFsmConfig make_fsm_config(bool is_inkling) const {
        mi::text::OutputFsmConfig cfg{};
        cfg.start_in_reasoning = is_chat && thinking_enabled && !think_prefill_closed && forced_tool_prefix.empty();
        cfg.parse_think_tags = is_chat && !is_inkling;
        cfg.parse_think_open = false; // Chat template opens <think>; literal <think> in content stays text.
        cfg.parse_tool_calls = is_chat && !is_inkling && allow_tool_parsing;
        cfg.strip_post_think_newlines = is_chat && !is_inkling;
        cfg.validate_utf8 = true;
        cfg.stop_sequences = stop_seqs;
        return cfg;
    }

    struct ChoiceState {
        mi::text::OutputFsm fsm;
        std::vector<mi::text::OutputEvent> evs;
        std::string tool_buf;
        std::string full_reasoning;
        std::string full_content;
        std::vector<ToolCall> emitted_tools;
        std::vector<AnthOutBlock> anth_blocks;
        std::string finish_reason = "length";
        bool hit_stop = false;
        std::string matched_stop_seq;
        int gen_count = 0;
        AnthBlock anth_open = AnthBlock::NONE;
        int anth_block_idx = 0;
        bool resp_msg_open = false;
        int resp_output_idx = 0;
        std::string resp_msg_text;

        explicit ChoiceState(mi::text::OutputFsmConfig cfg) : fsm(std::move(cfg)) {
            evs.reserve(8);
        }
    };

    void seed_forced_tool_choice(ChoiceState& cs, bool is_inkling) const {
        if (forced_tool_prefix.empty()) return;
        if (is_inkling) {
            cs.evs.clear();
            cs.fsm.enter_tool_call(cs.evs);
            cs.evs.clear();
            cs.tool_buf = "{\"name\":" + Json::escape_string(forced_tool_name) + ",\"args\":";
        } else {
            cs.evs.clear();
            cs.fsm.feed(forced_tool_prefix, cs.evs);
            for (const auto& ev : cs.evs) {
                if (ev.kind == mi::text::OutputEventKind::TOOL_CALL_START) cs.tool_buf.clear();
                else if (ev.kind == mi::text::OutputEventKind::TOOL_CALL_DELTA) cs.tool_buf += ev.text;
            }
            cs.evs.clear();
        }
    }

    // Shared SSE + OutputFsm + Anthropic/OpenAI delta/tool emitter used by both run_locked() and run_batched().
    struct StreamEmitter {
        GenerationRequest& req;
        uint64_t rseq = 0;
        std::string req_id;
        int64_t created = 0;
        bool is_inkling = false;
        bool check_nonstream_disconnect = false;
        bool include_choice_in_tc_id = false;
        std::atomic<bool> alive{true};
        SteadyClock::time_point last_sse_send = SteadyClock::now();
        std::atomic<int64_t> last_sse_ns{SteadyClock::now().time_since_epoch().count()};
        std::string sse_buf;
        bool defer_sse_flush = false;
        std::string oai_prefix;
        std::string oai_suffix;

        StreamEmitter(GenerationRequest& r, uint64_t seq, std::string rid, int64_t cr,
                      bool inkling, bool check_disc, bool choice_tc_id)
            : req(r), rseq(seq), req_id(std::move(rid)), created(cr), is_inkling(inkling),
              check_nonstream_disconnect(check_disc), include_choice_in_tc_id(choice_tc_id) {
            if (req.stream) sse_buf.reserve(4096);
            if (req.stream && !req.is_anthropic && !req.is_responses) {
                oai_prefix.reserve(64);
                oai_prefix += "data: {\"choices\":[{\"";
                oai_prefix += req.is_chat ? "delta\":" : "text\":";
                oai_suffix.reserve(192);
                oai_suffix += ",\"finish_reason\":null,\"index\":0}],\"created\":";
                oai_suffix += std::to_string(created);
                oai_suffix += ",\"id\":";
                Json::escape_string_into(oai_suffix, req_id);
                oai_suffix += ",\"model\":";
                Json::escape_string_into(oai_suffix, req.st.model_id);
                oai_suffix += ",\"object\":\"";
                oai_suffix += req.is_chat ? "chat.completion.chunk" : "text_completion";
                oai_suffix += "\"}\n\n";
            }
        }

        bool is_alive() const { return alive.load(std::memory_order_relaxed); }
        void mark_dead() { alive.store(false, std::memory_order_relaxed); }

        bool check_nonstream_alive() {
            if (!is_alive()) return false;
            if (!req.stream && check_nonstream_disconnect && is_client_disconnected(req.fd, req.detect_fin)) {
                mark_dead();
                return false;
            }
            return true;
        }

        bool flush_sse() {
            if (!req.stream || sse_buf.empty()) return is_alive();
            if (!is_alive()) {
                sse_buf.clear();
                return false;
            }
            std::string payload;
            payload.swap(sse_buf);
            sse_buf.reserve(4096);
            if (!req.sse_writer.enqueue(std::move(payload))) {
                mark_dead();
                return false;
            }
            last_sse_send = SteadyClock::now();
            last_sse_ns.store(last_sse_send.time_since_epoch().count(), std::memory_order_relaxed);
            return true;
        }

        bool send_anth_event(const char* event_name, Json::Object payload) {
            if (!check_nonstream_alive()) return false;
            if (!req.stream) return true;
            sse_buf += "event: ";
            sse_buf += event_name;
            sse_buf += "\ndata: ";
            Json(std::move(payload)).dump_into(sse_buf);
            sse_buf += "\n\n";
            return defer_sse_flush ? true : flush_sse();
        }

        bool send_resp_event(const char* event_name, Json::Object payload) {
            if (!check_nonstream_alive()) return false;
            if (!req.stream) return true;
            sse_buf += "event: ";
            sse_buf += event_name;
            sse_buf += "\ndata: ";
            Json(std::move(payload)).dump_into(sse_buf);
            sse_buf += "\n\n";
            return defer_sse_flush ? true : flush_sse();
        }

        std::string resp_msg_item_id(const ChoiceState& cs) const {
            if (cs.resp_output_idx == 0) return "msg_" + req_id;
            return "msg_" + req_id + "_" + std::to_string(cs.resp_output_idx);
        }

        void close_resp_msg_item(ChoiceState& cs, const char* status = "completed") {
            if (!req.is_responses || !req.stream || !is_alive() || !cs.resp_msg_open) return;
            Json::Object txt;
            txt["type"] = "output_text";
            txt["text"] = cs.resp_msg_text;
            Json::Array c_arr;
            c_arr.push_back(Json(std::move(txt)));
            Json::Object item;
            item["type"] = "message";
            item["id"] = resp_msg_item_id(cs);
            item["status"] = status;
            item["role"] = "assistant";
            item["content"] = std::move(c_arr);
            Json::Object ev;
            ev["type"] = "response.output_item.done";
            ev["output_index"] = cs.resp_output_idx;
            ev["item"] = std::move(item);
            send_resp_event("response.output_item.done", std::move(ev));
            ++cs.resp_output_idx;
            cs.resp_msg_open = false;
            cs.resp_msg_text.clear();
        }

        void close_anth_block(ChoiceState& cs) {
            if (!req.is_anthropic || !req.stream || !is_alive() || cs.anth_open == AnthBlock::NONE) return;
            append_close_anth_block(sse_buf, cs.anth_open, cs.anth_block_idx);
            if (!defer_sse_flush) flush_sse();
        }

        bool send_oai_chunk(int cidx, Json::Object delta, const char* finish_or_null = nullptr) {
            if (!check_nonstream_alive()) return false;
            if (!req.stream) return true;
            Json::Object ch;
            ch["index"] = cidx;
            if (req.is_chat) ch["delta"] = std::move(delta);
            else ch["text"] = delta.count("content") ? delta["content"].as_string() : "";
            if (finish_or_null) ch["finish_reason"] = finish_or_null;
            else ch["finish_reason"] = nullptr;
            Json::Array choices;
            choices.push_back(Json(std::move(ch)));
            Json::Object chunk;
            chunk["id"] = req_id;
            chunk["object"] = req.is_chat ? "chat.completion.chunk" : "text_completion";
            chunk["created"] = created;
            chunk["model"] = req.st.model_id;
            chunk["choices"] = std::move(choices);
            sse_buf += "data: ";
            Json(std::move(chunk)).dump_into(sse_buf);
            sse_buf += "\n\n";
            return defer_sse_flush ? true : flush_sse();
        }

        void send_initial_framing(int64_t anth_uncached_in, int64_t anth_cache_create,
                                  int64_t anth_cache_read, int n_choices) {
            if (!req.stream || !is_alive()) return;
            if (req.is_anthropic) {
                Json::Object u;
                u["input_tokens"] = anth_uncached_in;
                u["cache_creation_input_tokens"] = anth_cache_create;
                u["cache_read_input_tokens"] = anth_cache_read;
                u["output_tokens"] = static_cast<int64_t>(0);
                Json::Object msg;
                msg["id"] = req_id;
                msg["type"] = "message";
                msg["role"] = "assistant";
                msg["model"] = req.resp_model_id;
                msg["content"] = Json::Array{};
                msg["stop_reason"] = nullptr;
                msg["stop_sequence"] = nullptr;
                msg["usage"] = std::move(u);
                Json::Object start_ev;
                start_ev["type"] = "message_start";
                start_ev["message"] = std::move(msg);
                send_anth_event("message_start", std::move(start_ev));
            } else if (req.is_responses) {
                Json::Object resp_obj;
                resp_obj["id"] = "resp_" + req_id;
                resp_obj["object"] = "response";
                resp_obj["created_at"] = created;
                resp_obj["status"] = "in_progress";
                resp_obj["model"] = req.st.model_id;
                resp_obj["output"] = Json::Array{};
                Json::Object start_ev;
                start_ev["type"] = "response.created";
                start_ev["response"] = std::move(resp_obj);
                send_resp_event("response.created", std::move(start_ev));
            } else if (req.is_chat) {
                for (int k = 0; k < n_choices; ++k) {
                    Json::Object init_d;
                    init_d["role"] = "assistant";
                    send_oai_chunk(k, std::move(init_d));
                }
            }
        }

        void emit_reasoning(ChoiceState& cs, int cidx, const std::string& r) {
            if (!is_alive() || r.empty()) return;
            cs.full_reasoning += r;
            if (!req.stream) {
                if (req.is_anthropic) {
                    if (!cs.anth_blocks.empty() && cs.anth_blocks.back().kind == AnthOutBlock::Kind::THINKING) {
                        cs.anth_blocks.back().text += r;
                    } else {
                        cs.anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::THINKING, r, {}});
                    }
                }
                return;
            }
            if (req.is_anthropic) {
                if (cs.anth_open != AnthBlock::THINKING) {
                    close_anth_block(cs);
                    Json::Object cb;
                    cb["type"] = "thinking";
                    cb["thinking"] = "";
                    Json::Object ev;
                    ev["type"] = "content_block_start";
                    ev["index"] = cs.anth_block_idx;
                    ev["content_block"] = std::move(cb);
                    send_anth_event("content_block_start", std::move(ev));
                    cs.anth_open = AnthBlock::THINKING;
                }
                if (!is_alive()) return;
                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"thinking\":";
                Json::escape_string_into(sse_buf, r);
                sse_buf += ",\"type\":\"thinking_delta\"},\"index\":";
                sse_buf += std::to_string(cs.anth_block_idx);
                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                if (!defer_sse_flush) flush_sse();
                return;
            }
            if (req.is_responses || !req.is_chat) return;
            if (cidx == 0) {
                sse_buf += oai_prefix;
                sse_buf += "{\"reasoning_content\":";
                Json::escape_string_into(sse_buf, r);
                sse_buf += '}';
                sse_buf += oai_suffix;
                if (!defer_sse_flush) flush_sse();
            } else {
                Json::Object d;
                d["reasoning_content"] = r;
                send_oai_chunk(cidx, std::move(d));
            }
        }

        void emit_content(ChoiceState& cs, int cidx, const std::string& s) {
            if (!is_alive() || s.empty()) return;
            cs.full_content += s;
            if (!req.stream) {
                if (req.is_anthropic) {
                    if (!cs.anth_blocks.empty() && cs.anth_blocks.back().kind == AnthOutBlock::Kind::TEXT) {
                        cs.anth_blocks.back().text += s;
                    } else {
                        cs.anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TEXT, s, {}});
                    }
                }
                return;
            }
            if (req.is_anthropic) {
                if (cs.anth_open != AnthBlock::TEXT) {
                    close_anth_block(cs);
                    Json::Object cb;
                    cb["type"] = "text";
                    cb["text"] = "";
                    Json::Object ev;
                    ev["type"] = "content_block_start";
                    ev["index"] = cs.anth_block_idx;
                    ev["content_block"] = std::move(cb);
                    send_anth_event("content_block_start", std::move(ev));
                    cs.anth_open = AnthBlock::TEXT;
                }
                if (!is_alive()) return;
                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"text\":";
                Json::escape_string_into(sse_buf, s);
                sse_buf += ",\"type\":\"text_delta\"},\"index\":";
                sse_buf += std::to_string(cs.anth_block_idx);
                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                if (!defer_sse_flush) flush_sse();
                return;
            }
            if (req.is_responses) {
                if (cidx != 0) return;
                if (!cs.resp_msg_open) {
                    Json::Object item;
                    item["type"] = "message";
                    item["id"] = resp_msg_item_id(cs);
                    item["status"] = "in_progress";
                    item["role"] = "assistant";
                    item["content"] = Json::Array{};
                    Json::Object add_ev;
                    add_ev["type"] = "response.output_item.added";
                    add_ev["output_index"] = cs.resp_output_idx;
                    add_ev["item"] = std::move(item);
                    send_resp_event("response.output_item.added", std::move(add_ev));
                    cs.resp_msg_open = true;
                    cs.resp_msg_text.clear();
                }
                if (!is_alive()) return;
                cs.resp_msg_text += s;
                sse_buf += "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":";
                Json::escape_string_into(sse_buf, resp_msg_item_id(cs));
                sse_buf += ",\"output_index\":";
                sse_buf += std::to_string(cs.resp_output_idx);
                sse_buf += ",\"content_index\":0,\"delta\":";
                Json::escape_string_into(sse_buf, s);
                sse_buf += "}\n\n";
                if (!defer_sse_flush) flush_sse();
                return;
            }
            if (cidx == 0) {
                sse_buf += oai_prefix;
                if (req.is_chat) {
                    sse_buf += "{\"content\":";
                    Json::escape_string_into(sse_buf, s);
                    sse_buf += '}';
                } else {
                    Json::escape_string_into(sse_buf, s);
                }
                sse_buf += oai_suffix;
                if (!defer_sse_flush) flush_sse();
            } else {
                Json::Object d;
                d["content"] = s;
                send_oai_chunk(cidx, std::move(d));
            }
        }

        void emit_tool_call(ChoiceState& cs, int cidx, const std::string& raw_name, const std::string& raw_args_json) {
            if (!is_alive()) return;
            std::string name = sanitize_utf8(raw_name);
            std::string args_json = sanitize_utf8(raw_args_json);
            const int tc_idx = static_cast<int>(cs.emitted_tools.size());
            std::string tc_id = (req.is_anthropic ? "toolu_" : "call_") + std::to_string(req.st.server_epoch) + "_" +
                                std::to_string(rseq);
            if (include_choice_in_tc_id) tc_id += "_" + std::to_string(cidx);
            tc_id += "_" + std::to_string(tc_idx);
            cs.emitted_tools.push_back(ToolCall{tc_id, name, args_json});
            if (!req.stream) {
                if (req.is_anthropic) {
                    cs.anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TOOL_USE, {}, cs.emitted_tools.back()});
                }
                return;
            }
            if (req.is_anthropic) {
                close_anth_block(cs);
                Json::Object cb;
                cb["type"] = "tool_use";
                cb["id"] = tc_id;
                cb["name"] = name;
                cb["input"] = Json::Object{};
                Json::Object start_ev;
                start_ev["type"] = "content_block_start";
                start_ev["index"] = cs.anth_block_idx;
                start_ev["content_block"] = std::move(cb);
                send_anth_event("content_block_start", std::move(start_ev));

                if (!args_json.empty()) {
                    Json::Object d;
                    d["type"] = "input_json_delta";
                    d["partial_json"] = args_json;
                    Json::Object delta_ev;
                    delta_ev["type"] = "content_block_delta";
                    delta_ev["index"] = cs.anth_block_idx;
                    delta_ev["delta"] = std::move(d);
                    send_anth_event("content_block_delta", std::move(delta_ev));
                }

                Json::Object stop_ev;
                stop_ev["type"] = "content_block_stop";
                stop_ev["index"] = cs.anth_block_idx;
                send_anth_event("content_block_stop", std::move(stop_ev));
                ++cs.anth_block_idx;
            } else if (req.is_responses) {
                if (cidx != 0) return;
                close_resp_msg_item(cs);
                const std::string item_id = "fc_" + tc_id;
                Json::Object fc_add;
                fc_add["type"] = "function_call";
                fc_add["id"] = item_id;
                fc_add["call_id"] = tc_id;
                fc_add["name"] = name;
                fc_add["arguments"] = "";
                fc_add["status"] = "in_progress";
                Json::Object add_ev;
                add_ev["type"] = "response.output_item.added";
                add_ev["output_index"] = cs.resp_output_idx;
                add_ev["item"] = std::move(fc_add);
                send_resp_event("response.output_item.added", std::move(add_ev));

                if (!args_json.empty()) {
                    Json::Object arg_ev;
                    arg_ev["type"] = "response.function_call_arguments.delta";
                    arg_ev["item_id"] = item_id;
                    arg_ev["output_index"] = cs.resp_output_idx;
                    arg_ev["delta"] = args_json;
                    send_resp_event("response.function_call_arguments.delta", std::move(arg_ev));
                }

                Json::Object fc_done;
                fc_done["type"] = "function_call";
                fc_done["id"] = item_id;
                fc_done["call_id"] = tc_id;
                fc_done["name"] = name;
                fc_done["arguments"] = args_json;
                fc_done["status"] = "completed";
                Json::Object done_ev;
                done_ev["type"] = "response.output_item.done";
                done_ev["output_index"] = cs.resp_output_idx;
                done_ev["item"] = std::move(fc_done);
                send_resp_event("response.output_item.done", std::move(done_ev));
                ++cs.resp_output_idx;
            } else {
                Json::Object fn;
                fn["name"] = name;
                fn["arguments"] = args_json;
                Json::Object tc;
                tc["index"] = tc_idx;
                tc["id"] = tc_id;
                tc["type"] = "function";
                tc["function"] = std::move(fn);
                Json::Array arr;
                arr.push_back(Json(std::move(tc)));
                Json::Object d;
                d["tool_calls"] = std::move(arr);
                send_oai_chunk(cidx, std::move(d));
            }
        }

        void dispatch_literal_events(ChoiceState& cs, int cidx, const std::vector<mi::text::OutputEvent>& evs) {
            for (const auto& ev : evs) {
                if (!is_alive() || cs.hit_stop) break;
                if (ev.kind == mi::text::OutputEventKind::TEXT_DELTA) {
                    emit_content(cs, cidx, ev.text);
                } else if (ev.kind == mi::text::OutputEventKind::STOP_HIT) {
                    cs.hit_stop = true;
                    cs.matched_stop_seq = ev.text;
                    cs.finish_reason = "stop";
                }
            }
        }

        void dispatch_fsm_events(ChoiceState& cs, int cidx) {
            for (const auto& ev : cs.evs) {
                if (!is_alive() || cs.hit_stop) break;
                switch (ev.kind) {
                    case mi::text::OutputEventKind::REASONING_DELTA:
                        emit_reasoning(cs, cidx, ev.text);
                        break;
                    case mi::text::OutputEventKind::TEXT_DELTA:
                        emit_content(cs, cidx, ev.text);
                        break;
                    case mi::text::OutputEventKind::TOOL_CALL_START:
                        cs.tool_buf.clear();
                        break;
                    case mi::text::OutputEventKind::TOOL_CALL_DELTA:
                        cs.tool_buf += ev.text;
                        break;
                    case mi::text::OutputEventKind::TOOL_CALL_END: {
                        if (!cs.tool_buf.empty()) {
                            std::string fn_name, args_json;
                            if (req.allow_tool_parsing &&
                                parse_qwen_tool_call(cs.tool_buf, req.tool_schemas, fn_name, args_json)) {
                                emit_tool_call(cs, cidx, fn_name, args_json);
                            } else {
                                std::string raw_fb = is_inkling
                                    ? cs.tool_buf
                                    : ("<tool_call>" + cs.tool_buf + "</tool_call>");
                                std::vector<mi::text::OutputEvent> fb_evs;
                                cs.fsm.feed_literal_text(raw_fb, fb_evs, /*flush_buffers=*/false);
                                dispatch_literal_events(cs, cidx, fb_evs);
                            }
                            cs.tool_buf.clear();
                        }
                        break;
                    }
                    case mi::text::OutputEventKind::STOP_HIT:
                        cs.hit_stop = true;
                        cs.matched_stop_seq = ev.text;
                        cs.finish_reason = "stop";
                        break;
                }
            }
            cs.evs.clear();
        }

        void finalize_choice(ChoiceState& cs, int cidx, const std::string* reason_override, bool emit_oai_finish) {
            if (!cs.hit_stop) {
                if (reason_override) cs.finish_reason = *reason_override;
                cs.fsm.flush(cs.evs);
                dispatch_fsm_events(cs, cidx);
                if (!cs.hit_stop && is_alive() &&
                    cs.fsm.state() == mi::text::OutputFsm::State::TOOL_CALL && !cs.tool_buf.empty()) {
                    std::string fn_name, args_json;
                    if (req.allow_tool_parsing &&
                        parse_qwen_tool_call(cs.tool_buf, req.tool_schemas, fn_name, args_json)) {
                        emit_tool_call(cs, cidx, fn_name, args_json);
                    } else {
                        std::string raw_fb = is_inkling ? cs.tool_buf : ("<tool_call>" + cs.tool_buf);
                        std::vector<mi::text::OutputEvent> fb_evs;
                        cs.fsm.feed_literal_text(raw_fb, fb_evs, /*flush_buffers=*/true);
                        dispatch_literal_events(cs, cidx, fb_evs);
                    }
                    cs.tool_buf.clear();
                }
            }
            if (!cs.emitted_tools.empty() && cs.finish_reason == "stop") {
                cs.finish_reason = "tool_calls";
            }
            if (req.is_responses && req.stream && cidx == 0 && is_alive()) {
                close_resp_msg_item(cs, cs.finish_reason == "length" ? "incomplete" : "completed");
            }
            if (emit_oai_finish && req.stream && !req.is_anthropic && !req.is_responses && is_alive()) {
                send_oai_chunk(cidx, Json::Object{}, cs.finish_reason.c_str());
            }
        }

        void move_choice0_to_req(ChoiceState& c0) {
            req.finish_reason_out = std::move(c0.finish_reason);
            req.hit_stop_out = c0.hit_stop;
            req.matched_stop_seq_out = std::move(c0.matched_stop_seq);
            req.full_reasoning_out = std::move(c0.full_reasoning);
            req.full_content_out = std::move(c0.full_content);
            req.emitted_tools_out = std::move(c0.emitted_tools);
            req.anth_blocks_out = std::move(c0.anth_blocks);
            req.anth_open_out = c0.anth_open;
            req.anth_block_idx_out = c0.anth_block_idx;
        }
    };
};

// Parses and validates the request and tokenizes the prompt when no image needs encoding. Runs outside infer_mtx,
// so a malformed request gets its 400 without waiting.
bool GenerationRequest::parse(std::string& body) {
    // Parse and validate the request JSON outside infer_mtx, so a malformed request gets its 400 without waiting.
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_api_error(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return false;
    }
    // Free the raw request body once it is parsed: it can be up to 64 MiB and inference does not need it.
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        send_api_error(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return false;
    }

    resp_model_id = (is_anthropic && req.contains("model") && req["model"].is_string() && !req["model"].as_string().empty())
        ? req["model"].as_string() : st.model_id;
    stream = req["stream"].as_bool(false);
    if (req.contains("stream_options") && req["stream_options"].is_object() &&
        req["stream_options"].contains("include_usage")) {
        include_usage = req["stream_options"]["include_usage"].as_bool(false);
    }

    const int64_t max_ctx = std::max<int64_t>(0, st.model.info().max_seq_len);
    int64_t raw_max_tokens = (max_ctx > 0) ? max_ctx : 131072;
    max_tokens_explicit = false;
    if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
        raw_max_tokens = req["max_tokens"].as_int(raw_max_tokens);
        max_tokens_explicit = true;
    } else if (req.contains("max_completion_tokens") && req["max_completion_tokens"].is_number()) {
        raw_max_tokens = req["max_completion_tokens"].as_int(raw_max_tokens);
        max_tokens_explicit = true;
    } else if (is_responses && req.contains("max_output_tokens") && req["max_output_tokens"].is_number()) {
        raw_max_tokens = req["max_output_tokens"].as_int(raw_max_tokens);
        max_tokens_explicit = true;
    }
    if (raw_max_tokens < 0) {
        send_api_error(400, "Bad Request", "invalid_request_error", "max_tokens must be >= 0");
        return false;
    }
    max_tokens = static_cast<int>(std::min<int64_t>(raw_max_tokens, max_ctx));

    max_thinking_tokens = -1;
    think_prefill_closed = false;
    if (req.contains("max_thinking_tokens") && !req["max_thinking_tokens"].is_null()) {
        if (!req["max_thinking_tokens"].is_number()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "max_thinking_tokens must be an integer >= 0");
            return false;
        }
        const int64_t mt = req["max_thinking_tokens"].as_int(-1);
        if (mt < 0) {
            send_api_error(400, "Bad Request", "invalid_request_error", "max_thinking_tokens must be >= 0");
            return false;
        }
        max_thinking_tokens = static_cast<int>(std::min<int64_t>(mt, max_ctx));
    } else if (!is_anthropic && req.contains("thinking_budget") && !req["thinking_budget"].is_null()) {
        if (!req["thinking_budget"].is_number()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "thinking_budget must be an integer >= 0");
            return false;
        }
        const int64_t mt = req["thinking_budget"].as_int(-1);
        if (mt < 0) {
            send_api_error(400, "Bad Request", "invalid_request_error", "thinking_budget must be >= 0");
            return false;
        }
        max_thinking_tokens = static_cast<int>(std::min<int64_t>(mt, max_ctx));
    }

    cache_prompt = CachePromptMode::FULL;
    if (req.contains("cache_prompt") && !req["cache_prompt"].is_null()) {
        if (req["cache_prompt"].is_bool()) {
            cache_prompt = req["cache_prompt"].as_bool(true) ? CachePromptMode::FULL : CachePromptMode::NONE;
        } else if (req["cache_prompt"].is_string() && req["cache_prompt"].as_string() == "prefix") {
            cache_prompt = CachePromptMode::PREFIX_ONLY;
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           "cache_prompt must be a boolean or \"prefix\"");
            return false;
        }
    }

    priority = JobPriority::INTERACTIVE;
    if (req.contains("priority") && !req["priority"].is_null()) {
        if (!req["priority"].is_string()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "priority must be \"interactive\" or \"background\"");
            return false;
        }
        const std::string& p = req["priority"].as_string();
        if (p == "background") {
            priority = JobPriority::BACKGROUND;
        } else if (p == "interactive") {
            priority = JobPriority::INTERACTIVE;
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error", "priority must be \"interactive\" or \"background\"");
            return false;
        }
    }

    if (!is_anthropic && req.contains("n") && !req["n"].is_null()) {
        if (!req["n"].is_int()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "n must be an integer");
            return false;
        }
        const int64_t raw_n = req["n"].as_int();
        if (is_responses) {
            if (raw_n != 1) {
                send_api_error(400, "Bad Request", "invalid_request_error",
                               raw_n > 1 ? "n > 1 is not supported on /v1/responses"
                                         : "n must be 1 on /v1/responses");
                return false;
            }
        } else {
            const int max_n = st.model.supports_batched_decode() ? std::max(1, st.model.max_batch_seqs()) : 1;
            if (raw_n < 1 || raw_n > max_n) {
                send_api_error(400, "Bad Request", "invalid_request_error",
                               "n must be between 1 and " + std::to_string(max_n));
                return false;
            }
        }
        n_choices = static_cast<int>(raw_n);
    }

    const double def_temp  = st.cfg.default_temperature.has_value()
        ? static_cast<double>(*st.cfg.default_temperature) : 1.0;
    const int64_t def_topk = st.cfg.default_top_k.has_value()
        ? static_cast<int64_t>(*st.cfg.default_top_k) : 20;
    const double def_topp  = st.cfg.default_top_p.has_value()
        ? static_cast<double>(*st.cfg.default_top_p) : 0.95;

    const double raw_temp = (req.contains("temperature") && req["temperature"].is_number())
        ? req["temperature"].as_double(def_temp) : def_temp;
    const int64_t raw_top_k = (req.contains("top_k") && req["top_k"].is_number())
        ? req["top_k"].as_int(def_topk) : def_topk;
    const double raw_top_p = (req.contains("top_p") && req["top_p"].is_number())
        ? req["top_p"].as_double(def_topp) : def_topp;
    // Defect 22 (M0) & NORTH_STAR.md 4.9: penalties never fall back; they apply only when sent in the request.
    const double raw_pres = (req.contains("presence_penalty") && req["presence_penalty"].is_number())
        ? req["presence_penalty"].as_double(0.0) : 0.0;
    const double raw_rep  = (req.contains("repetition_penalty") && req["repetition_penalty"].is_number())
        ? req["repetition_penalty"].as_double(1.0) : 1.0;
    sc.temperature      = static_cast<float>(std::clamp(raw_temp, 0.0, 100.0));
    sc.top_k            = static_cast<int>(std::clamp<int64_t>(raw_top_k, 0, std::numeric_limits<int>::max()));
    sc.top_p            = static_cast<float>(std::clamp(raw_top_p, 0.0, 1.0));
    sc.presence_penalty = static_cast<float>(std::clamp(raw_pres, -100.0, 100.0));
    sc.repeat_penalty   = static_cast<float>(std::clamp(raw_rep, 0.01, 100.0));
    if (req.contains("seed") && req["seed"].is_number()) {
        sc.seed = static_cast<uint64_t>(req["seed"].as_int());
    } else if (st.cfg.default_seed.has_value()) {
        sc.seed = *st.cfg.default_seed;
    } else {
        sc.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }

    // Stop sequences (`stop_sequences` for Anthropic, `stop` for OpenAI).
    // Security & exactness caps (NORTH_STAR.md 4.9, Ledger Defects #23 and #59):
    // at most 32 sequences, at most 256 bytes each, at most 2048 bytes total; excess returns 400 (never silently dropped).
    constexpr size_t MAX_STOP_SEQUENCES = 32;
    constexpr size_t MAX_STOP_SEQ_BYTES = 256;
    constexpr size_t MAX_STOP_TOTAL_BYTES = 2048;
    const char* stop_key = is_anthropic ? "stop_sequences" : "stop";
    if (req.contains(stop_key) && !req[stop_key].is_null()) {
        const Json& sv_root = req[stop_key];
        size_t total_stop_bytes = 0;
        if (!is_anthropic && sv_root.is_string()) {
            const auto& s = sv_root.as_string();
            if (s.size() > MAX_STOP_SEQ_BYTES) {
                send_api_error(400, "Bad Request", "invalid_request_error",
                               std::string(stop_key) + " sequence length (" + std::to_string(s.size()) +
                               " bytes) exceeds maximum of 256 bytes");
                return false;
            }
            if (!s.empty()) stop_seqs.push_back(s);
        } else if (sv_root.is_array()) {
            const auto& arr = sv_root.as_array();
            if (arr.size() > MAX_STOP_SEQUENCES) {
                send_api_error(400, "Bad Request", "invalid_request_error",
                               std::string(stop_key) + " has " + std::to_string(arr.size()) +
                               " entries; maximum allowed is 32");
                return false;
            }
            for (const auto& sv : arr) {
                if (!sv.is_string()) {
                    send_api_error(400, "Bad Request", "invalid_request_error",
                                   std::string(stop_key) + " array elements must be strings");
                    return false;
                }
                const auto& s = sv.as_string();
                if (s.size() > MAX_STOP_SEQ_BYTES) {
                    send_api_error(400, "Bad Request", "invalid_request_error",
                                   std::string(stop_key) + " element length (" + std::to_string(s.size()) +
                                   " bytes) exceeds maximum of 256 bytes");
                    return false;
                }
                if (!s.empty()) {
                    total_stop_bytes += s.size();
                    if (total_stop_bytes > MAX_STOP_TOTAL_BYTES) {
                        send_api_error(400, "Bad Request", "invalid_request_error",
                                       std::string(stop_key) + " total size (" + std::to_string(total_stop_bytes) +
                                       " bytes) exceeds maximum of 2048 bytes");
                        return false;
                    }
                    stop_seqs.push_back(s);
                }
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           is_anthropic ? "stop_sequences must be an array of strings"
                                        : "stop must be a string or array of strings");
            return false;
        }
    }

    // Constrained-output fields return a named 400 and increment per-field status counters (Defect #29 / CONSTRAIN).
    {
        std::string rejected_field, constrain_err;
        if (!validate_constrained_output(req, is_anthropic, is_responses, rejected_field, constrain_err)) {
            if (rejected_field == "response_format") {
                st.constrain_400_response_format.fetch_add(1, std::memory_order_relaxed);
            } else if (rejected_field == "output_config.format") {
                st.constrain_400_output_config_format.fetch_add(1, std::memory_order_relaxed);
            } else if (rejected_field == "text.format") {
                st.constrain_400_text_format.fetch_add(1, std::memory_order_relaxed);
            }
            send_api_error(400, "Bad Request", "invalid_request_error", constrain_err);
            return false;
        }
    }

    system_before_tools = is_anthropic;
    tool_schemas = extract_tool_schemas(req);

    if (is_anthropic) {
        std::string parse_err;
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err,
                                              /*allow_empty_messages=*/false, &forced_tool_name,
                                              st.cfg.strip_attribution)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else if (is_responses) {
        std::string parse_err;
        if (!parse_openai_responses_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                            effort, suppress_tools, parse_err,
                                            st.cfg.default_effort, &forced_tool_name)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else if (is_chat) {
        std::string parse_err;
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/false, st.cfg.default_effort,
                                       &forced_tool_name)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else {
        if (!req.contains("prompt")) {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt is required");
            return false;
        }
        const Json& jp = req["prompt"];
        if (jp.is_string()) {
            completion_prompt_ids = st.tok.encode(jp.as_string(), true);
        } else if (jp.is_array() && !jp.as_array().empty()) {
            const auto& arr = jp.as_array();
            if (arr[0].is_string()) {
                std::string joined;
                for (const auto& el : arr) {
                    if (!el.is_string()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    joined += el.as_string();
                }
                completion_prompt_ids = st.tok.encode(joined, true);
            } else if (arr[0].is_int()) {
                const int V = st.model.info().vocab_size;
                completion_prompt_ids.reserve(arr.size());
                for (const auto& el : arr) {
                    if (!el.is_int()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    int64_t tid = el.as_int();
                    if (tid < 0 || tid >= V) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt token ID out of range");
                        return false;
                    }
                    completion_prompt_ids.push_back(static_cast<int>(tid));
                }
            } else {
                send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a string or array");
                return false;
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a non-empty string or array");
            return false;
        }
        if (completion_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
    }
    if (n_choices > 1 && !pending_images.empty()) {
        send_api_error(400, "Bad Request", "invalid_request_error",
                       "n > 1 is not supported for multimodal requests with image inputs");
        return false;
    }
    effort = normalize_effort_string(effort);
    thinking_enabled = (effort != "none");
    allow_tool_parsing = is_chat && !tools_json.empty() && !suppress_tools;
    if (allow_tool_parsing && !forced_tool_name.empty()) {
        forced_tool_prefix = build_forced_tool_prefix(st.model.info().arch, forced_tool_name);
        thinking_enabled = false;
        effort = "none";
    }

    // Resolve cached image metadata outside infer_mtx. An image seen before keeps its hash and token count
    // and is not encoded again when its tokens are inside a reused prefix.
    if (is_chat && !pending_images.empty()) {
        pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);
    }

    // Tokenize outside infer_mtx when no image needs encoding. Tokenization then overlaps another request's
    // GPU work, and an empty or overlong prompt is rejected without waiting for the lock.
    pre_tokenized = (!is_chat || pending_images.empty() || img_state.all_meta_known);
    if (pre_tokenized) {
        if (is_chat) {
            pre_prompt_ids = encode_chat_cached(
                st, msgs, true, effort, tools_json, &pre_sys_prefix_len,
                system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
            if (!forced_tool_prefix.empty()) {
                auto scaffold_ids = st.tok.encode(forced_tool_prefix, /*parse_special=*/true);
                pre_prompt_ids.insert(pre_prompt_ids.end(), scaffold_ids.begin(), scaffold_ids.end());
            } else if (max_thinking_tokens == 0 && thinking_enabled && st.model.info().arch != "inkling2") {
                const auto open_ids = st.tok.encode("<think>", /*parse_special=*/true);
                const auto close_ids = st.tok.encode("</think>", /*parse_special=*/true);
                if (open_ids.size() == 1 && close_ids.size() == 1 &&
                    !pre_prompt_ids.empty() && pre_prompt_ids.back() == open_ids[0]) {
                    pre_prompt_ids.push_back(close_ids[0]);
                    think_prefill_closed = true;
                }
            }
        } else {
            pre_prompt_ids = std::move(completion_prompt_ids);
        }
        if (pre_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           "prompt is too long: " + std::to_string(pre_prompt_ids.size()) +
                           " tokens > " + std::to_string(st.model.info().max_seq_len) + " maximum");
            return false;
        }
    }

    detect_fin = (!stream && client_keep_alive);
    return true;
}

// Prefill and decode under infer_mtx. Streams tokens as they are produced and leaves the final frames and the
// non-streaming response in the *_out members.
bool GenerationRequest::run_locked() {
    // Count this request as waiting before taking infer_mtx, so a running /prewarm stops and releases the lock.
    struct UrgentWaitGuard {
        std::atomic<int>& counter;
        bool active = true;
        explicit UrgentWaitGuard(std::atomic<int>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_acq_rel);
        }
        void release() {
            if (active) {
                counter.fetch_sub(1, std::memory_order_acq_rel);
                active = false;
            }
        }
        ~UrgentWaitGuard() { release(); }
    } urgent_guard(st.urgent_requests);

    // infer_mtx serializes all model, vision and state access across connections.
    std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
    urgent_guard.release();
    struct ReqEndGuard {
        ServerState& st;
        ~ReqEndGuard() {
            st.model.set_prefill_cancel_check({});
            st.model.set_max_spec_tokens(0);
            st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                     std::memory_order_relaxed);
        }
    } req_end_guard{st};
    if (is_client_disconnected(fd, detect_fin)) {
        return false;
    }
    if (g_shutdown_requested.load(std::memory_order_relaxed)) {
        has_deferred_error = true;
        deferred_err_status = 503;
        deferred_err_status_text = "Service Unavailable";
        deferred_err_anth_type = "overloaded_error";
        deferred_err_msg = "Server shutting down";
        return true;
    }
    bool model_dirty = false;

    try {
        double vis_ms = 0.0;
        // Image encoding stops between images when the client goes away or the server shuts down.
        const auto images_cancelled = [&]() {
            return g_shutdown_requested.load(std::memory_order_relaxed) || is_client_disconnected(fd, detect_fin);
        };
        const auto defer_image_error = [&](std::string msg, bool cancelled) {
            has_deferred_error = true;
            deferred_err_status = cancelled ? 503 : 400;
            deferred_err_status_text = cancelled ? "Service Unavailable" : "Bad Request";
            deferred_err_anth_type = cancelled ? "api_error" : "invalid_request_error";
            deferred_err_msg = cancelled ? std::string("request cancelled") : std::move(msg);
        };
        {
            std::string img_err;
            bool cancelled = false;
            if (!encode_missing_image_meta(st, pending_images, msgs, img_state, vis_ms, img_err,
                                           images_cancelled, &cancelled)) {
                defer_image_error(std::move(img_err), cancelled);
            }
        }

        if (!has_deferred_error) {
            const size_t total_req_images = pending_images.size();
            size_t sys_prefix_len = pre_sys_prefix_len;
            std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
            std::vector<int> prompt_ids;
            if (pre_tokenized) {
                prompt_ids = std::move(pre_prompt_ids);
            } else {
                prompt_ids = encode_chat_cached(
                    st, msgs, true, effort, tools_json, &sys_prefix_len,
                    system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
                if (!forced_tool_prefix.empty()) {
                    auto scaffold_ids = st.tok.encode(forced_tool_prefix, /*parse_special=*/true);
                    prompt_ids.insert(prompt_ids.end(), scaffold_ids.begin(), scaffold_ids.end());
                } else if (max_thinking_tokens == 0 && thinking_enabled && st.model.info().arch != "inkling2") {
                    const auto open_ids = st.tok.encode("<think>", /*parse_special=*/true);
                    const auto close_ids = st.tok.encode("</think>", /*parse_special=*/true);
                    if (open_ids.size() == 1 && close_ids.size() == 1 &&
                        !prompt_ids.empty() && prompt_ids.back() == open_ids[0]) {
                        prompt_ids.push_back(close_ids[0]);
                        think_prefill_closed = true;
                    }
                }
                if (prompt_ids.empty()) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = "empty prompt";
                } else if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = "prompt is too long: " + std::to_string(prompt_ids.size()) +
                                       " tokens > " + std::to_string(st.model.info().max_seq_len) + " maximum";
                }
            }

            if (!has_deferred_error) {
                const auto& req_image_hashes = img_state.hashes;
                PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                              /*allow_exact_match=*/false, model_dirty);
                const int start_idx = pr.start_idx;
                const size_t reused_images = pr.reused_images;
                const double restore_ms = pr.restore_ms;
                const char* restore_src = pr.src;

                // Only the images at index >= reused_images need an EncodedImage.
                std::vector<EncodedImage> new_images;
                {
                    std::string img_err;
                    bool cancelled = false;
                    if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                                     new_images, vis_ms, img_err, images_cancelled, &cancelled)) {
                        model_dirty = false;
                        defer_image_error(std::move(img_err), cancelled);
                    }
                }

                if (!has_deferred_error) {
                    Sampler sampler(sc);
                    for (int id : prompt_ids) sampler.observe(id);

                    auto t_req = std::chrono::steady_clock::now();
                    StepStats pf_stats{};
                    int argmax_tok = 0;
                    const float* logits = nullptr;

                    // Snapshot cut points inside the prefill:
                    // (a) the leading system+tools prefix (pin_priority=2, also saved to disk when long enough)
                    // (b) explicit cache_control breakpoints (pin_priority=2)
                    struct PrefillCut {
                        int pos = 0;
                        bool save_disk = false;
                        int pin_priority = 2;
                        bool explicit_cache_control = false;
                    };
                    const bool cache_full = (cache_prompt == CachePromptMode::FULL);
                    const bool cache_prefix_only = (cache_prompt == CachePromptMode::PREFIX_ONLY);
                    const bool cache_any = (cache_prompt != CachePromptMode::NONE);
                    std::vector<PrefillCut> cuts;
                    const size_t min_sys_cut = cache_prefix_only ? 32u : 128u;
                    if (cache_any && is_chat && sys_prefix_len >= min_sys_cut && sys_prefix_len < prompt_ids.size() &&
                        static_cast<int>(sys_prefix_len) > start_idx) {
                        bool save_sys_disk = cache_full && st.disk_cache.enabled() &&
                                             static_cast<int>(sys_prefix_len) >= st.cfg.min_disk_cache_tokens;
                        cuts.push_back(PrefillCut{static_cast<int>(sys_prefix_len), save_sys_disk,
                                                  cache_prefix_only ? 1 : 2, false});
                    }
                    if (cache_full) {
                        for (size_t bp : cache_breakpoints) {
                            if (bp >= 16 && bp < prompt_ids.size() && static_cast<int>(bp) > start_idx) {
                                cuts.push_back(PrefillCut{static_cast<int>(bp), false, 2, true});
                            }
                        }
                    }
                    std::sort(cuts.begin(), cuts.end(), [](const PrefillCut& a, const PrefillCut& b) { return a.pos < b.pos; });
                    std::vector<PrefillCut> merged_cuts;
                    for (const auto& c : cuts) {
                        if (!merged_cuts.empty() && c.pos == merged_cuts.back().pos) {
                            merged_cuts.back().save_disk = merged_cuts.back().save_disk || c.save_disk;
                            merged_cuts.back().pin_priority = std::max(merged_cuts.back().pin_priority, c.pin_priority);
                            merged_cuts.back().explicit_cache_control =
                                merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                        } else if (!merged_cuts.empty() && (c.pos - merged_cuts.back().pos) < 64) {
                            const bool merge_cc = merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                            if (c.save_disk && !merged_cuts.back().save_disk) merged_cuts.back() = c;
                            merged_cuts.back().explicit_cache_control = merge_cc;
                        } else {
                            merged_cuts.push_back(c);
                        }
                    }
                    if (merged_cuts.size() > 4) {
                        // Keep the first cut and the last 3, which bounds the RAM snapshot slots one request takes.
                        std::vector<PrefillCut> trimmed;
                        trimmed.push_back(merged_cuts.front());
                        for (size_t k = merged_cuts.size() - 3; k < merged_cuts.size(); ++k) {
                            trimmed.push_back(merged_cuts[k]);
                        }
                        merged_cuts = std::move(trimmed);
                    }

                    const int img_tok = st.model.image_token_id();

                    auto salvage_prefill_prefix = [&](int done_pos) {
                        done_pos = std::clamp(done_pos, 0, static_cast<int>(prompt_ids.size()));
                        int salvaged_toks = 0;
                        // A cut inside an image span cannot be kept as state; the live state is reset instead.
                        if (is_mid_image_cut(prompt_ids, img_tok, done_pos)) {
                            st.model.reset_seq(Model::kDefaultSeq);
                            st.state_tokens.clear();
                            st.state_image_hashes.clear();
                            st.cached_position.store(0, std::memory_order_relaxed);
                        } else {
                            const size_t done_imgs = std::min(req_image_hashes.size(),
                                                              reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, done_pos));
                            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + done_pos);
                            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + done_imgs);
                            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
                            if (cache_full && done_pos >= 32 && done_pos == st.model.position()) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            salvaged_toks = done_pos;
                        }
                        model_dirty = false;
                        std::fprintf(stderr, "[req] prefill cancelled salvaged=%d tok (prompt=%zu, cached=%d[%s], api=%s)\n",
                                     salvaged_toks, prompt_ids.size(), start_idx, restore_src,
                                     is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    };

                    // Send the SSE headers before prefill starts; validation, tokenization and image encoding
                    // have already succeeded. The `: keep-alive` comments sent during a long prefill then fail
                    // with RST or EPIPE once the client has closed, while a client that only half-closed with
                    // SHUT_WR keeps its stream.
                    auto last_sse_send = SteadyClock::now();
                    bool prefill_aborted = false;
                    if (is_client_disconnected(fd, detect_fin) || g_shutdown_requested.load(std::memory_order_relaxed)) {
                        conn_ok = false;
                        salvage_prefill_prefix(start_idx);
                        prefill_aborted = true;
                    } else if (stream && !headers_sent) {
                        if (!start_sse_stream()) {
                            salvage_prefill_prefix(start_idx);
                            prefill_aborted = true;
                        } else {
                            last_sse_send = SteadyClock::now();
                        }
                    }

                    // The model polls this during prefill. It stops on shutdown or a lost client, and for a
                    // stream it sends a `: keep-alive` comment every 200 ms.
                    auto check_prefill_cancel = [&]() -> bool {
                        if (g_shutdown_requested.load(std::memory_order_relaxed)) return true;
                        if (is_client_disconnected(fd, detect_fin)) {
                            conn_ok = false;
                            return true;
                        }
                        if (stream && headers_sent) {
                            if (!sse_writer.ok()) {
                                conn_ok = false;
                                return true;
                            }
                            auto now = SteadyClock::now();
                            if (now - last_sse_send >= std::chrono::milliseconds(200)) {
                                if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                    conn_ok = false;
                                    return true;
                                }
                                last_sse_send = now;
                            }
                        }
                        return false;
                    };
                    st.model.set_prefill_cancel_check(check_prefill_cancel);

                    int cur_pos = start_idx;
                    int max_cache_created_pos = start_idx;
                    size_t img_cursor = 0;
                    if (!prefill_aborted) {
                        const size_t new_pf_toks = prompt_ids.size() - static_cast<size_t>(start_idx);
                        std::fprintf(stderr, "[req] prefill prompt=%zu (cached=%d[%s], new=%zu, tools=%zu, stream=%d, api=%s)...\n",
                                     prompt_ids.size(), start_idx, restore_src, new_pf_toks, tools_json.size(),
                                     stream ? 1 : 0, is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    }
                    for (const auto& cut : merged_cuts) {
                        if (prefill_aborted) break;
                        if (check_prefill_cancel()) {
                            salvage_prefill_prefix(cur_pos);
                            prefill_aborted = true;
                            break;
                        }
                        StepStats seg_stats{};
                        const size_t seg_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, cut.pos);
                        run_prefill_segment(st.model, prompt_ids.data() + cur_pos, cut.pos - cur_pos,
                                            new_images, img_cursor, seg_imgs, nullptr, &seg_stats);
                        pf_stats.gpu_ms += seg_stats.gpu_ms;
                        if (st.model.was_prefill_cancelled()) {
                            salvage_prefill_prefix(st.model.position());
                            prefill_aborted = true;
                            break;
                        }
                        img_cursor += seg_imgs;
                        cur_pos = cut.pos;

                        if (cache_any) {
                            std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                            const size_t n_hashes = std::min(req_image_hashes.size(), reused_images + img_cursor);
                            std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                            bool cut_ram_saved = st.model.save_ram_snapshot(seg_toks, seg_hashes, cut.pin_priority);
                            bool cut_disk_saved = false;
                            if (cut.save_disk) {
                                cut_disk_saved = st.disk_cache.save(st.model, seg_toks, seg_hashes,
                                                                    /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                            }
                            if (cut.explicit_cache_control && (cut_ram_saved || cut_disk_saved)) {
                                max_cache_created_pos = std::max(max_cache_created_pos, cur_pos);
                            }
                        }
                    }

                    if (!prefill_aborted && check_prefill_cancel()) {
                        salvage_prefill_prefix(cur_pos);
                        prefill_aborted = true;
                    }

                    bool saved_n_minus_1 = false;
                    if (!prefill_aborted) {
                        const int tail_len = static_cast<int>(prompt_ids.size()) - cur_pos;
                        const bool last_tok_is_img = (img_tok >= 0 && !prompt_ids.empty() && prompt_ids.back() == img_tok);
                        const size_t rem_imgs = (img_cursor < new_images.size()) ? (new_images.size() - img_cursor) : 0;
                        if (cache_full && tail_len >= 1024 && prompt_ids.size() >= 1024 && !last_tok_is_img) {
                            // Split a long tail into [cur_pos, N-1) and the final token, and snapshot the state
                            // at N-1. restore_best_ram_snapshot() and disk_cache.try_restore() need a state
                            // shorter than the prompt, so a replay of the same prompt restores N-1 tokens and
                            // prefills one.
                            StepStats tail_stats{};
                            run_prefill_segment(
                                st.model,
                                prompt_ids.data() + cur_pos,
                                tail_len - 1,
                                new_images,
                                img_cursor, rem_imgs,
                                nullptr,
                                &tail_stats
                            );
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (st.model.was_prefill_cancelled() || check_prefill_cancel()) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            } else {
                                if (static_cast<int>(prompt_ids.size() - 1) == st.model.position()) {
                                    std::vector<int> pre_toks(prompt_ids.begin(), prompt_ids.end() - 1);
                                    (void)st.model.save_ram_snapshot(pre_toks, req_image_hashes, /*pin_priority=*/1);
                                    if (st.disk_cache.enabled() && tail_len >= st.cfg.min_disk_cache_tokens) {
                                        (void)st.disk_cache.save(st.model, pre_toks, req_image_hashes,
                                                                 /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                                    }
                                    saved_n_minus_1 = true;
                                }
                                StepStats last_stats{};
                                logits = run_prefill_segment(
                                    st.model,
                                    &prompt_ids.back(),
                                    1,
                                    new_images,
                                    new_images.size(), 0,
                                    sampler.is_greedy() ? &argmax_tok : nullptr,
                                    &last_stats
                                );
                                pf_stats.gpu_ms += last_stats.gpu_ms;
                                if (st.model.was_prefill_cancelled()) {
                                    salvage_prefill_prefix(st.model.position());
                                    prefill_aborted = true;
                                }
                            }
                        } else {
                            StepStats tail_stats{};
                            logits = run_prefill_segment(
                                st.model,
                                prompt_ids.data() + cur_pos,
                                tail_len,
                                new_images,
                                img_cursor, rem_imgs,
                                sampler.is_greedy() ? &argmax_tok : nullptr,
                                &tail_stats
                            );
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (st.model.was_prefill_cancelled()) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            }
                        }
                    }

                    if (!prefill_aborted) {
                        st.model.set_prefill_cancel_check({});
                        st.state_tokens = prompt_ids;
                        st.state_image_hashes = req_image_hashes;
                        st.cached_position.store(st.model.position(), std::memory_order_relaxed);

                        // (c) RAM snapshot after prefill and before generation (pin_priority=1): a follow-up whose
                        // assistant turn tokenizes differently from what was generated can roll back to here.
                        // Skipped when the N-1 snapshot was saved above, to save a slot.
                        if (cache_full && !saved_n_minus_1 && st.state_tokens.size() >= 32 &&
                            static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                        }

                        // Clamp max_tokens to the context left, so decode cannot run past max_seq_len.
                        const int remaining_ctx = std::max(0, st.model.info().max_seq_len - st.model.position());
                        const int eff_max_tokens = std::min(max_tokens, remaining_ctx);

                        int next_tok = 0;
                        if (eff_max_tokens > 0) {
                            next_tok = sampler.is_greedy() ? argmax_tok : sampler.sample(logits, st.model.info().vocab_size);
                        }
                        auto t_first = std::chrono::steady_clock::now();
                        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_req).count() + restore_ms + vis_ms;

                        const uint64_t rseq = st.req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                        std::string req_id = (is_anthropic ? "msg_" : "chatcmpl-") +
                                             std::to_string(st.server_epoch) + "_" + std::to_string(rseq);
                        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();

                        // Unified output state machine & SSE emitter shared with run_batched().
                        const bool is_inkling = (st.model.info().arch == "inkling2");
                        ChoiceState cs(make_fsm_config(is_inkling));
                        seed_forced_tool_choice(cs, is_inkling);
                        StreamEmitter emitter(*this, rseq, req_id, created, is_inkling,
                                              /*check_disc=*/true, /*choice_tc_id=*/false);
                        if (!conn_ok) emitter.mark_dead();
                        emitter.last_sse_send = last_sse_send;

                        // Anthropic cache accounting: input + cache_creation + cache_read == prompt_ids.size()
                        const int64_t anth_cache_read = static_cast<int64_t>(start_idx);
                        const int64_t anth_cache_create = std::max<int64_t>(
                            0, static_cast<int64_t>(max_cache_created_pos) - static_cast<int64_t>(start_idx));
                        const int64_t anth_uncached_in = std::max<int64_t>(
                            0, static_cast<int64_t>(prompt_ids.size()) - anth_cache_read - anth_cache_create);
                        emitter.send_initial_framing(anth_uncached_in, anth_cache_create, anth_cache_read, /*n_choices=*/1);

                        int mtp_acc = 0, mtp_dft = 0, pld_hits = 0;
                        auto t_dec0 = std::chrono::steady_clock::now();

                        // Guard against runaway <think> hesitation spirals (e.g. repeating the same 16-token
                        // hesitation phrase >=4x within the recent 1024-token reasoning window): cleanly
                        // inject </think>\n\n so the model immediately produces its answer or tool call.
                        const bool env_disable_think_guard =
                            options::get_bool(options::OptionId::NoThinkLoopBreak, false);
                        const bool has_think_budget = (max_thinking_tokens > 0);
                        std::vector<int> think_close_seq;
                        if (is_chat && thinking_enabled && !think_prefill_closed && !is_inkling &&
                            (!env_disable_think_guard || has_think_budget)) {
                            std::vector<int> close_ids = st.tok.encode("</think>", /*parse_special=*/true);
                            if (close_ids.size() == 1) {
                                think_close_seq.push_back(close_ids[0]);
                                // Qwen4 and LFM3 templates emit </think> directly followed by trimmed content/<tool_call>
                                // with no "\n\n"; injecting "\n\n" causes a 100% live KV mismatch on the next turn.
                                if (st.model.info().arch != "qwen4" && st.model.info().arch != "lfm3") {
                                    std::vector<int> nl_ids = st.tok.encode("\n\n", /*parse_special=*/false);
                                    for (int tid : nl_ids) think_close_seq.push_back(tid);
                                }
                            }
                        }
                        bool think_loop_break_armed = !think_close_seq.empty();
                        bool think_loop_detected = false;
                        bool think_budget_exceeded = false;
                        std::vector<int> think_toks;
                        if (think_loop_break_armed) think_toks.reserve(1024);

                        auto check_think_tail_loop = [&](const std::vector<int>& toks) -> bool {
                            constexpr size_t kMinToks = 256;
                            constexpr size_t kWin = 1024;
                            constexpr size_t kPatLen = 16;
                            constexpr int kNeedHits = 4;
                            const size_t n = toks.size();
                            if (n < kMinToks) return false;
                            const size_t lo = (n > kWin) ? (n - kWin) : 0;
                            if (n - lo < kPatLen * static_cast<size_t>(kNeedHits)) return false;
                            const int* pat = toks.data() + (n - kPatLen);
                            const int p0 = pat[0];
                            const int p_last = pat[kPatLen - 1];
                            int hits = 0;
                            size_t pos = n - kPatLen;
                            for (;;) {
                                if (toks[pos] == p0 && toks[pos + kPatLen - 1] == p_last &&
                                    std::memcmp(toks.data() + pos, pat, kPatLen * sizeof(int)) == 0) {
                                    if (++hits >= kNeedHits) return true;
                                    if (pos < lo + (kPatLen / 2)) break;
                                    pos -= (kPatLen / 2);
                                } else {
                                    if (pos == lo) break;
                                    --pos;
                                }
                            }
                            return false;
                        };

                        auto emit_tok = [&](int tok_id, bool& was_emitted) -> bool {
                            was_emitted = false;
                            if (is_eos(tok_id, st.model.info().eos_token_ids)) {
                                cs.finish_reason = "stop";
                                return false;
                            }
                            ++cs.gen_count;
                            was_emitted = true;

                            if (is_inkling && is_chat) {
                                std::string raw_sp = st.tok.decode_token(tok_id, false);
                                if (raw_sp == "<|content_model_end_sampling|>") {
                                    --cs.gen_count;
                                    was_emitted = false;
                                    cs.finish_reason = "stop";
                                    return false;
                                }
                                if (raw_sp == "<|content_thinking|>") {
                                    cs.fsm.enter_reasoning(cs.evs);
                                    emitter.dispatch_fsm_events(cs, 0);
                                    return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|content_text|>") {
                                    cs.fsm.enter_text(cs.evs);
                                    emitter.dispatch_fsm_events(cs, 0);
                                    return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|content_invoke_tool_json|>") {
                                    if (allow_tool_parsing) cs.fsm.enter_tool_call(cs.evs);
                                    else cs.fsm.enter_text(cs.evs);
                                    emitter.dispatch_fsm_events(cs, 0);
                                    return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|end_message|>") {
                                    if (cs.fsm.state() == mi::text::OutputFsm::State::TOOL_CALL) {
                                        cs.fsm.finish_tool_call(cs.evs);
                                    } else {
                                        cs.fsm.enter_text(cs.evs);
                                    }
                                    emitter.dispatch_fsm_events(cs, 0);
                                    return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                                }
                                if (st.tok.is_special(tok_id)) return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                                std::string piece = st.tok.decode_token(tok_id, true);
                                cs.fsm.feed(piece, cs.evs);
                                emitter.dispatch_fsm_events(cs, 0);
                                return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                            }

                            // Chat keeps added tokens (</think>, <tool_call>, ...): OutputFsm parses them incrementally.
                            std::string piece = st.tok.decode_token(tok_id, !is_chat);
                            if (!piece.empty()) {
                                if (is_chat && (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>")) {
                                    return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                                }
                                cs.fsm.feed(piece, cs.evs);
                                emitter.dispatch_fsm_events(cs, 0);
                            }
                            if (think_loop_break_armed) {
                                if (cs.fsm.state() == mi::text::OutputFsm::State::REASONING) {
                                    think_toks.push_back(tok_id);
                                    if (has_think_budget && !think_budget_exceeded &&
                                        static_cast<int>(think_toks.size()) >= max_thinking_tokens) {
                                        // Qwen4 trims trailing whitespace inside <think>...</think> on replay; waiting up to
                                        // 4 grace tokens for a non-whitespace token keeps live KV 100% aligned on the next turn.
                                        const bool ends_ws = !piece.empty() &&
                                            (piece.back() == ' ' || piece.back() == '\n' ||
                                             piece.back() == '\r' || piece.back() == '\t');
                                        const bool allow_grace = (st.model.info().arch == "qwen4") && ends_ws &&
                                            static_cast<int>(think_toks.size()) < max_thinking_tokens + 4;
                                        if (!allow_grace) {
                                            think_budget_exceeded = true;
                                        }
                                    } else if (!env_disable_think_guard && !think_loop_detected &&
                                               check_think_tail_loop(think_toks)) {
                                        think_loop_detected = true;
                                    }
                                } else {
                                    think_loop_break_armed = false;
                                    think_loop_detected = false;
                                    think_budget_exceeded = false;
                                    think_toks.clear();
                                }
                            }
                            return emitter.is_alive() && !cs.hit_stop && (cs.gen_count < eff_max_tokens);
                        };

                        bool first_emitted = false;
                        if (emitter.is_alive() && is_client_disconnected(fd, detect_fin)) {
                            emitter.mark_dead();
                        }
                        bool keep_going = (emitter.is_alive() && eff_max_tokens > 0) ? emit_tok(next_tok, first_emitted) : false;
                        std::vector<int> mtp_batch;
                        const int spec_max_batch = std::max(8, st.model.mtp_depth() + 1);
                        bool aborted_by_shutdown = false;
                        while (keep_going) {
                            if (g_shutdown_requested.load(std::memory_order_relaxed)) {
                                aborted_by_shutdown = true;
                                break;
                            }
                            if (is_client_disconnected(fd, detect_fin) || (stream && !sse_writer.ok())) {
                                emitter.mark_dead();
                                break;
                            }
                            // While output is held back (e.g. buffering a tool call), probe frequently so barge-in disconnects abort promptly.
                            if (stream && cs.fsm.has_buffered_output()) {
                                auto now = SteadyClock::now();
                                if (now - emitter.last_sse_send >= std::chrono::milliseconds(150)) {
                                    if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                        emitter.mark_dead();
                                        break;
                                    }
                                    emitter.last_sse_send = now;
                                }
                            }
                            if (st.model.position() >= st.model.info().max_seq_len) {
                                cs.finish_reason = "length";
                                break;
                            }
                            if ((think_loop_detected || think_budget_exceeded) && think_loop_break_armed &&
                                cs.fsm.state() == mi::text::OutputFsm::State::REASONING) {
                                const size_t think_n = think_toks.size();
                                const bool by_budget = think_budget_exceeded;
                                think_loop_break_armed = false;
                                think_loop_detected = false;
                                think_budget_exceeded = false;
                                think_toks.clear();
                                const int inject_n = 1 + static_cast<int>(think_close_seq.size());
                                if (st.model.position() + inject_n <= st.model.info().max_seq_len &&
                                    cs.gen_count + static_cast<int>(think_close_seq.size()) < eff_max_tokens) {
                                    if (by_budget) {
                                        std::fprintf(stderr,
                                                     "[req] thinking budget reached at gen=%d (think=%zu/%d); "
                                                     "force-closing </think>\n",
                                                     cs.gen_count, think_n, max_thinking_tokens);
                                    } else {
                                        std::fprintf(stderr,
                                                     "[req] thinking repetition loop detected at gen=%d (think=%zu); "
                                                     "force-closing </think>\n",
                                                     cs.gen_count, think_n);
                                    }
                                    std::vector<int> feed;
                                    feed.reserve(static_cast<size_t>(inject_n));
                                    sampler.observe(next_tok);
                                    st.state_tokens.push_back(next_tok);
                                    feed.push_back(next_tok);
                                    for (int ctok : think_close_seq) {
                                        sampler.observe(ctok);
                                        bool emitted_c = false;
                                        keep_going = emit_tok(ctok, emitted_c);
                                        st.state_tokens.push_back(ctok);
                                        feed.push_back(ctok);
                                        if (!keep_going) break;
                                    }
                                    int next_argmax = 0;
                                    const float* lg = st.model.forward(feed.data(), static_cast<int>(feed.size()), &next_argmax);
                                    if (!keep_going) break;
                                    next_tok = sampler.is_greedy()
                                        ? next_argmax
                                        : sampler.sample(lg, st.model.info().vocab_size);
                                    bool emitted_after = false;
                                    keep_going = emit_tok(next_tok, emitted_after);
                                    continue;
                                }
                            }
                            sampler.observe(next_tok);
                            const int rem_toks = eff_max_tokens - cs.gen_count;
                            // Limit a speculative step to the tokens left, so it does not advance model.position()
                            // past max_tokens and leave the model state out of step with state_tokens.
                            const bool allow_spec = is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2);
                            if (allow_spec && ((sampler.is_greedy() && st.model.has_mtp()) ||
                                               (!sampler.is_greedy() && st.model.supports_mtp_sampled()))) {
                                st.model.set_max_spec_tokens(rem_toks);
                                mtp_batch.clear();
                                StepStats ms{};
                                if (sampler.is_greedy()) {
                                    st.model.forward_mtp_greedy(next_tok, mtp_batch, &ms);
                                } else {
                                    st.model.forward_mtp_sampled(next_tok, sampler, mtp_batch, &ms);
                                }
                                mtp_acc += ms.mtp_accepted;
                                mtp_dft += ms.mtp_drafted;
                                pld_hits += ms.pld_hits;
                                st.state_tokens.push_back(next_tok);
                                emitter.defer_sse_flush = stream;
                                for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                    int t = mtp_batch[j];
                                    if (sampler.is_greedy() && j + 1 < mtp_batch.size()) sampler.observe(t);
                                    bool emitted_j = false;
                                    keep_going = emit_tok(t, emitted_j);
                                    if (emitted_j && !cs.hit_stop && j + 1 < mtp_batch.size()) {
                                        st.state_tokens.push_back(t);
                                    }
                                    if (!keep_going) break;
                                }
                                emitter.defer_sse_flush = false;
                                if (!emitter.flush_sse()) keep_going = false;
                                if (mtp_batch.empty()) break;
                                next_tok = mtp_batch.back();
                            } else if (sampler.is_greedy()) {
                                st.state_tokens.push_back(next_tok);
                                next_tok = st.model.forward_greedy(next_tok);
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            } else {
                                st.state_tokens.push_back(next_tok);
                                const float* lg = st.model.forward(&next_tok, 1);
                                next_tok = sampler.sample(lg, st.model.info().vocab_size);
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            }
                        }
                        st.model.set_max_spec_tokens(0);

                        // If a speculative batch advanced model.position() past the emitted tokens (EOS, stop or
                        // max_tokens inside the batch), attempt exact rewind_to() first; clear state_tokens only
                        // if exact recurrent-safe rewind is unavailable.
                        if (static_cast<int>(st.state_tokens.size()) != st.model.position()) {
                            const int target_pos = static_cast<int>(st.state_tokens.size());
                            if (!(st.model.position() > target_pos && st.model.rewind_to(target_pos) &&
                                  st.model.position() == target_pos)) {
                                st.state_tokens.clear();
                                st.state_image_hashes.clear();
                            }
                        }
                        st.cached_position.store(static_cast<int>(st.state_tokens.size()), std::memory_order_relaxed);

                        // The final flush stays in emitter.sse_buf; it is sent after infer_mtx is released.
                        emitter.defer_sse_flush = stream;
                        emitter.finalize_choice(cs, 0, nullptr, /*emit_oai_finish=*/false);
                        emitter.defer_sse_flush = false;
                        conn_ok = emitter.is_alive();

                        auto t_dec1 = std::chrono::steady_clock::now();
                        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
                        double dec_tps = (cs.gen_count > 1 && dec_s > 0.0) ? ((cs.gen_count - 1) / dec_s) : 0.0;
                        std::fprintf(stderr, "[req] prompt=%zu (cached=%d[%s], rest=%.1fms, vis=%.1fms, imgs=%zu) gen=%d tools=%zu ttft=%.1fms decode=%.1f tok/s",
                                     prompt_ids.size(), start_idx, restore_src, restore_ms, vis_ms, total_req_images,
                                     cs.gen_count, cs.emitted_tools.size(), ttft_ms, dec_tps);
                        if (mtp_dft > 0) {
                            std::fprintf(stderr, " spec=%d/%d(%.0f%%,pld=%d)", mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft, pld_hits);
                        }
                        std::fprintf(stderr, "\n");

                        // (d) RAM snapshot of the end-of-turn state (pin_priority=1), before infer_mtx is released
                        if (cache_full && conn_ok && static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            if (st.state_tokens.size() >= 32) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            want_disk_save = st.disk_cache.enabled() &&
                                             static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens;
                        }

                        model_dirty = false;
                        if (aborted_by_shutdown) {
                            // A decode cut short by shutdown returns 503, not a truncated 200.
                            has_deferred_error = true;
                            deferred_err_status = 503;
                            deferred_err_status_text = "Service Unavailable";
                            deferred_err_anth_type = "overloaded_error";
                            deferred_err_msg = "Server shutting down";
                        } else {
                            completed_ok = true;
                            prompt_len_out = prompt_ids.size();
                            start_idx_out = start_idx;
                            max_cache_created_pos_out = max_cache_created_pos;
                            gen_count_out = cs.gen_count;
                            req_id_out = std::move(req_id);
                            created_out = created;
                            emitter.move_choice0_to_req(cs);
                            deferred_final_sse = std::move(emitter.sse_buf);
                        }
                    } else if (g_shutdown_requested.load(std::memory_order_relaxed) &&
                               !is_client_disconnected(fd, detect_fin)) {
                        has_deferred_error = true;
                        deferred_err_status = 503;
                        deferred_err_status_text = "Service Unavailable";
                        deferred_err_anth_type = "overloaded_error";
                        deferred_err_msg = "Server shutting down";
                    }
                }
            }
        }
    } catch (...) {
        if (model_dirty) reset_model_state(st);
        has_deferred_error = true;
        deferred_err_status = 500;
        deferred_err_status_text = "Internal Server Error";
        deferred_err_anth_type = "api_error";
        deferred_err_msg = current_exception_message();
    }
    return true;
}

// Continuous batching execution path for models with supports_batched_decode() == true.
// Submits this request to st.batch_scheduler (supporting concurrent HTTP clients, shared-prefix COW
// attachment, chunked prefill interleaving, and OpenAI n > 1 prompt-once tree forking).
bool GenerationRequest::run_batched() {
    if (is_client_disconnected(fd, detect_fin)) {
        return false;
    }
    if (g_shutdown_requested.load(std::memory_order_relaxed)) {
        has_deferred_error = true;
        deferred_err_status = 503;
        deferred_err_status_text = "Service Unavailable";
        deferred_err_anth_type = "overloaded_error";
        deferred_err_msg = "Server shutting down";
        return true;
    }
    if (!st.batch_scheduler) {
        return run_locked();
    }

    const uint64_t rseq = st.req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string req_id = (is_anthropic ? "msg_" : "chatcmpl-") +
                               std::to_string(st.server_epoch) + "_" + std::to_string(rseq);
    const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto t_req = SteadyClock::now();

    std::vector<int> prompt_ids = std::move(pre_prompt_ids);
    const size_t prompt_len = prompt_ids.size();

    conn_ok = true;
    if (stream && !headers_sent) {
        if (!start_sse_stream()) return false;
        // Defect #26 (NORTH_STAR.md 4.9): emit an immediate admission event so streaming clients receive bytes right away.
        if (!sse_writer.enqueue(": admitted\n\n")) {
            conn_ok = false;
            return false;
        }
    }

    struct BatchConnCtx {
        std::mutex mtx;
        std::condition_variable cv;
        bool done = false;
        bool prefill_done = false;
        bool ok = true;
        std::string err_msg;
        int cached_tokens = 0;
        int max_cache_created_pos = 0;
        double ttft_ms = 0.0;
        std::vector<int> disk_save_tokens;
        StreamEmitter emitter;
        std::vector<ChoiceState> choices;

        BatchConnCtx(GenerationRequest& r, uint64_t seq, std::string rid, int64_t cr)
            : emitter(r, seq, std::move(rid), cr, /*inkling=*/false, /*check_disc=*/false, /*choice_tc_id=*/true) {}
    };

    auto ctx = std::make_shared<BatchConnCtx>(*this, rseq, req_id, created);
    ctx->choices.reserve(static_cast<size_t>(n_choices));
    for (int k = 0; k < n_choices; ++k) {
        ctx->choices.emplace_back(make_fsm_config(/*is_inkling=*/false));
        seed_forced_tool_choice(ctx->choices.back(), /*is_inkling=*/false);
    }

    BatchRequestSpec spec{};
    spec.prompt_ids = std::move(prompt_ids);
    spec.max_tokens = max_tokens;
    spec.max_tokens_explicit = max_tokens_explicit;
    spec.n = n_choices;
    spec.sampler_cfg = sc;
    spec.eos_token_ids = st.model.info().eos_token_ids;
    spec.prefill_chunk_tokens = prefill_chunk_grid_for_model(st.model);
    const bool cache_full = (cache_prompt == CachePromptMode::FULL);
    const bool cache_any  = (cache_prompt != CachePromptMode::NONE);
    spec.snapshot_cut_pos = (cache_any && is_chat) ? pre_sys_prefix_len : 0u;
    if (cache_full) {
        spec.cache_breakpoints = pre_cache_breakpoints;
    }
    spec.priority = priority;
    spec.cache_prompt = cache_prompt;

    // Defect #18: wire disk prefix cache restore into the batched path.
    if (cache_full && st.disk_cache.enabled()) {
        spec.try_disk_restore = [this](Model::SeqId seq, const std::vector<int>& prompt, int ram_matched) -> int {
            const size_t min_len = static_cast<size_t>(
                std::max(ram_matched, std::max(0, st.cfg.min_disk_cache_tokens - 1)));
            std::vector<int> restored_toks;
            const int n_disk = st.disk_cache.try_restore(
                st.model, prompt, restored_toks, {}, nullptr, min_len);
            if (n_disk > ram_matched &&
                restored_toks.size() == static_cast<size_t>(n_disk) &&
                st.model.position() == n_disk) {
                (void)st.model.save_ram_snapshot(restored_toks, {}, /*pin_priority=*/1);
                st.state_tokens = std::move(restored_toks);
                st.state_image_hashes.clear();
                st.cached_position.store(n_disk, std::memory_order_relaxed);
                st.model.reset_seq(seq);
                const int m = st.model.attach_cached_prefix(seq, prompt, /*allow_exact=*/false);
                return m;
            }
            return ram_matched;
        };
    }

    spec.on_cache_created = [ctx](int max_created) {
        ctx->max_cache_created_pos = max_created;
    };

    if (cache_full) {
        spec.on_disk_save_candidate = [this, ctx](std::vector<int> full_toks) {
            if (st.disk_cache.enabled() && static_cast<int>(full_toks.size()) >= st.cfg.min_disk_cache_tokens) {
                ctx->disk_save_tokens = std::move(full_toks);
            }
        };
    }

    spec.is_cancelled = [this, ctx]() -> bool {
        if (g_shutdown_requested.load(std::memory_order_relaxed)) return true;
        if (!ctx->emitter.is_alive()) return true;
        if (is_client_disconnected(fd, detect_fin) || (stream && !sse_writer.ok())) {
            ctx->emitter.mark_dead();
            return true;
        }
        return false;
    };

    spec.on_prefill_done = [this, ctx, t_req, prompt_len](int cached) {
        {
            std::lock_guard<std::mutex> lk(ctx->mtx);
            ctx->prefill_done = true;
        }
        ctx->cached_tokens = cached;
        ctx->ttft_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t_req).count();
        const int64_t cache_read = static_cast<int64_t>(cached);
        const int64_t cache_create = std::max<int64_t>(
            0, static_cast<int64_t>(ctx->max_cache_created_pos) - cache_read);
        const int64_t uncached_in = std::max<int64_t>(
            0, static_cast<int64_t>(prompt_len) - cache_read - cache_create);
        ctx->emitter.send_initial_framing(uncached_in, cache_create, cache_read, n_choices);
    };

    spec.on_token = [this, ctx](int cidx, int tok_id) -> bool {
        if (!ctx->emitter.is_alive()) return false;
        ChoiceState& cs = ctx->choices[static_cast<size_t>(cidx)];
        ++cs.gen_count;
        std::string piece = st.tok.decode_token(tok_id, !is_chat);
        if (!piece.empty()) {
            if (is_chat && (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>")) {
                return ctx->emitter.is_alive() && !cs.hit_stop;
            }
            cs.fsm.feed(piece, cs.evs);
            ctx->emitter.dispatch_fsm_events(cs, cidx);
        }
        return ctx->emitter.is_alive() && !cs.hit_stop;
    };

    spec.on_choice_done = [ctx](int cidx, const std::string& reason, int /*gen_cnt*/) {
        ChoiceState& cs = ctx->choices[static_cast<size_t>(cidx)];
        ctx->emitter.finalize_choice(cs, cidx, &reason, /*emit_oai_finish=*/true);
    };

    spec.on_request_done = [ctx](bool ok, const std::string& err) {
        {
            std::lock_guard<std::mutex> lk(ctx->mtx);
            ctx->ok = ok;
            ctx->err_msg = err;
            ctx->done = true;
        }
        ctx->cv.notify_one();
    };

    st.batch_scheduler->submit(std::move(spec));

    {
        std::unique_lock<std::mutex> lk(ctx->mtx);
        while (!ctx->done) {
            if (stream) {
                // Short keep-alive cadence during prefill (500 ms) and during post-prefill holdback (1000 ms)
                // so disconnected streaming clients are detected promptly without stalling other lanes.
                const auto wait_slice = ctx->prefill_done
                    ? std::chrono::milliseconds(1000)
                    : std::chrono::milliseconds(500);
                ctx->cv.wait_for(lk, wait_slice, [&]() { return ctx->done; });
                if (!ctx->done && sse_writer.ok()) {
                    const int64_t now_ns = SteadyClock::now().time_since_epoch().count();
                    const int64_t last_ns = ctx->emitter.last_sse_ns.load(std::memory_order_relaxed);
                    const int64_t threshold_ns = ctx->prefill_done ? 1000000000LL : 500000000LL;
                    if (now_ns - last_ns >= threshold_ns) {
                        if (!sse_writer.enqueue(": keep-alive\n\n")) {
                            ctx->emitter.mark_dead();
                        } else {
                            ctx->emitter.last_sse_ns.store(now_ns, std::memory_order_relaxed);
                        }
                    }
                }
            } else {
                ctx->cv.wait(lk, [&]() { return ctx->done; });
            }
        }
    }

    conn_ok = ctx->emitter.is_alive();
    if (!ctx->ok) {
        if (!conn_ok) return false;
        const bool is_shut = g_shutdown_requested.load(std::memory_order_relaxed) ||
                             ctx->err_msg == "Server shutting down";
        const bool is_budget = !is_shut &&
                               (ctx->err_msg.find("byte budget") != std::string::npos);
        has_deferred_error = true;
        deferred_err_status = (is_shut || is_budget) ? 503 : 500;
        deferred_err_status_text = (is_shut || is_budget) ? "Service Unavailable" : "Internal Server Error";
        deferred_err_anth_type = (is_shut || is_budget) ? "overloaded_error" : "api_error";
        deferred_err_msg = ctx->err_msg.empty() ? "Batch inference failed" : ctx->err_msg;
        return true;
    }

    int total_gen = 0;
    for (const auto& cs : ctx->choices) total_gen += cs.gen_count;

    const auto t_end = SteadyClock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_req).count();
    const double dec_s = std::max(1e-6, (total_ms - ctx->ttft_ms) / 1000.0);
    const double dec_tps = (total_gen > n_choices) ? ((total_gen - n_choices) / dec_s) : 0.0;
    std::fprintf(stderr, "[batch-req] prompt=%zu (cached=%d) n=%d gen=%d ttft=%.1fms total=%.1fms eff_decode=%.1f tok/s\n",
                 prompt_len, ctx->cached_tokens, n_choices, total_gen, ctx->ttft_ms, total_ms, dec_tps);

    completed_ok = true;
    prompt_len_out = prompt_len;
    start_idx_out = ctx->cached_tokens;
    max_cache_created_pos_out = std::max(ctx->cached_tokens, ctx->max_cache_created_pos);
    gen_count_out = total_gen;
    if (!ctx->disk_save_tokens.empty() && st.disk_cache.enabled()) {
        disk_save_tokens = std::move(ctx->disk_save_tokens);
        want_disk_save = true;
    }
    req_id_out = req_id;
    created_out = created;
    batch_stream_finish_emitted = stream && !is_anthropic && !is_responses;
    ctx->emitter.move_choice0_to_req(ctx->choices[0]);

    extra_choices_out.clear();
    for (int k = 1; k < n_choices; ++k) {
        ChoiceState& ck = ctx->choices[static_cast<size_t>(k)];
        extra_choices_out.push_back(ChoiceOut{
            std::move(ck.finish_reason),
            std::move(ck.full_reasoning),
            std::move(ck.full_content),
            std::move(ck.emitted_tools),
            ck.gen_count
        });
    }
    return true;
}

// Sends the deferred error or the final response. Runs after infer_mtx is released.
bool GenerationRequest::send_response() {
    // Flush and join AsyncSseWriter outside infer_mtx, before final frames or errors are written to fd directly.
    if (stream && headers_sent) {
        if (!deferred_final_sse.empty() && sse_writer.ok()) {
            sse_writer.enqueue(std::move(deferred_final_sse));
        }
        deferred_final_sse.clear();
        sse_writer.finish();
        if (!sse_writer.ok()) conn_ok = false;
    } else {
        sse_writer.finish();
    }

    if (has_deferred_error) {
        if (headers_sent) {
            if (is_anthropic) {
                Json::Object err_obj;
                err_obj["type"] = deferred_err_anth_type;
                err_obj["message"] = deferred_err_msg;
                Json::Object evt;
                evt["type"] = "error";
                evt["error"] = std::move(err_obj);
                send_str(fd, "event: error\ndata: " + Json(std::move(evt)).dump() + "\n\n");
            } else if (is_responses) {
                Json::Object err_obj;
                err_obj["type"] = "server_error";
                err_obj["message"] = deferred_err_msg;
                Json::Object evt;
                evt["type"] = "error";
                evt["error"] = std::move(err_obj);
                send_str(fd, "event: error\ndata: " + Json(std::move(evt)).dump() + "\n\n");
            } else {
                Json::Object err_obj;
                err_obj["message"] = deferred_err_msg;
                err_obj["type"] = "server_error";
                Json::Object evt;
                evt["error"] = std::move(err_obj);
                send_str(fd, "data: " + Json(std::move(evt)).dump() + "\n\n");
                send_str(fd, "data: [DONE]\n\n");
            }
        } else {
            send_api_error(deferred_err_status, deferred_err_status_text, deferred_err_anth_type, deferred_err_msg);
        }
        return false;
    }

    if (!completed_ok) {
        return false;
    }

    // The final response is serialized and sent outside infer_mtx.
    const int64_t anth_cache_read = static_cast<int64_t>(start_idx_out);
    const int64_t anth_cache_create = std::max<int64_t>(
        0, static_cast<int64_t>(max_cache_created_pos_out) - static_cast<int64_t>(start_idx_out));
    const int64_t anth_uncached_in = std::max<int64_t>(
        0, static_cast<int64_t>(prompt_len_out) - anth_cache_read - anth_cache_create);

    if (is_anthropic) {
        std::string anth_stop_reason = "end_turn";
        if (!emitted_tools_out.empty() && finish_reason_out != "length") {
            anth_stop_reason = "tool_use";
        } else if (hit_stop_out) {
            anth_stop_reason = "stop_sequence";
        } else if (finish_reason_out == "length") {
            anth_stop_reason = "max_tokens";
        }

        if (stream) {
            if (conn_ok) {
                append_close_anth_block(deferred_final_sse, anth_open_out, anth_block_idx_out);
                Json::Object d;
                d["stop_reason"] = anth_stop_reason;
                if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                    d["stop_sequence"] = matched_stop_seq_out;
                } else {
                    d["stop_sequence"] = nullptr;
                }
                Json::Object u;
                u["output_tokens"] = static_cast<int64_t>(gen_count_out);
                Json::Object md;
                md["type"] = "message_delta";
                md["delta"] = std::move(d);
                md["usage"] = std::move(u);
                deferred_final_sse += "event: message_delta\ndata: ";
                Json(std::move(md)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                Json::Object ms;
                ms["type"] = "message_stop";
                deferred_final_sse += "event: message_stop\ndata: ";
                Json(std::move(ms)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Array content_blocks;
            for (const auto& blk : anth_blocks_out) {
                if (blk.kind == AnthOutBlock::Kind::THINKING) {
                    if (blk.text.empty()) continue;
                    Json::Object tb;
                    tb["type"] = "thinking";
                    tb["thinking"] = blk.text;
                    tb["signature"] = "mometal";
                    content_blocks.push_back(Json(std::move(tb)));
                } else if (blk.kind == AnthOutBlock::Kind::TEXT) {
                    if (blk.text.empty()) continue;
                    Json::Object tx;
                    tx["type"] = "text";
                    tx["text"] = blk.text;
                    content_blocks.push_back(Json(std::move(tx)));
                } else {
                    Json input_obj = Json(Json::Object{});
                    if (!blk.tool.arguments_json.empty()) {
                        try {
                            Json parsed = parse_json(blk.tool.arguments_json);
                            if (parsed.is_object()) input_obj = std::move(parsed);
                        } catch (...) {}
                    }
                    Json::Object tu;
                    tu["type"] = "tool_use";
                    tu["id"] = blk.tool.id;
                    tu["name"] = blk.tool.name;
                    tu["input"] = std::move(input_obj);
                    content_blocks.push_back(Json(std::move(tu)));
                }
            }
            Json::Object u;
            u["input_tokens"] = anth_uncached_in;
            u["cache_creation_input_tokens"] = anth_cache_create;
            u["cache_read_input_tokens"] = anth_cache_read;
            u["output_tokens"] = static_cast<int64_t>(gen_count_out);

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["type"] = "message";
            resp["role"] = "assistant";
            resp["model"] = resp_model_id;
            resp["content"] = std::move(content_blocks);
            resp["stop_reason"] = anth_stop_reason;
            if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                resp["stop_sequence"] = matched_stop_seq_out;
            } else {
                resp["stop_sequence"] = nullptr;
            }
            resp["usage"] = std::move(u);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
        } else {
            conn_ok = false;
        }
    } else if (is_responses) {
        Json::Object usage;
        usage["input_tokens"] = static_cast<int64_t>(prompt_len_out);
        usage["output_tokens"] = static_cast<int64_t>(gen_count_out);
        usage["total_tokens"] = static_cast<int64_t>(prompt_len_out + static_cast<size_t>(gen_count_out));
        Json::Object idet;
        idet["cached_tokens"] = static_cast<int64_t>(start_idx_out);
        usage["input_tokens_details"] = std::move(idet);

        const bool resp_incomplete = (finish_reason_out == "length");
        Json::Array output_items;
        if (!full_content_out.empty() || emitted_tools_out.empty()) {
            Json::Object txt;
            txt["type"] = "output_text";
            txt["text"] = full_content_out;
            Json::Array c_arr;
            c_arr.push_back(Json(std::move(txt)));
            Json::Object m_item;
            m_item["type"] = "message";
            m_item["id"] = "msg_" + req_id_out;
            m_item["status"] = resp_incomplete ? "incomplete" : "completed";
            m_item["role"] = "assistant";
            m_item["content"] = std::move(c_arr);
            output_items.push_back(Json(std::move(m_item)));
        }
        for (const auto& tc : emitted_tools_out) {
            Json::Object fc;
            fc["type"] = "function_call";
            fc["id"] = "fc_" + tc.id;
            fc["call_id"] = tc.id;
            fc["name"] = tc.name;
            fc["arguments"] = tc.arguments_json;
            fc["status"] = "completed";
            output_items.push_back(Json(std::move(fc)));
        }
        Json::Object resp;
        resp["id"] = "resp_" + req_id_out;
        resp["object"] = "response";
        resp["created_at"] = created_out;
        resp["status"] = resp_incomplete ? "incomplete" : "completed";
        if (resp_incomplete) {
            Json::Object inc;
            inc["reason"] = "max_output_tokens";
            resp["incomplete_details"] = std::move(inc);
        } else {
            resp["incomplete_details"] = nullptr;
        }
        resp["model"] = st.model_id;
        resp["output"] = std::move(output_items);
        resp["usage"] = std::move(usage);
        if (stream) {
            if (conn_ok) {
                const char* done_type = resp_incomplete ? "response.incomplete" : "response.completed";
                Json::Object done_ev;
                done_ev["type"] = done_type;
                done_ev["response"] = std::move(resp);
                deferred_final_sse += "event: ";
                deferred_final_sse += done_type;
                deferred_final_sse += "\ndata: ";
                Json(std::move(done_ev)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";
                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
        } else {
            conn_ok = false;
        }
    } else {
        Json::Object usage;
        usage["prompt_tokens"] = static_cast<int64_t>(prompt_len_out);
        usage["completion_tokens"] = static_cast<int64_t>(gen_count_out);
        usage["total_tokens"] = static_cast<int64_t>(prompt_len_out + static_cast<size_t>(gen_count_out));
        if (is_chat || start_idx_out > 0) {
            Json::Object pd;
            pd["cached_tokens"] = static_cast<int64_t>(start_idx_out);
            usage["prompt_tokens_details"] = std::move(pd);
        }

        if (stream) {
            if (conn_ok) {
                if (!batch_stream_finish_emitted) {
                    Json::Object ch;
                    ch["index"] = 0;
                    if (is_chat) ch["delta"] = Json::Object{};
                    else ch["text"] = "";
                    ch["finish_reason"] = finish_reason_out;
                    Json::Array choices;
                    choices.push_back(Json(std::move(ch)));
                    Json::Object end_chunk;
                    end_chunk["id"] = req_id_out;
                    end_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    end_chunk["created"] = created_out;
                    end_chunk["model"] = st.model_id;
                    end_chunk["choices"] = std::move(choices);
                    deferred_final_sse += "data: ";
                    Json(std::move(end_chunk)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                }

                if (include_usage) {
                    Json::Object usage_chunk;
                    usage_chunk["id"] = req_id_out;
                    usage_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    usage_chunk["created"] = created_out;
                    usage_chunk["model"] = st.model_id;
                    usage_chunk["choices"] = Json::Array{};
                    usage_chunk["usage"] = std::move(usage);
                    deferred_final_sse += "data: ";
                    Json(std::move(usage_chunk)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                }
                deferred_final_sse += "data: [DONE]\n\n";
                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            auto make_oai_choice = [&](int idx, const std::string& fin, const std::string& content,
                                       const std::string& reasoning, const std::vector<ToolCall>& tools) {
                Json::Object ch;
                ch["index"] = idx;
                ch["finish_reason"] = fin;
                if (is_chat) {
                    Json::Object msg;
                    msg["role"] = "assistant";
                    msg["content"] = (content.empty() && !tools.empty()) ? Json(nullptr) : Json(content);
                    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
                    if (!tools.empty()) {
                        Json::Array tcs;
                        for (const auto& tc : tools) {
                            Json::Object fn;
                            fn["name"] = tc.name;
                            fn["arguments"] = tc.arguments_json;
                            Json::Object jtc;
                            jtc["id"] = tc.id;
                            jtc["type"] = "function";
                            jtc["function"] = std::move(fn);
                            tcs.push_back(Json(std::move(jtc)));
                        }
                        msg["tool_calls"] = std::move(tcs);
                    }
                    ch["message"] = std::move(msg);
                } else {
                    ch["text"] = content;
                }
                return Json(std::move(ch));
            };
            Json::Array choices;
            choices.push_back(make_oai_choice(0, finish_reason_out, full_content_out, full_reasoning_out, emitted_tools_out));
            for (size_t k = 0; k < extra_choices_out.size(); ++k) {
                const auto& ex = extra_choices_out[k];
                choices.push_back(make_oai_choice(static_cast<int>(k + 1), ex.finish_reason,
                                                  ex.full_content, ex.full_reasoning, ex.emitted_tools));
            }

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["object"] = is_chat ? "chat.completion" : "text_completion";
            resp["created"] = created_out;
            resp["model"] = st.model_id;
            resp["choices"] = std::move(choices);
            resp["usage"] = std::move(usage);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
        } else {
            conn_ok = false;
        }
    }
    return true;
}

// Idle HTTP/1.1 Keep-Alive connection pool handed back to the kqueue event loop so idle
// keep-alive peers hold zero worker threads while waiting for their next request.
struct IdleKeepAlivePool {
    struct Entry {
        int fd = -1;
        int req_count = 0;
        SteadyClock::time_point idle_since{};
    };
    int kq_fd = -1;
    std::mutex mtx;
    std::vector<Entry> pending_register;
    size_t tracked_count = 0;
    bool closing = false;

    bool park(int& fd, int req_count) {
#ifdef MOMETAL_USE_KQUEUE
        if (fd < 0 || kq_fd < 0) return false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (closing || tracked_count >= static_cast<size_t>(MAX_IDLE_KEEPALIVE_CONNS)) {
                return false;
            }
            pending_register.push_back(Entry{fd, req_count, SteadyClock::now()});
            ++tracked_count;
            fd = -1; // Ownership transferred to kqueue loop.
        }
        struct kevent ev{};
        EV_SET(&ev, 1, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        (void)kevent(kq_fd, &ev, 1, nullptr, 0, nullptr);
        return true;
#else
        (void)fd;
        (void)req_count;
        return false;
#endif
    }
};

void handle_connection(ServerState& st, int fd, bool allow_keep_alive = false,
                       IdleKeepAlivePool* idle_pool = nullptr, int initial_req_count = 0) {
    struct ConnGuard {
        ServerState& st;
        int& fd;
        ~ConnGuard() {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            st.active_conns.fetch_sub(1, std::memory_order_acq_rel);
        }
    } conn_guard{st, fd};

    std::string rx_carry;
    int req_count = initial_req_count;

    while (fd >= 0 && !g_shutdown_requested.load(std::memory_order_relaxed)) {
        std::string method, path, body, err_msg;
        int err_status = 0;
        bool client_keep_alive = false;
        bool clean_eof = false;
        RequestHeaders req_hdr;
        HttpBodyState body_st;

        auto is_anthropic_path = [](const std::string& p) -> bool {
            std::string_view sv(p);
            if (const size_t qm = sv.find('?'); qm != std::string_view::npos) sv = sv.substr(0, qm);
            return sv == "/v1/messages" ||
                   sv == "/v1/messages/count_tokens" ||
                   sv == "/v1/messages/prewarm";
        };

        auto send_read_err = [&](const std::string& cors_hdr = {}, bool is_anth = false) {
            if (err_status != 0) {
                const char* stxt = (err_status == 413) ? "Payload Too Large"
                                 : (err_status == 431) ? "Request Header Fields Too Large"
                                 : (err_status == 417) ? "Expectation Failed"
                                 : (err_status == 408) ? "Request Timeout"
                                 : (err_status == 503) ? "Service Unavailable"
                                 : "Bad Request";
                if (is_anth) {
                    const char* anth_type = (err_status == 503) ? "overloaded_error"
                                          : (err_status >= 500) ? "api_error"
                                          : "invalid_request_error";
                    send_json_response(fd, err_status, stxt,
                                       make_anthropic_error_json(err_msg, anth_type), cors_hdr);
                } else {
                    const char* oai_type = (err_status >= 500) ? "server_error" : "invalid_request_error";
                    send_json_response(fd, err_status, stxt,
                                       make_openai_error_json(err_msg, oai_type), cors_hdr);
                }
                drain_and_halfclose_on_error(fd);
            }
        };

        const int hdr_timeout_ms = (req_count > initial_req_count) ? 5000 : 15000;
        if (!read_http_headers(fd, rx_carry, method, path, req_hdr, body_st, err_status, err_msg,
                               client_keep_alive, hdr_timeout_ms, &clean_eof)) {
            if (!clean_eof) send_read_err({}, is_anthropic_path(path));
            return;
        }
        ++req_count;

        const bool is_anth_route = is_anthropic_path(path);

        // Refuse web pages and unauthenticated callers before reading any request body or sending 100 Continue.
        const std::string cors = allowed_cors_origin(st.cfg, req_hdr.origin);
        if (!is_allowed_host_header(st.cfg, req_hdr.host)) {
            const std::string msg =
                "Host header '" + req_hdr.host + "' is not allowed while the server listens on a loopback address";
            send_json_response(fd, 403, "Forbidden",
                               is_anth_route ? make_anthropic_error_json(msg, "permission_error")
                                             : make_openai_error_json(msg));
            drain_and_halfclose_on_error(fd);
            return;
        }
        if (!req_hdr.origin.empty() && cors.empty()) {
            const std::string msg =
                "Origin '" + req_hdr.origin + "' is not allowed; start the server with --cors-origin to allow it";
            send_json_response(fd, 403, "Forbidden",
                               is_anth_route ? make_anthropic_error_json(msg, "permission_error")
                                             : make_openai_error_json(msg));
            drain_and_halfclose_on_error(fd);
            return;
        }
        if (method != "OPTIONS" && !has_valid_api_key(st.cfg, req_hdr)) {
            send_json_response(fd, 401, "Unauthorized",
                               is_anth_route
                                   ? make_anthropic_error_json("missing or invalid API key", "authentication_error")
                                   : make_openai_error_json("missing or invalid API key", "authentication_error"),
                               cors);
            drain_and_halfclose_on_error(fd);
            return;
        }

        const bool can_keep_alive = allow_keep_alive && client_keep_alive &&
                                    (req_count < MAX_KEEPALIVE_REQUESTS) &&
                                    !g_shutdown_requested.load(std::memory_order_relaxed);

        auto finish_or_park_keepalive = [&](bool sent_ok, bool resp_ka) -> bool {
            if (!sent_ok || !resp_ka || g_shutdown_requested.load(std::memory_order_relaxed)) {
                return false; // close connection
            }
            if (!rx_carry.empty()) {
                return true; // pipelined bytes already buffered: serve next request immediately
            }
            if (idle_pool && idle_pool->park(fd, req_count)) {
                return false; // parked on kqueue; worker exits immediately
            }
            return true; // standalone keep-alive loop (e.g. serve_single_http_connection)
        };

        // Strip optional ?query string from route path
        std::string route = path;
        size_t qm = route.find('?');
        if (qm != std::string::npos) route.resize(qm);

        if (method == "OPTIONS") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            std::string resp = "HTTP/1.1 204 No Content\r\n";
            if (!cors.empty()) {
                // Allow the headers the client says it will send: SDKs add their own (x-stainless-*, anthropic-*).
                const std::string allow_hdrs = sanitize_cors_request_headers(req_hdr.cors_request_headers);
                resp += cors_header_lines(cors);
                resp += "Access-Control-Allow-Headers: " +
                        (allow_hdrs.empty() ? std::string("Content-Type, Authorization, X-API-Key")
                                            : allow_hdrs) + "\r\n";
                resp += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
                resp += "Access-Control-Max-Age: 600\r\n";
            }
            resp += "Content-Length: 0\r\n";
            resp += ka ? ("Connection: keep-alive\r\nKeep-Alive: timeout=" +
                          std::to_string(KEEPALIVE_IDLE_TIMEOUT_SEC) + ", max=" +
                          std::to_string(MAX_KEEPALIVE_REQUESTS) + "\r\n\r\n")
                       : "Connection: close\r\n\r\n";
            const bool ok = send_str(fd, resp);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        if (route == "/health" || route == "/v1/status") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            const bool ok = handle_health(st, fd, method, cors, ka);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        if (route == "/v1/models") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            const bool ok = handle_models(st, fd, method, cors, ka);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        const bool is_count_tokens = (method == "POST" && route == "/v1/messages/count_tokens");
        const bool is_prewarm = (method == "POST" && (route == "/v1/messages/prewarm" || route == "/v1/prewarm"));
        const bool is_audio_stt = (method == "POST" &&
                                   (route == "/v1/audio/transcriptions" || route == "/transcribe"));
        const bool is_gen = (method == "POST" &&
                             (route == "/v1/chat/completions" || route == "/v1/completions" ||
                              route == "/v1/messages" || route == "/v1/responses"));
        if (!is_count_tokens && !is_prewarm && !is_audio_stt && !is_gen) {
            send_json_response(fd, 404, "Not Found",
                               is_anth_route
                                   ? make_anthropic_error_json("not found", "not_found_error")
                                   : make_openai_error_json("not found", "invalid_request_error"),
                               cors);
            drain_and_halfclose_on_error(fd);
            return;
        }

        struct BodyBudgetGuard {
            std::atomic<size_t>& counter;
            size_t reserved = 0;
            void release() {
                if (reserved > 0) {
                    counter.fetch_sub(reserved, std::memory_order_acq_rel);
                    reserved = 0;
                }
            }
            ~BodyBudgetGuard() { release(); }
        } body_budget{st.inflight_body_bytes, 0};

        if (!read_http_body(fd, body_st, body, rx_carry, err_status, err_msg,
                            &st.inflight_body_bytes, ServerState::MAX_TOTAL_INFLIGHT_BODY_BYTES,
                            &body_budget.reserved)) {
            send_read_err(cors, is_anth_route);
            return;
        }

        if (is_count_tokens) {
            const bool ok = handle_count_tokens(st, fd, body, cors, can_keep_alive);
            body_budget.release();
            if (!finish_or_park_keepalive(ok, can_keep_alive)) return;
            continue;
        }

        if (is_audio_stt) {
            const bool ok = handle_audio_transcription(st, fd, req_hdr.content_type, body, cors, can_keep_alive);
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            if (!finish_or_park_keepalive(ok, can_keep_alive)) return;
            continue;
        }

        // Prewarm endpoints (Anthropic and OpenAI request schemas)
        if (is_prewarm) {
            bool prewarm_ok = true;
            handle_prewarm_request(st, fd, body, route == "/v1/messages/prewarm", client_keep_alive,
                                   cors, can_keep_alive, prewarm_ok);
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            if (!finish_or_park_keepalive(prewarm_ok, can_keep_alive)) return;
            continue;
        }

        const ApiMode api_mode = (route == "/v1/messages") ? ApiMode::ANTHROPIC_MESSAGES
                               : ((route == "/v1/responses") ? ApiMode::OPENAI_RESPONSES
                               : ((route == "/v1/chat/completions") ? ApiMode::OPENAI_CHAT
                                                                    : ApiMode::OPENAI_COMPLETION));
        GenerationRequest gen(st, fd, api_mode, client_keep_alive, can_keep_alive, cors);
        bool parsed_ok = false;
        bool use_batch = false;
        try {
            parsed_ok = gen.parse(body);
            body_budget.release();
            if (!parsed_ok) {
                // Validation 400 error was already sent; keep connection alive if negotiated.
                if (!finish_or_park_keepalive(true, can_keep_alive)) return;
                continue;
            }
            use_batch = (st.batch_scheduler != nullptr) &&
                        gen.pending_images.empty() &&
                        gen.pre_tokenized &&
                        gen.max_thinking_tokens < 0;
            const bool ran_ok = use_batch ? gen.run_batched() : gen.run_locked();
            if (!ran_ok || !gen.send_response()) return;
        } catch (const std::exception& ex) {
            body_budget.release();
            std::fprintf(stderr, "[mometal] GPU/inference fault on %s: %s\n",
                         route.c_str(), ex.what());
            if (!use_batch) {
                std::lock_guard<std::mutex> lk(st.infer_mtx);
                try { reset_model_state(st); } catch (...) {}
            }
            // Only send an HTTP 503 response if headers were not already written (never corrupt an open SSE stream).
            if (fd >= 0 && !gen.headers_sent) {
                const std::string err_body = gen.is_anthropic
                    ? make_anthropic_error_json(std::string("GPU inference fault: ") + ex.what(), "overloaded_error")
                    : make_openai_error_json(std::string("GPU inference fault: ") + ex.what(), "server_error");
                send_json_response(fd, 503, "Service Unavailable", err_body, cors);
                drain_and_halfclose_on_error(fd);
            }
            return;
        }

        const bool keep_after_gen = can_keep_alive && gen.conn_ok && !gen.stream && !gen.has_deferred_error;
        bool parked_or_closed = false;
        if (keep_after_gen) {
            if (rx_carry.empty() && idle_pool && idle_pool->park(fd, req_count)) {
                parked_or_closed = true;
            }
        } else {
            // Close the client socket before the optional disk checkpoint below.
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            parked_or_closed = true;
        }

        if (gen.want_disk_save && gen.conn_ok &&
            st.urgent_requests.load(std::memory_order_acquire) == 0 &&
            !g_shutdown_requested.load(std::memory_order_relaxed)) {
            std::unique_lock<std::mutex> dlk(st.infer_mtx, std::try_to_lock);
            if (dlk.owns_lock() &&
                st.urgent_requests.load(std::memory_order_acquire) == 0 &&
                !g_shutdown_requested.load(std::memory_order_relaxed)) {
                if (!gen.disk_save_tokens.empty()) {
                    // Batched requests run on slots 1..N; pull the just-saved RAM snapshot into kDefaultSeq
                    // and keep st.state_tokens/st.cached_position synced to what was actually restored.
                    if (static_cast<int>(gen.disk_save_tokens.size()) >= st.cfg.min_disk_cache_tokens) {
                        std::vector<int> probe = gen.disk_save_tokens;
                        probe.push_back(-1);
                        std::vector<int> restored;
                        const int got = st.model.restore_best_ram_snapshot(probe, restored, {});
                        if (got > 0 && restored.size() == static_cast<size_t>(got) && got == st.model.position()) {
                            st.state_tokens = std::move(restored);
                            st.state_image_hashes.clear();
                            st.cached_position.store(got, std::memory_order_relaxed);
                            if (static_cast<size_t>(got) == gen.disk_save_tokens.size()) {
                                try {
                                    st.disk_cache.save(st.model, st.state_tokens, st.state_image_hashes,
                                                       /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                                } catch (const std::exception& ex) {
                                    std::fprintf(stderr, "[mometal] disk cache save failed: %s\n", ex.what());
                                } catch (...) {}
                            }
                        } else if (got > 0 || static_cast<int>(st.state_tokens.size()) != st.model.position()) {
                            st.state_tokens.clear();
                            st.state_image_hashes.clear();
                            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
                        }
                    }
                } else if (static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens &&
                           static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                    try {
                        st.disk_cache.save(st.model, st.state_tokens, st.state_image_hashes,
                                           /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                    } catch (const std::exception& ex) {
                        std::fprintf(stderr, "[mometal] disk cache save failed: %s\n", ex.what());
                    } catch (...) {}
                }
            }
        }

        if (parked_or_closed) return;
    }
}

void validate_cors_origin_config(const std::string& cors_origin) {
    for (unsigned char c : cors_origin) {
        if (c == '\r' || c == '\n' || c == '\0') {
            throw std::runtime_error("cors_origin must not contain CR, LF, or NUL characters");
        }
    }
}

} // namespace

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg) {
    validate_cors_origin_config(cfg.cors_origin);
    if (cfg.port < 0 || cfg.port > 65535) {
        throw std::runtime_error("Invalid port: " + std::to_string(cfg.port));
    }
    // Ledger Defect #28 (NORTH_STAR.md 4.9): refuse an unauthenticated non-loopback bind.
    if (cfg.api_key.empty() && !is_loopback_bind_host(cfg.host)) {
        throw std::runtime_error(
            "Refusing to bind non-loopback address '" + cfg.host +
            "' without --api-key (or $MOMETAL_API_KEY)");
    }
    signal(SIGPIPE, SIG_IGN);
    g_shutdown_requested.store(false, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART, so kevent()/poll() returns on SIGINT/SIGTERM
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    std::string bind_host_str = cfg.host;
    if (bind_host_str.size() >= 2 && bind_host_str.front() == '[' && bind_host_str.back() == ']') {
        bind_host_str = bind_host_str.substr(1, bind_host_str.size() - 2);
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const std::string port_str = std::to_string(cfg.port);
    addrinfo* res = nullptr;
    int gai_rc = getaddrinfo(bind_host_str.empty() ? nullptr : bind_host_str.c_str(),
                             port_str.c_str(), &hints, &res);
    if (gai_rc != 0 || res == nullptr) {
        throw std::runtime_error("Invalid host '" + cfg.host + "': " + gai_strerror(gai_rc));
    }
    struct AddrInfoGuard {
        addrinfo* p = nullptr;
        ~AddrInfoGuard() { if (p != nullptr) freeaddrinfo(p); }
    } ai_guard{res};

    int srv = -1;
    int last_err = 0;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int s = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s < 0) {
            last_err = errno;
            continue;
        }
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (fcntl(s, F_SETFD, FD_CLOEXEC) != 0) {
            // Best effort
        }
        int fl = fcntl(s, F_GETFL, 0);
        if (fl >= 0) fcntl(s, F_SETFL, fl | O_NONBLOCK);
        if (bind(s, rp->ai_addr, rp->ai_addrlen) == 0) {
            srv = s;
            break;
        }
        last_err = errno;
        close(s);
    }
    if (srv < 0) {
        throw std::runtime_error("bind() failed on " + cfg.host + ":" + port_str +
                                 " (" + std::strerror(last_err) + ")");
    }
    struct SrvFdGuard {
        int& fd;
        ~SrvFdGuard() { if (fd >= 0) { close(fd); fd = -1; } }
    } srv_guard{srv};

    if (listen(srv, 64) < 0) {
        throw std::runtime_error("listen() failed (" + std::string(std::strerror(errno)) + ")");
    }
    int bound_port = cfg.port;
    {
        sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        if (getsockname(srv, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
            if (ss.ss_family == AF_INET) {
                bound_port = ntohs(reinterpret_cast<const sockaddr_in*>(&ss)->sin_port);
            } else if (ss.ss_family == AF_INET6) {
                bound_port = ntohs(reinterpret_cast<const sockaddr_in6*>(&ss)->sin6_port);
            }
        }
    }

    // One token at startup, so the mmapped weights are paged in before the first request.
    {
        auto tw0 = std::chrono::steady_clock::now();
        const int warm_tok = (model.info().vocab_size > 100) ? 100 : 0;
        model.forward_greedy(warm_tok);
        model.reset();
        double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr, "[mometal] GPU warmup complete in %.1f ms\n", w_ms);
    }

    std::string model_id = cfg.model_id.empty() ? model.info().model_dir : cfg.model_id;
    const bool is_ipv6_lit = (bind_host_str.find(':') != std::string::npos);
    std::fprintf(stderr, "[mometal] Serving %s (%s) on http://%s%s%s:%d\n",
                 model_id.c_str(), model.info().arch.c_str(),
                 is_ipv6_lit ? "[" : "", bind_host_str.c_str(), is_ipv6_lit ? "]" : "", bound_port);
    if (cfg.stt != nullptr) {
        std::fprintf(stderr, "[mometal] STT ready: %s (%s, %.1f MiB) -> POST /v1/audio/transcriptions\n",
                     cfg.stt->model_id().c_str(), cfg.stt->arch().c_str(),
                     static_cast<double>(cfg.stt->weight_bytes()) / (1024.0 * 1024.0));
    }

    struct WorkerGate {
        std::mutex mtx;
        std::condition_variable cv;
        int live_threads = 0;
    };
    auto worker_gate = std::make_shared<WorkerGate>();
    auto st = std::make_shared<ServerState>(model, tok, cfg, model_id);
    if (model.supports_batched_decode()) {
        st->batch_scheduler = std::make_unique<BatchScheduler>(
            model, &st->infer_mtx, &st->urgent_requests, &st->last_req_end_ns);
        st->batch_scheduler->start();
        std::fprintf(stderr, "[mometal] Continuous batching enabled (max_batch=%d, COW prefix sharing)\n",
                     model.max_batch_seqs());
    }
    auto idle_pool = std::make_shared<IdleKeepAlivePool>();
    if (st->disk_cache.enabled()) {
        std::fprintf(stderr, "[mometal] Disk prefix cache enabled: %s (min %d tokens)\n",
                     cfg.cache_dir.c_str(), cfg.min_disk_cache_tokens);
    }

    int kq = -1;
#ifdef MOMETAL_USE_KQUEUE
    kq = kqueue();
    if (kq >= 0) {
        fcntl(kq, F_SETFD, FD_CLOEXEC);
        struct kevent init_evs[2]{};
        EV_SET(&init_evs[0], static_cast<uintptr_t>(srv), EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        EV_SET(&init_evs[1], 1, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (kevent(kq, init_evs, 2, nullptr, 0, nullptr) != 0) {
            close(kq);
            kq = -1;
        }
    }
    idle_pool->kq_fd = kq;
#endif
    std::unordered_map<int, IdleKeepAlivePool::Entry> idle_map;

    struct KeepWarmControl {
        std::mutex mtx;
        std::condition_variable cv;
        bool stop = false;
    };
    auto kw_ctrl = std::make_shared<KeepWarmControl>();
    std::thread keep_warm_thread;

    int vision_srv_fd = -1;
    std::string vision_sock_bound;
    std::thread vision_sock_thread;
    if (!cfg.vision_sock_path.empty()) {
        sockaddr_un sun{};
        if (cfg.vision_sock_path.size() >= sizeof(sun.sun_path)) {
            throw std::runtime_error("Vision socket path too long: " + cfg.vision_sock_path);
        }
        vision_srv_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (vision_srv_fd < 0) {
            throw std::runtime_error("Failed to create AF_UNIX vision socket");
        }
        fcntl(vision_srv_fd, F_SETFD, FD_CLOEXEC);
        ::unlink(cfg.vision_sock_path.c_str());
        sun.sun_family = AF_UNIX;
        std::memcpy(sun.sun_path, cfg.vision_sock_path.c_str(), cfg.vision_sock_path.size() + 1);
        if (bind(vision_srv_fd, reinterpret_cast<sockaddr*>(&sun), sizeof(sun)) != 0 ||
            listen(vision_srv_fd, 16) != 0) {
            int e = errno;
            close(vision_srv_fd);
            vision_srv_fd = -1;
            throw std::runtime_error("Failed to bind/listen vision socket '" + cfg.vision_sock_path +
                                     "': " + std::strerror(e));
        }
        ::chmod(cfg.vision_sock_path.c_str(), 0600);
        vision_sock_bound = cfg.vision_sock_path;
        if (model.has_vision()) {
            try {
                model.warmup_vision();
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[mometal] Vision eager warmup failed (%s); will retry lazily.\n", ex.what());
            }
        }
        std::fprintf(stderr, "[mometal] Vision ingest socket listening on unix://%s (0600, IOSurface + T=2 raw)\n",
                     vision_sock_bound.c_str());
    }

    // Joins the keep-warm and vision-socket threads, closes idle keep-alive sockets, and waits for every worker before
    // `model` and `tok` go out of scope, also when an exception unwinds out of the accept loop.
    struct ServerShutdownGuard {
        int& srv_fd;
        int& kq_fd;
        int& vis_fd;
        std::string& vis_path;
        std::thread& vis_thr;
        std::shared_ptr<IdleKeepAlivePool>& pool;
        std::unordered_map<int, IdleKeepAlivePool::Entry>& imap;
        std::shared_ptr<WorkerGate>& gate;
        std::shared_ptr<KeepWarmControl>& kw;
        std::thread& kw_thr;
        std::shared_ptr<ServerState>& state;
        Model& model_ref;
        bool completed = false;
        void teardown() {
            g_shutdown_requested.store(true, std::memory_order_relaxed);
            if (srv_fd >= 0) { close(srv_fd); srv_fd = -1; }
            if (vis_fd >= 0) { close(vis_fd); vis_fd = -1; }
            if (vis_thr.joinable()) vis_thr.join();
            if (!vis_path.empty()) {
                ::unlink(vis_path.c_str());
                vis_path.clear();
            }
            {
                std::lock_guard<std::mutex> lk(kw->mtx);
                kw->stop = true;
            }
            kw->cv.notify_all();
            if (kw_thr.joinable()) kw_thr.join();
            {
                std::lock_guard<std::mutex> lk(pool->mtx);
                pool->closing = true;
                for (auto& e : pool->pending_register) {
                    if (e.fd >= 0) close(e.fd);
                }
                pool->pending_register.clear();
                pool->tracked_count = 0;
            }
            for (auto& kv : imap) {
                if (kv.first >= 0) close(kv.first);
            }
            imap.clear();
            if (state && state->batch_scheduler) {
                state->batch_scheduler->stop();
            }
            {
                std::unique_lock<std::mutex> lk(gate->mtx);
                gate->cv.wait(lk, [&]() { return gate->live_threads == 0; });
            }
            if (kq_fd >= 0) { close(kq_fd); kq_fd = -1; }
            state.reset();
            try { model_ref.wait_pending_save(); } catch (...) {}
        }
        ~ServerShutdownGuard() {
            if (!completed) teardown();
        }
    } shutdown_guard{srv, kq, vision_srv_fd, vision_sock_bound, vision_sock_thread,
                     idle_pool, idle_map, worker_gate, kw_ctrl, keep_warm_thread, st, model};

    if (vision_srv_fd >= 0) {
        vision_sock_thread = std::thread([st, &vision_srv_fd]() {
            while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
                const int lfd = vision_srv_fd;
                if (lfd < 0) break;
                pollfd pfd{lfd, POLLIN, 0};
                int pr = poll(&pfd, 1, 200);
                if (pr <= 0) continue;
                int cfd = accept(lfd, nullptr, nullptr);
                if (cfd < 0) continue;
                fcntl(cfd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
                int nosig = 1;
                setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
                handle_vision_sock_client(*st, cfd);
            }
        });
    }

    // Keep-warm pings run on their own thread, so the event loop does not wait on Metal or the ANE.
    if (cfg.enable_keep_warm) {
        keep_warm_thread = std::thread([st, kw_ctrl]() {
            int64_t last_keep_warm_ns = std::chrono::steady_clock::now().time_since_epoch().count();
            std::unique_lock<std::mutex> kw_lk(kw_ctrl->mtx);
            while (!kw_ctrl->stop && !g_shutdown_requested.load(std::memory_order_relaxed)) {
                const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t idle_ms = std::max<int64_t>(0, (now_ns - end_ns) / 1000000ll);
                // The thread wakes every 200 ms for 60 s after the last request ended, then every 1 s. keep_warm()
                // runs at most every 750 ms in those 60 s, then every 15 s, and not at all after 15 minutes idle.
                const int sleep_ms = (idle_ms < 60000ll) ? 200 : 1000;
                kw_ctrl->cv.wait_for(kw_lk, std::chrono::milliseconds(sleep_ms), [&]() {
                    return kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed);
                });
                if (kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed)) break;
                if (st->urgent_requests.load(std::memory_order_acquire) > 0) continue;

                const int64_t wake_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t wake_end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t wake_idle_ms = (wake_ns - wake_end_ns) / 1000000ll;
                if (wake_idle_ms >= 0 && wake_idle_ms < 900000ll) {
                    const int64_t kw_period_ms = (wake_idle_ms < 60000ll) ? 750ll : 15000ll;
                    const int64_t since_kw_ms = (wake_ns - last_keep_warm_ns) / 1000000ll;
                    if (since_kw_ms >= kw_period_ms && wake_idle_ms >= kw_period_ms) {
                        kw_lk.unlock();
                        {
                            std::unique_lock<std::mutex> lk(st->infer_mtx, std::try_to_lock);
                            if (lk.owns_lock() &&
                                !g_shutdown_requested.load(std::memory_order_relaxed) &&
                                st->urgent_requests.load(std::memory_order_acquire) == 0) {
                                last_keep_warm_ns = wake_ns;
                                try {
                                    st->model.keep_warm();
                                } catch (const std::exception& ex) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed: %s\n", ex.what());
                                } catch (...) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed with unknown error\n");
                                }
                            }
                        }
                        kw_lk.lock();
                    }
                }
            }
        });
    }

    auto dispatch_worker = [&](int fd, int prev_reqs) {
        // Over the connection limit: reply 503 with a 200 ms send timeout, so the event loop is not held up.
        if (st->active_conns.fetch_add(1, std::memory_order_acq_rel) >= MAX_ACTIVE_CONNS) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            send_json_response(fd, 503, "Service Unavailable",
                               make_openai_error_json("too many active connections", "server_error"),
                               {}, /*head_only=*/false, /*timeout_ms=*/200);
            close(fd);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            ++worker_gate->live_threads;
        }
        try {
            IdleKeepAlivePool* pool_ptr = (kq >= 0) ? idle_pool.get() : nullptr;
            std::thread([st, worker_gate, idle_pool, pool_ptr, fd, prev_reqs]() mutable {
                struct WorkerExitGuard {
                    std::shared_ptr<ServerState>& state;
                    std::shared_ptr<WorkerGate>& gate;
                    ~WorkerExitGuard() {
                        // Release ServerState before signaling exit, so run_http_server does not return
                        // while a detached thread still holds a reference to model, tok or disk_cache.
                        state.reset();
                        std::lock_guard<std::mutex> lk(gate->mtx);
                        if (--gate->live_threads == 0) {
                            gate->cv.notify_all();
                        }
                    }
                } exit_guard{st, worker_gate};

                try {
                    handle_connection(*st, fd, /*allow_keep_alive=*/true, pool_ptr, prev_reqs);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[mometal] Unhandled connection exception: %s\n", ex.what());
                } catch (...) {
                    std::fprintf(stderr, "[mometal] Unhandled unknown connection exception\n");
                }
            }).detach();
        } catch (...) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            close(fd);
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            if (--worker_gate->live_threads == 0) {
                worker_gate->cv.notify_all();
            }
        }
    };

    auto accept_ready_clients = [&]() {
        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            sockaddr_storage cli{};
            socklen_t cli_len = sizeof(cli);
            int fd = accept(srv, reinterpret_cast<sockaddr*>(&cli), &cli_len);
            if (fd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
                if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                break;
            }
            fcntl(fd, F_SETFD, FD_CLOEXEC);
            int nodelay = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            timeval rtv{15, 0};
            timeval stv{30, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            dispatch_worker(fd, /*prev_reqs=*/0);
        }
    };

#ifdef MOMETAL_USE_KQUEUE
    if (kq >= 0) {
        constexpr int kMaxEvents = 64;
        struct kevent events[kMaxEvents];
        const struct timespec ts{0, 250000000L}; // 250 ms tick for idle keep-alive sweeps & shutdown checks

        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            // Register any keep-alive sockets newly parked by workers.
            {
                std::vector<IdleKeepAlivePool::Entry> to_add;
                {
                    std::lock_guard<std::mutex> lk(idle_pool->mtx);
                    to_add.swap(idle_pool->pending_register);
                }
                for (const auto& entry : to_add) {
                    struct kevent reg{};
                    EV_SET(&reg, static_cast<uintptr_t>(entry.fd), EVFILT_READ,
                           EV_ADD | EV_ENABLE | EV_ONESHOT, 0, 0, nullptr);
                    if (kevent(kq, &reg, 1, nullptr, 0, nullptr) == 0) {
                        idle_map[entry.fd] = entry;
                    } else {
                        close(entry.fd);
                        std::lock_guard<std::mutex> lk(idle_pool->mtx);
                        if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                    }
                }
            }

            // Expire idle keep-alive sockets older than KEEPALIVE_IDLE_TIMEOUT_SEC.
            if (!idle_map.empty()) {
                const auto now = SteadyClock::now();
                for (auto it = idle_map.begin(); it != idle_map.end(); ) {
                    if (now - it->second.idle_since >= std::chrono::seconds(KEEPALIVE_IDLE_TIMEOUT_SEC)) {
                        const int exp_fd = it->first;
                        struct kevent del{};
                        EV_SET(&del, static_cast<uintptr_t>(exp_fd), EVFILT_READ, EV_DELETE, 0, 0, nullptr);
                        (void)kevent(kq, &del, 1, nullptr, 0, nullptr);
                        close(exp_fd);
                        it = idle_map.erase(it);
                        std::lock_guard<std::mutex> lk(idle_pool->mtx);
                        if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                    } else {
                        ++it;
                    }
                }
            }

            const int nev = kevent(kq, nullptr, 0, events, kMaxEvents, &ts);
            if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
            if (cfg.parent_pid > 1 && ((::kill(static_cast<pid_t>(cfg.parent_pid), 0) != 0 && errno == ESRCH) ||
                                       ::getppid() == 1)) {
                g_shutdown_requested.store(true, std::memory_order_relaxed);
                break;
            }
            if (nev <= 0) continue;

            for (int i = 0; i < nev; ++i) {
                const struct kevent& ev = events[i];
                if (ev.filter == EVFILT_USER) continue;
                const int ev_fd = static_cast<int>(ev.ident);
                if (ev_fd == srv) {
                    accept_ready_clients();
                    continue;
                }
                auto it = idle_map.find(ev_fd);
                if (it == idle_map.end()) continue;
                const int prev_reqs = it->second.req_count;
                idle_map.erase(it);
                {
                    std::lock_guard<std::mutex> lk(idle_pool->mtx);
                    if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                }
                if ((ev.flags & EV_EOF) && ev.data == 0) {
                    close(ev_fd);
                } else {
                    dispatch_worker(ev_fd, prev_reqs);
                }
            }
        }
    } else
#endif
    {
        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            pollfd pfd{};
            pfd.fd = srv;
            pfd.events = POLLIN;
            int pr = poll(&pfd, 1, 250);
            if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
            if (cfg.parent_pid > 1 && ((::kill(static_cast<pid_t>(cfg.parent_pid), 0) != 0 && errno == ESRCH) ||
                                       ::getppid() == 1)) {
                g_shutdown_requested.store(true, std::memory_order_relaxed);
                break;
            }
            if (pr <= 0) continue;
            accept_ready_clients();
        }
    }

    int pending = st->active_conns.load(std::memory_order_acquire);
    std::fprintf(stderr, "\n[mometal] Shutting down gracefully (%d active connection(s))...\n", pending);
    shutdown_guard.teardown();
    shutdown_guard.completed = true;
    std::fprintf(stderr, "[mometal] Shutdown complete.\n");
}

void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg,
                                  int client_fd, bool allow_keep_alive) {
    if (client_fd < 0) return;
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) close(fd); }
    } fd_guard{client_fd};
    validate_cors_origin_config(cfg.cors_origin);
#ifdef SO_NOSIGPIPE
    int nosig = 1;
    setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
    std::string model_id = cfg.model_id.empty() ? "mometal" : cfg.model_id;
    ServerState st(model, tok, cfg, model_id);
    if (model.supports_batched_decode()) {
        st.batch_scheduler = std::make_unique<BatchScheduler>(
            model, &st.infer_mtx, &st.urgent_requests, &st.last_req_end_ns);
        st.batch_scheduler->start();
    }
    st.active_conns.fetch_add(1, std::memory_order_acq_rel);
    fd_guard.fd = -1; // handle_connection's ConnGuard owns client_fd from here on
    handle_connection(st, client_fd, allow_keep_alive, /*idle_pool=*/nullptr, /*initial_req_count=*/0);
    if (st.batch_scheduler) st.batch_scheduler->stop();
    model.wait_pending_save();
}

} // namespace mi
