#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include "tile_cache.hpp"
#include "options.hpp"
#include "json.hpp"
#include "memory_governor.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

constexpr char     kTileCacheMagic[16] = {'M','O','M','E','T','A','L','_','T','I','L','E','Q','4','V','1'};
constexpr uint64_t kTileCacheVersion   = 2ull;
constexpr uint64_t kMaxHeaderBytes     = 100ull * 1024ull * 1024ull;
constexpr uint64_t kTileFlagLossyRequant = 1ull;
constexpr uint32_t kPsbMinExpBase      = 1u;
constexpr uint32_t kPsbMaxExpBase      = 223u;
constexpr uint32_t kPsbMaxScaleExp     = kPsbMaxExpBase + 7u; // 230: guarantees s_exp + 24 <= 254 for sub24 MMA

struct alignas(8) TileCacheHeader {
    char     magic[16];
    uint64_t version;
    uint64_t fp_lo;
    uint64_t fp_hi;
    uint32_t num_entries;
    uint32_t data_start_off;
    uint64_t total_file_bytes;
    uint64_t reserved;
};
static_assert(sizeof(TileCacheHeader) == 64, "TileCacheHeader must be 64 bytes");

struct alignas(8) TileEntryRecord {
    uint64_t data_offset;
    uint64_t data_nbytes;
    uint32_t N;
    uint32_t K;
    uint32_t kind;
    uint16_t exp_base0; // BF16 exponent base for TILE272 / TILE544 matrix 0 (0 for TILE288/TILE576)
    uint16_t exp_base1; // BF16 exponent base for TILE544 matrix 1 (0 otherwise)
};
static_assert(sizeof(TileEntryRecord) == 32, "TileEntryRecord must be 32 bytes");

struct ViewMetaKey {
    uintptr_t buf = 0;
    size_t offset = 0;
    bool operator==(const ViewMetaKey& o) const noexcept { return buf == o.buf && offset == o.offset; }
};

struct ViewMetaKeyHash {
    size_t operator()(const ViewMetaKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.buf) ^ (static_cast<uint64_t>(k.offset) * 0x9e3779b97f4a7c15ull);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct ViewMetaEntry {
    size_t nbytes = 0;
    TileMeta meta{};
};

struct ViewMetaRegistry {
    std::shared_mutex mtx;
    std::unordered_map<ViewMetaKey, ViewMetaEntry, ViewMetaKeyHash> map;
};

ViewMetaRegistry& view_meta_registry() {
    static auto* reg = new ViewMetaRegistry();
    return *reg;
}

inline float bf16_bits_to_f32_local(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bool is_pair_kind(TileKind k) noexcept {
    return k == TileKind::TILE576 || k == TileKind::TILE544;
}

inline bool is_packed_kind(TileKind k) noexcept {
    return k == TileKind::TILE272 || k == TileKind::TILE544;
}

inline bool is_valid_tile_kind(uint32_t k) noexcept {
    return k == static_cast<uint32_t>(TileKind::TILE288) ||
           k == static_cast<uint32_t>(TileKind::TILE576) ||
           k == static_cast<uint32_t>(TileKind::TILE272) ||
           k == static_cast<uint32_t>(TileKind::TILE544);
}

bool is_valid_group_perm(const TileSpec& sp) noexcept {
    if (sp.group_perm.empty()) return true;
    if (is_pair_kind(sp.kind)) {
        if ((sp.N & 63u) != 0u) return false;
        const uint32_t n_grp = sp.N >> 6u;
        if (sp.group_perm.size() != n_grp) return false;
        for (uint32_t idx : sp.group_perm) {
            if (idx >= n_grp) return false;
        }
        return true;
    }
    if ((sp.K & 63u) != 0u) return false;
    const uint32_t k_grp = sp.K >> 6u;
    if (sp.group_perm.size() != k_grp) return false;
    for (uint32_t idx : sp.group_perm) {
        if (idx >= k_grp) return false;
    }
    return true;
}

bool flock_retry(int fd, int op) noexcept {
    while (flock(fd, op) != 0) {
        if (errno == EINTR) continue;
        return false;
    }
    return true;
}

bool spec_allows_packed_upgrade(const TileSpec& sp, bool allow_packed_sb) noexcept {
    if (is_packed_kind(sp.kind)) return true;
    if (!allow_packed_sb) return false;
    // "lm_head" is dispatched directly via model-specific head_t288 kernels unless explicitly requested as TILE272.
    if (sp.key == "lm_head") return false;
    // LinearExec Tile272/Tile544 kernels are specialized for N % 64 == 0 (single linear) and N % 32 == 0 (paired SwiGLU).
    // Permuting G64 groups (sp.group_perm, used by Qwen3.8 ANE-split) preserves every group's (S, B) bit-exactness.
    if (sp.kind == TileKind::TILE288 && (sp.N % 64u) != 0u) return false;
    if (sp.kind == TileKind::TILE576 && (sp.N % 32u) != 0u) return false;
    return true;
}

bool try_encode_psb_direct(uint16_t s_raw, uint16_t b_raw, uint32_t exp_base, uint16_t& out_p) noexcept {
    if (exp_base < kPsbMinExpBase || exp_base > kPsbMaxExpBase) return false;
    const uint32_t s_exp = (static_cast<uint32_t>(s_raw) >> 7u) & 0xFFu;
    const uint32_t b_exp = (static_cast<uint32_t>(b_raw) >> 7u) & 0xFFu;
    if (s_exp < kPsbMinExpBase || s_exp > kPsbMaxScaleExp) return false;
    if (b_exp < 1u || b_exp > 254u) return false;
    if (s_exp < exp_base || (s_exp - exp_base) > 7u) return false;
    // B = -k * S with k >= 6 strictly requires opposite signs.
    if (((s_raw ^ b_raw) & 0x8000u) == 0u) return false;

    const float S = bf16_bits_to_f32_local(s_raw);
    const float B = bf16_bits_to_f32_local(b_raw);
    const float ratio = -B / S;
    if (!std::isfinite(ratio) || ratio < 4.5f || ratio > 17.5f) return false;
    const int k_est = static_cast<int>(std::lround(ratio));

    const uint32_t base_hi = (static_cast<uint32_t>(s_raw) & 0x8000u) |
                             ((s_exp - exp_base) << 12u) |
                             ((static_cast<uint32_t>(s_raw) & 0x7Fu) << 5u);
    const int ks[3] = {k_est, k_est - 1, k_est + 1};
    for (int k : ks) {
        if (k < 6 || k > 16) continue;
        // Probe ulp_delta == 0 (r3 == 1): c5 = (k - 6)*3 + 1 <= 31 for all k in [6..16].
        const uint32_t c5_zero = static_cast<uint32_t>((k - 6) * 3 + 1);
        uint16_t dec_s0 = 0u, dec_b0 = 0u;
        TileQ4Cache::unpack_psb_bits(static_cast<uint16_t>(base_hi | c5_zero), exp_base, dec_s0, dec_b0);
        const int32_t diff = static_cast<int32_t>(b_raw) - static_cast<int32_t>(dec_b0);
        if (diff < -1 || diff > 1) continue;
        const uint32_t c5 = static_cast<uint32_t>((k - 6) * 3 + (diff + 1));
        if (c5 > 31u) continue;
        const uint16_t cand = static_cast<uint16_t>(base_hi | c5);
        uint16_t dec_s = 0u, dec_b = 0u;
        TileQ4Cache::unpack_psb_bits(cand, exp_base, dec_s, dec_b);
        if (dec_s == s_raw && dec_b == b_raw) {
            out_p = cand;
            return true;
        }
    }
    return false;
}

const uint8_t* convert_sb_to_bf16(const uint8_t* raw, DType dt, size_t n_elems,
                                  std::vector<uint16_t>& tmp) {
    if (dt == DType::BF16) return raw;
    tmp.resize(n_elems);
    if (dt == DType::F16) {
        for (size_t i = 0; i < n_elems; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, raw + i * sizeof(uint16_t), sizeof(uint16_t));
            tmp[i] = f32_to_bf16_bits(fp16_bits_to_f32(h));
        }
    } else {
        for (size_t i = 0; i < n_elems; ++i) {
            float f = 0.0f;
            std::memcpy(&f, raw + i * sizeof(float), sizeof(float));
            tmp[i] = f32_to_bf16_bits(f);
        }
    }
    return reinterpret_cast<const uint8_t*>(tmp.data());
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) { if (fd >= 0) close(fd); fd = f; }
    int release() noexcept { int f = fd; fd = -1; return f; }
};

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>& abort_flag;
    bool abort_on_exit = true;

    ~ThreadJoinGuard() {
        if (abort_on_exit) {
            abort_flag.store(true, std::memory_order_release);
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

std::atomic<uint64_t> g_tile_tmp_seq{0};

struct LaneLut {
    uint8_t fm[32];
    uint8_t b[32];
    LaneLut() {
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint32_t qid = lane >> 2u;
            fm[lane] = static_cast<uint8_t>((qid & 4u) + ((lane >> 1u) & 3u));
            const uint32_t fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
            b[lane] = static_cast<uint8_t>(fn >> 1u);
        }
    }
};

const LaneLut& lane_lut() {
    static const LaneLut kLut;
    return kLut;
}

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

std::string resolve_cache_dir() {
    if (auto env = options::get_string(options::OptionId::TileCacheDir)) {
        return *env;
    }
    auto home = options::get_string(options::OptionId::Home);
    if (!home.has_value()) return "";
    return *home + "/.cache/mometal";
}

std::vector<std::string> list_model_shards(const std::string& model_dir) {
    std::vector<std::string> files;
    std::string index_path = model_dir + "/model.safetensors.index.json";
    std::error_code ec;
    if (fs::is_regular_file(index_path, ec) && !ec) {
        fs::path base_canon = fs::weakly_canonical(fs::path(model_dir), ec);
        if (!ec) {
            Json idx = parse_json(read_file_to_string(index_path));
            if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                std::set<std::string> uniq;
                for (const auto& [k, v] : idx["weight_map"].as_object()) {
                    (void)k;
                    if (!v.is_string()) continue;
                    const std::string rel = v.as_string();
                    fs::path rel_p(rel);
                    if (rel.empty() || rel_p.is_absolute()) continue;
                    bool has_dotdot = false;
                    for (const auto& part : rel_p) {
                        if (part == "..") {
                            has_dotdot = true;
                            break;
                        }
                    }
                    if (has_dotdot) continue;
                    uniq.insert(rel);
                }
                for (const auto& rel : uniq) {
                    fs::path cand = (base_canon / fs::path(rel)).lexically_normal();
                    fs::path rel_check = cand.lexically_relative(base_canon);
                    if (rel_check.empty() || rel_check == "." || *rel_check.begin() == ".." ||
                        cand.filename().empty() || cand.filename() == ".") {
                        continue;
                    }
                    std::error_code pec;
                    fs::path parent_canon = fs::weakly_canonical(cand.parent_path(), pec);
                    if (pec) continue;
                    fs::path parent_rel = parent_canon.lexically_relative(base_canon);
                    if (parent_rel.empty() || *parent_rel.begin() == "..") continue;
                    fs::path safe_full = parent_canon / cand.filename();
                    std::error_code fec;
                    if (fs::is_regular_file(safe_full, fec) && !fec) {
                        files.push_back(safe_full.string());
                    }
                }
            }
        }
    }
    if (files.empty()) {
        std::error_code dec;
        for (const auto& entry : fs::directory_iterator(model_dir, dec)) {
            if (dec) break;
            std::error_code fec;
            if (!entry.is_regular_file(fec) || fec) continue;
            const std::string name = entry.path().filename().string();
            if (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0 &&
                name.find("mtp") == std::string::npos) {
                files.push_back(entry.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    }
    return files;
}

struct ShardFingerprint {
    std::string path;
    std::string basename;
    uint64_t size = 0;
    int64_t  mtime_sec = 0;
    int64_t  mtime_nsec = 0;
    uint64_t ino = 0;
};

void compute_fingerprint(const std::vector<ShardFingerprint>& shards,
                         const std::vector<TileSpec>& specs,
                         uint64_t& fp_lo, uint64_t& fp_hi, std::string& hex16,
                         const char* source_tag = nullptr,
                         bool allow_packed_sb = true) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto feed = [&](const void* p, size_t n) {
        if (n > 0) CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(n));
    };
    auto feed_str = [&](const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        feed(&len, sizeof(len));
        feed(s.data(), s.size());
    };

    feed(kTileCacheMagic, sizeof(kTileCacheMagic));
    feed(&kTileCacheVersion, sizeof(kTileCacheVersion));
    // M1 LANE contract: include layout id, exact repack LUT bytes, and linear shader hash in the tile-cache key.
    feed_str("apple_sg8x8_v1");
    feed(lane_lut().fm, sizeof(lane_lut().fm));
    feed(lane_lut().b, sizeof(lane_lut().b));
    feed_str(MetalContext::embedded_linear_shader_hash());
    if (!allow_packed_sb) {
        feed_str("no_psb");
    }
    if (source_tag != nullptr && source_tag[0] != '\0') {
        feed_str(std::string(source_tag));
    }
    const uint32_t n_sh = static_cast<uint32_t>(shards.size());
    feed(&n_sh, sizeof(n_sh));
    for (const auto& s : shards) {
        feed_str(s.basename);
        feed(&s.size, sizeof(s.size));
        feed(&s.mtime_sec, sizeof(s.mtime_sec));
        feed(&s.mtime_nsec, sizeof(s.mtime_nsec));
        feed(&s.ino, sizeof(s.ino));
    }
    const uint32_t n_sp = static_cast<uint32_t>(specs.size());
    feed(&n_sp, sizeof(n_sp));
    for (const auto& sp : specs) {
        feed_str(sp.key);
        feed_str(sp.src_prefix0);
        feed_str(sp.src_prefix1);
        feed(&sp.N, sizeof(sp.N));
        feed(&sp.K, sizeof(sp.K));
        const uint32_t kd = static_cast<uint32_t>(sp.kind);
        feed(&kd, sizeof(kd));
        if (!sp.group_perm.empty()) {
            const uint32_t pn = static_cast<uint32_t>(sp.group_perm.size());
            if (allow_packed_sb) feed("gperm2_psb", 10);
            else                 feed("gperm1", 6);
            feed(&pn, sizeof(pn));
            feed(sp.group_perm.data(), sp.group_perm.size() * sizeof(uint32_t));
        }
    }

    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    std::memcpy(&fp_lo, digest + 0, 8);
    std::memcpy(&fp_hi, digest + 8, 8);
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%02x%02x%02x%02x%02x%02x%02x%02x",
                  digest[0], digest[1], digest[2], digest[3],
                  digest[4], digest[5], digest[6], digest[7]);
    hex16.assign(buf, 16);
}

struct RawTensorLoc {
    size_t shard_idx = 0;
    size_t byte_offset = 0;
    size_t nbytes = 0;
    DType  dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
};

struct RawShardMap {
    void*  ptr = nullptr;
    size_t size = 0;
    ~RawShardMap() {
        if (ptr && ptr != MAP_FAILED && size > 0) {
            madvise(ptr, size, MADV_DONTNEED);
            munmap(ptr, size);
        }
    }
    RawShardMap() = default;
    RawShardMap(RawShardMap&& o) noexcept : ptr(o.ptr), size(o.size) { o.ptr = nullptr; o.size = 0; }
    RawShardMap& operator=(RawShardMap&& o) noexcept {
        if (this != &o) {
            if (ptr && ptr != MAP_FAILED && size > 0) { madvise(ptr, size, MADV_DONTNEED); munmap(ptr, size); }
            ptr = o.ptr; size = o.size; o.ptr = nullptr; o.size = 0;
        }
        return *this;
    }
    RawShardMap(const RawShardMap&) = delete;
    RawShardMap& operator=(const RawShardMap&) = delete;
};

bool pread_all(int fd, void* dst, size_t nbytes, off_t off) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        ssize_t r = pread(fd, out + done, chunk, off + static_cast<off_t>(done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_all(int fd, const uint8_t* data, size_t nbytes, off_t off) {
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        ssize_t w = pwrite(fd, data + done, chunk, off + static_cast<off_t>(done));
        if (w <= 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

id<MTLBuffer> make_nocopy_tile_buffer(id<MTLDevice> device,
                                      std::shared_ptr<MmapRegion> region,
                                      size_t offset,
                                      size_t length) {
    if (!region || !region->ptr || region->ptr == MAP_FAILED || length == 0 ||
        offset > region->size || length > region->size - offset) {
        return nil;
    }
    void* buf_ptr = reinterpret_cast<uint8_t*>(region->ptr) + offset;
    __block std::shared_ptr<MmapRegion> owner = std::move(region);
    return [device newBufferWithBytesNoCopy:buf_ptr
                                     length:length
                                    options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                deallocator:^(void*, NSUInteger) {
                                    owner.reset();
                                }];
}

void advise_tile_readahead(int fd, size_t file_size, id<MTLDevice> device) {
#ifdef F_RDADVISE
    const uint64_t ws = device ? [device recommendedMaxWorkingSetSize] : 0ull;
    const auto budgets = MemoryGovernor::compute_budgets(ws);
    size_t cap = budgets.prefetch_cap_bytes;
    if (budgets.residency_cap_bytes > 0u) {
        cap = (cap > 0u) ? std::min(cap, budgets.residency_cap_bytes) : budgets.residency_cap_bytes;
    }
    const size_t to_advise = (cap > 0u) ? std::min(file_size, cap) : file_size;
    constexpr size_t kMaxChunk = 64ull * 1024ull * 1024ull;
    size_t pos = 0;
    while (pos < to_advise) {
        size_t chunk = std::min(to_advise - pos, kMaxChunk);
        struct radvisory rad{};
        rad.ra_offset = static_cast<off_t>(pos);
        rad.ra_count  = static_cast<int>(chunk);
        if (fcntl(fd, F_RDADVISE, &rad) != 0) break;
        pos += chunk;
    }
#else
    (void)fd; (void)file_size; (void)device;
#endif
}

bool validate_existing_cache(const std::string& path,
                             uint64_t fp_lo, uint64_t fp_hi,
                             const std::vector<TileSpec>& specs,
                             size_t page_size,
                             std::vector<TileEntryRecord>& out_records,
                             size_t& out_file_size,
                             ScopedFd& out_fd,
                             bool allow_lossy_q4 = false,
                             bool allow_packed_sb = true) {
    out_fd.reset();
    ScopedFd fd(open(path.c_str(), O_RDONLY | O_NOFOLLOW));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    const size_t fsz = static_cast<size_t>(st.st_size);
    if (fsz < sizeof(TileCacheHeader)) return false;

    TileCacheHeader hdr{};
    if (!pread_all(fd.fd, &hdr, sizeof(hdr), 0)) return false;
    if (std::memcmp(hdr.magic, kTileCacheMagic, sizeof(kTileCacheMagic)) != 0) return false;
    if (hdr.version != kTileCacheVersion) return false;
    if (hdr.fp_lo != fp_lo || hdr.fp_hi != fp_hi) return false;
    if (hdr.num_entries != specs.size()) return false;
    if (hdr.total_file_bytes != fsz) return false;
    if ((hdr.data_start_off % page_size) != 0u) return false;
    if ((hdr.reserved & kTileFlagLossyRequant) != 0ull && !allow_lossy_q4) {
        throw std::runtime_error(
            "Refusing silent lossy 4-bit re-quantization (cached TileQ4 was built from dense/GGUF weights); "
            "pass --allow-lossy-q4 to opt in");
    }

    const size_t rec_bytes = specs.size() * sizeof(TileEntryRecord);
    if (sizeof(TileCacheHeader) + rec_bytes > hdr.data_start_off || hdr.data_start_off > fsz) return false;

    out_records.resize(specs.size());
    if (!pread_all(fd.fd, out_records.data(), rec_bytes, static_cast<off_t>(sizeof(TileCacheHeader)))) {
        return false;
    }
    uint64_t prev_end = hdr.data_start_off;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& r = out_records[i];
        const auto& sp = specs[i];
        if (!is_valid_group_perm(sp)) return false;
        if (!is_valid_tile_kind(r.kind)) return false;
        const TileKind rk = static_cast<TileKind>(r.kind);
        if (is_pair_kind(rk) != is_pair_kind(sp.kind)) return false;
        if (is_packed_kind(rk) && !spec_allows_packed_upgrade(sp, allow_packed_sb)) {
            return false;
        }
        if (rk == TileKind::TILE272) {
            if (r.exp_base0 < kPsbMinExpBase || r.exp_base0 > kPsbMaxExpBase || r.exp_base1 != 0u) return false;
        } else if (rk == TileKind::TILE544) {
            if (r.exp_base0 < kPsbMinExpBase || r.exp_base0 > kPsbMaxExpBase ||
                r.exp_base1 < kPsbMinExpBase || r.exp_base1 > kPsbMaxExpBase) {
                return false;
            }
        } else {
            if (r.exp_base0 != 0u || r.exp_base1 != 0u) return false;
        }
        const size_t expect_nb = TileQ4Cache::tile_nbytes(sp.N, sp.K, rk);
        if (r.N != sp.N || r.K != sp.K) return false;
        if (r.data_nbytes != expect_nb) return false;
        if ((r.data_offset % page_size) != 0u) return false;
        if (r.data_offset < prev_end || r.data_offset > fsz || r.data_nbytes > fsz - r.data_offset) return false;
        prev_end = r.data_offset + r.data_nbytes;
    }
    out_file_size = fsz;
    out_fd.reset(fd.release());
    return true;
}

bool build_cache_file(const std::string& cache_path,
                      const std::vector<ShardFingerprint>& shards,
                      const std::vector<TileSpec>& specs,
                      uint64_t fp_lo, uint64_t fp_hi,
                      size_t page_size,
                      std::vector<TileEntryRecord>& out_records,
                      size_t& out_file_size,
                      ScopedFd& out_cache_fd,
                      bool allow_lossy_q4,
                      bool allow_packed_sb) {
    out_cache_fd.reset();
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Parse safetensors headers (lightweight: reads only JSON header of each shard) and verify every tensor.
    std::vector<RawShardMap> maps(shards.size());
    std::unordered_map<std::string, RawTensorLoc> raw_idx;

    for (size_t si = 0; si < shards.size(); ++si) {
        ScopedFd sfd(open(shards[si].path.c_str(), O_RDONLY));
        if (sfd.fd < 0) return false;
        struct stat sst{};
        if (fstat(sfd.fd, &sst) != 0 || !S_ISREG(sst.st_mode) || sst.st_size < 0 ||
            static_cast<uint64_t>(sst.st_size) != shards[si].size) {
            return false;
        }
        const size_t fsz = static_cast<size_t>(shards[si].size);
        if (fsz < sizeof(uint64_t)) return false;
        void* p = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, sfd.fd, 0);
        if (p == MAP_FAILED) p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, sfd.fd, 0);
        if (p == MAP_FAILED) return false;
        madvise(p, fsz, MADV_SEQUENTIAL);
        maps[si].ptr = p;
        maps[si].size = fsz;

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, p, sizeof(uint64_t));
        if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || hdr_len > fsz - sizeof(uint64_t)) return false;
        std::string_view sv(reinterpret_cast<const char*>(p) + 8, static_cast<size_t>(hdr_len));
        Json hdr = parse_json(sv);
        if (!hdr.is_object()) return false;
        const size_t data_base = 8u + static_cast<size_t>(hdr_len);

        for (const auto& [k, info] : hdr.as_object()) {
            if (k == "__metadata__" || !info.is_object()) continue;
            if (!info.contains("dtype") || !info["dtype"].is_string()) continue;
            const std::string dt_s = info["dtype"].as_string();
            const DType dt = parse_dtype(dt_s);
            if (dt != DType::U32 && dt != DType::BF16 && dt != DType::F16 && dt != DType::F32) continue;
            if (!info.contains("data_offsets") || !info["data_offsets"].is_array()) continue;
            const auto& offs = info["data_offsets"].as_array();
            if (offs.size() != 2 || !offs[0].is_int() || !offs[1].is_int()) continue;
            const int64_t s64 = offs[0].as_int();
            const int64_t e64 = offs[1].as_int();
            if (s64 < 0 || e64 < s64 || static_cast<uint64_t>(e64) > static_cast<uint64_t>(fsz - data_base)) continue;
            const uint64_t b0 = static_cast<uint64_t>(s64);
            const uint64_t b1 = static_cast<uint64_t>(e64);
            RawTensorLoc loc;
            loc.shard_idx = si;
            loc.byte_offset = data_base + static_cast<size_t>(b0);
            loc.nbytes = static_cast<size_t>(b1 - b0);
            loc.dtype = dt;
            if (info.contains("shape") && info["shape"].is_array()) {
                for (const auto& dv : info["shape"].as_array()) loc.shape.push_back(dv.as_int());
            }
            raw_idx.emplace(k, std::move(loc));
        }
    }

    auto find_mat = [&](const std::string& pfx, uint32_t N, uint32_t K,
                        const RawTensorLoc*& out_w, const RawTensorLoc*& out_s, const RawTensorLoc*& out_b,
                        bool& out_dense) -> bool {
        out_w = out_s = out_b = nullptr;
        out_dense = false;
        auto iw = raw_idx.find(pfx + ".weight");
        if (iw == raw_idx.end()) return false;
        const RawTensorLoc& w = iw->second;
        auto is = raw_idx.find(pfx + ".scales");
        auto ib = raw_idx.find(pfx + ".biases");
        if (is != raw_idx.end() && ib != raw_idx.end()) {
            const RawTensorLoc& s = is->second;
            const RawTensorLoc& b = ib->second;
            const bool sb_dt_ok = (s.dtype == DType::BF16 || s.dtype == DType::F16 || s.dtype == DType::F32) &&
                                  (b.dtype == DType::BF16 || b.dtype == DType::F16 || b.dtype == DType::F32);
            if (w.dtype != DType::U32 || !sb_dt_ok) return false;
            if (w.shape.size() != 2 || s.shape.size() != 2 || b.shape.size() != 2) return false;
            if (static_cast<uint64_t>(w.shape[0]) != N || static_cast<uint64_t>(w.shape[1]) != K / 8u) return false;
            if (static_cast<uint64_t>(s.shape[0]) != N || static_cast<uint64_t>(s.shape[1]) != K / 64u) return false;
            if (static_cast<uint64_t>(b.shape[0]) != N || static_cast<uint64_t>(b.shape[1]) != K / 64u) return false;
            const size_t s_es = (s.dtype == DType::F32) ? 4u : 2u;
            const size_t b_es = (b.dtype == DType::F32) ? 4u : 2u;
            if (w.nbytes != size_t(N) * (K / 8u) * 4u) return false;
            if (s.nbytes != size_t(N) * (K / 64u) * s_es || b.nbytes != size_t(N) * (K / 64u) * b_es) return false;
            out_w = &w; out_s = &s; out_b = &b;
            return true;
        }
        // Dense BF16 / F16 / F32 safetensors matrix [N, K] -> quantize to TileQ4 ONLY when explicitly opted in.
        if (w.dtype != DType::BF16 && w.dtype != DType::F16 && w.dtype != DType::F32) return false;
        if (w.shape.size() != 2) return false;
        if (static_cast<uint64_t>(w.shape[0]) != N || static_cast<uint64_t>(w.shape[1]) != K) return false;
        const size_t elem_sz = (w.dtype == DType::F32) ? 4u : 2u;
        if (w.nbytes != size_t(N) * K * elem_sz) return false;
        if (!allow_lossy_q4) {
            throw std::runtime_error(
                "Refusing silent lossy 4-bit re-quantization of dense safetensors weight '" +
                pfx + ".weight'; pass --allow-lossy-q4 to opt in");
        }
        out_w = &w;
        out_dense = true;
        return true;
    };

    auto dtype_to_ggml = [](DType dt) noexcept -> GgmlType {
        if (dt == DType::F32) return GgmlType::F32;
        if (dt == DType::F16) return GgmlType::F16;
        return GgmlType::BF16;
    };

    struct BuildJob {
        size_t spec_idx = 0;
        const RawTensorLoc* w0 = nullptr;
        const RawTensorLoc* s0 = nullptr;
        const RawTensorLoc* b0 = nullptr;
        bool dense0 = false;
        const RawTensorLoc* w1 = nullptr;
        const RawTensorLoc* s1 = nullptr;
        const RawTensorLoc* b1 = nullptr;
        bool dense1 = false;
        TileKind actual_kind = TileKind::TILE288;
        uint16_t exp_base0 = 0;
        uint16_t exp_base1 = 0;
    };

    std::vector<BuildJob> jobs;
    jobs.reserve(specs.size());
    out_records.resize(specs.size());

    bool any_lossy_dense = false;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        if (sp.N == 0u || sp.K == 0u || (sp.K & 63u) != 0u) return false;
        const bool pair = is_pair_kind(sp.kind);
        if (pair && (sp.N & 31u) != 0u) return false;
        if (!is_valid_group_perm(sp)) return false;
        BuildJob job;
        job.spec_idx = i;
        job.actual_kind = pair ? TileKind::TILE576 : TileKind::TILE288;
        if (!find_mat(sp.src_prefix0, sp.N, sp.K, job.w0, job.s0, job.b0, job.dense0)) return false;
        if (pair) {
            if (!find_mat(sp.src_prefix1, sp.N, sp.K, job.w1, job.s1, job.b1, job.dense1)) return false;
            if (job.dense0 != job.dense1) return false;
        }
        if (job.dense0 || job.dense1) {
            if (!sp.group_perm.empty()) return false;
            any_lossy_dense = true;
        }
        jobs.push_back(job);
    }

    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n_threads = std::min<unsigned>(std::max<unsigned>(1u, hw > 2u ? hw - 2u : 1u),
                                                  std::min<unsigned>(8u, static_cast<unsigned>(jobs.size())));

    // 1b. Parallel bit-exact packed-SB (Tile272 / Tile544) eligibility pre-scan on scales/biases.
    {
        std::atomic<size_t> next_scan{0};
        std::atomic<bool> scan_failed{false};
        std::vector<std::thread> scanners;
        scanners.reserve(n_threads);
        {
            ThreadJoinGuard join_guard{scanners, scan_failed};
            try {
                for (unsigned ti = 0; ti < n_threads; ++ti) {
                    scanners.emplace_back([&]() {
                        try {
                            std::vector<uint16_t> s0_tmp, b0_tmp, s1_tmp, b1_tmp;
                            while (!scan_failed.load(std::memory_order_relaxed)) {
                                const size_t ji = next_scan.fetch_add(1u, std::memory_order_relaxed);
                                if (ji >= jobs.size()) break;
                                BuildJob& job = jobs[ji];
                                const TileSpec& sp = specs[job.spec_idx];
                                if (job.dense0 || !spec_allows_packed_upgrade(sp, allow_packed_sb)) {
                                    continue;
                                }
                                const size_t n_sb = static_cast<size_t>(sp.N) * static_cast<size_t>(sp.K >> 6u);
                                const uint8_t* s0 = convert_sb_to_bf16(
                                    reinterpret_cast<const uint8_t*>(maps[job.s0->shard_idx].ptr) + job.s0->byte_offset,
                                    job.s0->dtype, n_sb, s0_tmp);
                                const uint8_t* b0 = convert_sb_to_bf16(
                                    reinterpret_cast<const uint8_t*>(maps[job.b0->shard_idx].ptr) + job.b0->byte_offset,
                                    job.b0->dtype, n_sb, b0_tmp);
                                uint16_t eb0 = 0u;
                                if (!TileQ4Cache::check_tile272_eligible(s0, b0, sp.N, sp.K, eb0)) {
                                    continue;
                                }
                                if (is_pair_kind(sp.kind)) {
                                    const uint8_t* s1 = convert_sb_to_bf16(
                                        reinterpret_cast<const uint8_t*>(maps[job.s1->shard_idx].ptr) + job.s1->byte_offset,
                                        job.s1->dtype, n_sb, s1_tmp);
                                    const uint8_t* b1 = convert_sb_to_bf16(
                                        reinterpret_cast<const uint8_t*>(maps[job.b1->shard_idx].ptr) + job.b1->byte_offset,
                                        job.b1->dtype, n_sb, b1_tmp);
                                    uint16_t eb1 = 0u;
                                    if (!TileQ4Cache::check_tile272_eligible(s1, b1, sp.N, sp.K, eb1)) {
                                        continue;
                                    }
                                    job.actual_kind = TileKind::TILE544;
                                    job.exp_base0 = eb0;
                                    job.exp_base1 = eb1;
                                } else {
                                    job.actual_kind = TileKind::TILE272;
                                    job.exp_base0 = eb0;
                                    job.exp_base1 = 0u;
                                }
                            }
                        } catch (...) {
                            scan_failed.store(true, std::memory_order_release);
                        }
                    });
                }
                join_guard.abort_on_exit = false;
            } catch (...) {
                scan_failed.store(true, std::memory_order_release);
            }
        }
        if (scan_failed.load(std::memory_order_acquire)) {
            return false;
        }
    }

    const size_t data_start = align_up(sizeof(TileCacheHeader) + specs.size() * sizeof(TileEntryRecord), page_size);
    size_t cur_off = data_start;
    size_t cnt_272 = 0u, cnt_544 = 0u, cnt_288 = 0u, cnt_576 = 0u;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const BuildJob& job = jobs[i];
        const TileSpec& sp = specs[job.spec_idx];
        const size_t nb = TileQ4Cache::tile_nbytes(sp.N, sp.K, job.actual_kind);
        TileEntryRecord rec{};
        rec.data_offset = cur_off;
        rec.data_nbytes = nb;
        rec.N = sp.N;
        rec.K = sp.K;
        rec.kind = static_cast<uint32_t>(job.actual_kind);
        rec.exp_base0 = job.exp_base0;
        rec.exp_base1 = job.exp_base1;
        out_records[job.spec_idx] = rec;
        cur_off += align_up(nb, page_size);
        switch (job.actual_kind) {
            case TileKind::TILE272: ++cnt_272; break;
            case TileKind::TILE544: ++cnt_544; break;
            case TileKind::TILE288: ++cnt_288; break;
            case TileKind::TILE576: ++cnt_576; break;
        }
    }

    const size_t total_bytes = cur_off;

    // 2. Check free disk space (require total_bytes + 2 GiB headroom).
    {
        struct statvfs vfs{};
        const std::string parent = fs::path(cache_path).parent_path().string();
        if (statvfs(parent.c_str(), &vfs) != 0) return false;
        const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
        if (avail < total_bytes + (2ull << 30u)) {
            std::fprintf(stderr, "[tile-cache] Skipping build (need %.2f GiB + 2 GiB headroom, %.2f GiB free)\n",
                         double(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         double(avail) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
    }

    // 3. Create temp file and pre-size it.
    const uint64_t tmp_seq = g_tile_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp_path = cache_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(tmp_seq);
    ScopedFd out_fd(open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0600));
    if (out_fd.fd < 0) return false;
    auto cleanup_tmp = [&]() {
        out_fd.reset();
        unlink(tmp_path.c_str());
    };
    if (ftruncate(out_fd.fd, static_cast<off_t>(total_bytes)) != 0) {
        cleanup_tmp();
        return false;
    }

    std::fprintf(stderr,
                 "[tile-cache] Building %.2f GiB lane-interleaved Q4 cache "
                 "(%zu entries: %zu T272, %zu T544, %zu T288, %zu T576) -> %s ...\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), specs.size(),
                 cnt_272, cnt_544, cnt_288, cnt_576, cache_path.c_str());

    // 4. Repack all entries in parallel and pwrite each into its page-aligned offset.
    std::atomic<size_t> next_job{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    {
        ThreadJoinGuard join_guard{workers, failed};
        try {
            for (unsigned ti = 0; ti < n_threads; ++ti) {
                workers.emplace_back([&]() {
                    try {
                        std::vector<uint8_t> scratch;
                        std::vector<uint16_t> s0_tmp, b0_tmp, s1_tmp, b1_tmp;
                        while (!failed.load(std::memory_order_relaxed)) {
                            const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
                            if (ji >= jobs.size()) break;
                            const BuildJob& job = jobs[ji];
                            const TileSpec& sp = specs[job.spec_idx];
                            const TileEntryRecord& rec = out_records[job.spec_idx];
                            const size_t padded_nb = align_up(rec.data_nbytes, page_size);
                            if (scratch.size() < padded_nb) scratch.resize(padded_nb);
                            if (padded_nb > rec.data_nbytes) {
                                std::memset(scratch.data() + rec.data_nbytes, 0, padded_nb - rec.data_nbytes);
                            }

                            const uint8_t* w0 = reinterpret_cast<const uint8_t*>(maps[job.w0->shard_idx].ptr) + job.w0->byte_offset;
                            if (job.dense0) {
                                bool ok_repack = false;
                                if (is_pair_kind(job.actual_kind)) {
                                    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(maps[job.w1->shard_idx].ptr) + job.w1->byte_offset;
                                    ok_repack = TileQ4Cache::repack_ggml_to_tile576(
                                        dtype_to_ggml(job.w0->dtype), w0,
                                        dtype_to_ggml(job.w1->dtype), w1,
                                        sp.N, sp.K, scratch.data());
                                } else {
                                    ok_repack = TileQ4Cache::repack_ggml_to_tile288(
                                        dtype_to_ggml(job.w0->dtype), w0,
                                        sp.N, sp.K, scratch.data());
                                }
                                if (!ok_repack) {
                                    failed.store(true, std::memory_order_release);
                                    break;
                                }
                            } else {
                                const size_t n_sb = static_cast<size_t>(sp.N) * static_cast<size_t>(sp.K >> 6u);
                                const uint8_t* s0 = convert_sb_to_bf16(
                                    reinterpret_cast<const uint8_t*>(maps[job.s0->shard_idx].ptr) + job.s0->byte_offset,
                                    job.s0->dtype, n_sb, s0_tmp);
                                const uint8_t* b0 = convert_sb_to_bf16(
                                    reinterpret_cast<const uint8_t*>(maps[job.b0->shard_idx].ptr) + job.b0->byte_offset,
                                    job.b0->dtype, n_sb, b0_tmp);
                                if (job.actual_kind == TileKind::TILE544) {
                                    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(maps[job.w1->shard_idx].ptr) + job.w1->byte_offset;
                                    const uint8_t* s1 = convert_sb_to_bf16(
                                        reinterpret_cast<const uint8_t*>(maps[job.s1->shard_idx].ptr) + job.s1->byte_offset,
                                        job.s1->dtype, n_sb, s1_tmp);
                                    const uint8_t* b1 = convert_sb_to_bf16(
                                        reinterpret_cast<const uint8_t*>(maps[job.b1->shard_idx].ptr) + job.b1->byte_offset,
                                        job.b1->dtype, n_sb, b1_tmp);
                                    const uint32_t* rp = (!sp.group_perm.empty() && (sp.N & 63u) == 0u && sp.group_perm.size() == (sp.N >> 6u))
                                        ? sp.group_perm.data() : nullptr;
                                    if (!TileQ4Cache::repack_tile544(w0, s0, b0, job.exp_base0,
                                                                     w1, s1, b1, job.exp_base1,
                                                                     sp.N, sp.K, scratch.data(), rp)) {
                                        failed.store(true, std::memory_order_release);
                                        break;
                                    }
                                } else if (job.actual_kind == TileKind::TILE272) {
                                    const uint32_t* cp = (!sp.group_perm.empty() && sp.group_perm.size() == (sp.K >> 6u))
                                        ? sp.group_perm.data() : nullptr;
                                    if (!TileQ4Cache::repack_tile272(w0, s0, b0, sp.N, sp.K, job.exp_base0, scratch.data(), cp)) {
                                        failed.store(true, std::memory_order_release);
                                        break;
                                    }
                                } else if (job.actual_kind == TileKind::TILE576) {
                                    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(maps[job.w1->shard_idx].ptr) + job.w1->byte_offset;
                                    const uint8_t* s1 = convert_sb_to_bf16(
                                        reinterpret_cast<const uint8_t*>(maps[job.s1->shard_idx].ptr) + job.s1->byte_offset,
                                        job.s1->dtype, n_sb, s1_tmp);
                                    const uint8_t* b1 = convert_sb_to_bf16(
                                        reinterpret_cast<const uint8_t*>(maps[job.b1->shard_idx].ptr) + job.b1->byte_offset,
                                        job.b1->dtype, n_sb, b1_tmp);
                                    const uint32_t* rp = (!sp.group_perm.empty() && (sp.N & 63u) == 0u && sp.group_perm.size() == (sp.N >> 6u))
                                        ? sp.group_perm.data() : nullptr;
                                    TileQ4Cache::repack_tile576(w0, s0, b0, w1, s1, b1, sp.N, sp.K, scratch.data(), rp);
                                } else {
                                    const uint32_t* cp = (!sp.group_perm.empty() && sp.group_perm.size() == (sp.K >> 6u))
                                        ? sp.group_perm.data() : nullptr;
                                    TileQ4Cache::repack_tile288(w0, s0, b0, sp.N, sp.K, scratch.data(), cp);
                                }
                            }

                            if (!pwrite_all(out_fd.fd, scratch.data(), padded_nb, static_cast<off_t>(rec.data_offset))) {
                                failed.store(true, std::memory_order_release);
                                break;
                            }
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_release);
                    }
                });
            }
            join_guard.abort_on_exit = false;
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    }
    // Drop raw safetensors pages immediately so they do not linger in UBC alongside the new tile cache.
    maps.clear();

    if (failed.load(std::memory_order_acquire)) {
        cleanup_tmp();
        return false;
    }

    // 5. Write header + entry table, fsync, and atomically rename into place.
    std::vector<uint8_t> hdr_page(data_start, 0u);
    TileCacheHeader hdr{};
    std::memcpy(hdr.magic, kTileCacheMagic, sizeof(kTileCacheMagic));
    hdr.version = kTileCacheVersion;
    hdr.fp_lo = fp_lo;
    hdr.fp_hi = fp_hi;
    hdr.num_entries = static_cast<uint32_t>(specs.size());
    hdr.data_start_off = static_cast<uint32_t>(data_start);
    hdr.total_file_bytes = total_bytes;
    hdr.reserved = any_lossy_dense ? kTileFlagLossyRequant : 0ull;
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_page.data() + sizeof(hdr), out_records.data(), out_records.size() * sizeof(TileEntryRecord));

    if (!pwrite_all(out_fd.fd, hdr_page.data(), hdr_page.size(), 0) || fsync(out_fd.fd) != 0) {
        cleanup_tmp();
        return false;
    }
    if (rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        cleanup_tmp();
        return false;
    }
    out_cache_fd.reset(out_fd.release());

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[tile-cache] Built %.2f GiB cache in %.2fs (%.2f GB/s)\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), secs,
                 (secs > 0.0) ? (double(total_bytes) / (secs * 1e9)) : 0.0);
    out_file_size = total_bytes;
    return true;
}

bool build_gguf_cache_file(const std::string& cache_path,
                           const GgufFile& gguf,
                           const std::vector<TileSpec>& specs,
                           uint64_t fp_lo, uint64_t fp_hi,
                           size_t page_size,
                           std::vector<TileEntryRecord>& out_records,
                           size_t& out_file_size,
                           ScopedFd& out_cache_fd) {
    out_cache_fd.reset();
    const auto t0 = std::chrono::steady_clock::now();

    struct GgufJob {
        size_t spec_idx = 0;
        const GgufTensorInfo* t0 = nullptr;
        const GgufTensorInfo* t1 = nullptr;
    };

    std::vector<GgufJob> jobs;
    jobs.reserve(specs.size());
    out_records.resize(specs.size());

    const size_t data_start = align_up(sizeof(TileCacheHeader) + specs.size() * sizeof(TileEntryRecord), page_size);
    size_t cur_off = data_start;

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        if (sp.N == 0u || sp.K == 0u || (sp.K & 63u) != 0u) return false;
        if (!sp.group_perm.empty()) return false;
        const bool pair = is_pair_kind(sp.kind);
        if (pair && (sp.N & 31u) != 0u) return false;
        const TileKind actual_kind = pair ? TileKind::TILE576 : TileKind::TILE288;
        const GgufTensorInfo* t0 = gguf.find_tensor(sp.src_prefix0);
        if (!t0 || !ggml_type_supported_dequant(t0->type)) return false;
        if (t0->out_dim() != sp.N || t0->in_dim() != sp.K) return false;

        const GgufTensorInfo* t1 = nullptr;
        if (pair) {
            t1 = gguf.find_tensor(sp.src_prefix1);
            if (!t1 || !ggml_type_supported_dequant(t1->type)) return false;
            if (t1->out_dim() != sp.N || t1->in_dim() != sp.K) return false;
        }

        const size_t nb = TileQ4Cache::tile_nbytes(sp.N, sp.K, actual_kind);
        TileEntryRecord rec{};
        rec.data_offset = cur_off;
        rec.data_nbytes = nb;
        rec.N = sp.N;
        rec.K = sp.K;
        rec.kind = static_cast<uint32_t>(actual_kind);
        rec.exp_base0 = 0u;
        rec.exp_base1 = 0u;
        out_records[i] = rec;
        cur_off += align_up(nb, page_size);
        jobs.push_back(GgufJob{i, t0, t1});
    }

    const size_t total_bytes = cur_off;

    // Check free disk space (require total_bytes + 2 GiB headroom).
    {
        struct statvfs vfs{};
        const std::string parent = fs::path(cache_path).parent_path().string();
        if (statvfs(parent.c_str(), &vfs) != 0) return false;
        const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
        if (avail < total_bytes + (2ull << 30u)) {
            std::fprintf(stderr, "[tile-cache] Skipping GGUF build (need %.2f GiB + 2 GiB headroom, %.2f GiB free)\n",
                         double(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         double(avail) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
    }

    // Mmap GGUF shards read-only for parallel slab streaming.
    const auto& shards = gguf.shards();
    std::vector<RawShardMap> maps(shards.size());
    for (size_t si = 0; si < shards.size(); ++si) {
        ScopedFd sfd(open(shards[si].path.c_str(), O_RDONLY));
        if (sfd.fd < 0) return false;
        struct stat sst{};
        if (fstat(sfd.fd, &sst) != 0 || !S_ISREG(sst.st_mode) || sst.st_size <= 0 ||
            static_cast<uint64_t>(sst.st_size) != shards[si].file_size) {
            return false;
        }
        const size_t fsz = static_cast<size_t>(shards[si].file_size);
        void* p = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, sfd.fd, 0);
        if (p == MAP_FAILED) p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, sfd.fd, 0);
        if (p == MAP_FAILED) return false;
        madvise(p, fsz, MADV_SEQUENTIAL);
        maps[si].ptr = p;
        maps[si].size = fsz;
    }

    const uint64_t tmp_seq = g_tile_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp_path = cache_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(tmp_seq);
    ScopedFd out_fd(open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0600));
    if (out_fd.fd < 0) return false;
    auto cleanup_tmp = [&]() {
        out_fd.reset();
        unlink(tmp_path.c_str());
    };
    if (ftruncate(out_fd.fd, static_cast<off_t>(total_bytes)) != 0) {
        cleanup_tmp();
        return false;
    }

    std::fprintf(stderr, "[tile-cache] Building %.2f GiB lane-interleaved Q4 cache from GGUF (%zu entries) -> %s ...\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), specs.size(), cache_path.c_str());

    std::atomic<size_t> next_job{0};
    std::atomic<bool> failed{false};
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n_threads = std::min<unsigned>(std::max<unsigned>(1u, hw > 2u ? hw - 2u : 1u),
                                                  std::min<unsigned>(8u, static_cast<unsigned>(jobs.size())));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    {
        ThreadJoinGuard join_guard{workers, failed};
        try {
            for (unsigned ti = 0; ti < n_threads; ++ti) {
                workers.emplace_back([&]() {
                    try {
                        std::vector<uint8_t> scratch;
                        while (!failed.load(std::memory_order_relaxed)) {
                            const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
                            if (ji >= jobs.size()) break;
                            const GgufJob& job = jobs[ji];
                            const TileSpec& sp = specs[job.spec_idx];
                            const TileEntryRecord& rec = out_records[job.spec_idx];
                            const size_t padded_nb = align_up(rec.data_nbytes, page_size);
                            if (scratch.size() < padded_nb) scratch.resize(padded_nb);
                            if (padded_nb > rec.data_nbytes) {
                                std::memset(scratch.data() + rec.data_nbytes, 0, padded_nb - rec.data_nbytes);
                            }

                            const uint8_t* p0 = reinterpret_cast<const uint8_t*>(maps[job.t0->shard_idx].ptr) + job.t0->abs_offset;
                            bool ok = false;
                            if (is_pair_kind(sp.kind)) {
                                const uint8_t* p1 = reinterpret_cast<const uint8_t*>(maps[job.t1->shard_idx].ptr) + job.t1->abs_offset;
                                ok = TileQ4Cache::repack_ggml_to_tile576(job.t0->type, p0, job.t1->type, p1, sp.N, sp.K, scratch.data());
                            } else {
                                ok = TileQ4Cache::repack_ggml_to_tile288(job.t0->type, p0, sp.N, sp.K, scratch.data());
                            }
                            if (!ok || !pwrite_all(out_fd.fd, scratch.data(), padded_nb, static_cast<off_t>(rec.data_offset))) {
                                failed.store(true, std::memory_order_release);
                                break;
                            }
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_release);
                    }
                });
            }
            join_guard.abort_on_exit = false;
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    }
    maps.clear();

    if (failed.load(std::memory_order_acquire)) {
        cleanup_tmp();
        return false;
    }

    std::vector<uint8_t> hdr_page(data_start, 0u);
    TileCacheHeader hdr{};
    std::memcpy(hdr.magic, kTileCacheMagic, sizeof(kTileCacheMagic));
    hdr.version = kTileCacheVersion;
    hdr.fp_lo = fp_lo;
    hdr.fp_hi = fp_hi;
    hdr.num_entries = static_cast<uint32_t>(specs.size());
    hdr.data_start_off = static_cast<uint32_t>(data_start);
    hdr.total_file_bytes = total_bytes;
    hdr.reserved = kTileFlagLossyRequant;
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_page.data() + sizeof(hdr), out_records.data(), out_records.size() * sizeof(TileEntryRecord));

    if (!pwrite_all(out_fd.fd, hdr_page.data(), hdr_page.size(), 0) || fsync(out_fd.fd) != 0) {
        cleanup_tmp();
        return false;
    }
    if (rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        cleanup_tmp();
        return false;
    }
    out_cache_fd.reset(out_fd.release());

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[tile-cache] Built %.2f GiB GGUF->TileQ4 cache in %.2fs (%.2f GB/s)\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), secs,
                 (secs > 0.0) ? (double(total_bytes) / (secs * 1e9)) : 0.0);
    out_file_size = total_bytes;
    return true;
}

} // namespace

TileQ4Cache::~TileQ4Cache() {
    release();
}

void TileQ4Cache::release() {
    @autoreleasepool {
        if (!registered_keys_.empty()) {
            auto& reg = view_meta_registry();
            std::unique_lock<std::shared_mutex> lk(reg.mtx);
            for (const auto& k : registered_keys_) {
                reg.map.erase(ViewMetaKey{k.buf, k.offset});
            }
            registered_keys_.clear();
        }
        ready_ = false;
        views_.clear();
        metas_.clear();
        for (auto& sr : sub_ranges_) sr.mtl_buffer = nil;
        sub_ranges_.clear();
        region_.reset();
        file_size_ = 0;
        mapped_bytes_ = 0;
        cache_path_.clear();
    }
}

void TileQ4Cache::unpack_psb_bits(uint16_t p, uint32_t exp_base,
                                  uint16_t& out_s_bf16, uint16_t& out_b_bf16) noexcept {
    const uint32_t pu    = static_cast<uint32_t>(p);
    const uint32_t s_exp = exp_base + ((pu >> 12u) & 7u);
    const uint32_t mant  = (pu >> 5u) & 0x7Fu;
    const uint32_t sign  = pu & 0x8000u;
    const uint32_t s_u   = sign | (s_exp << 7u) | mant;
    const uint32_t c5    = pu & 31u;
    const uint32_t q3    = (c5 * 11u) >> 5u;             // exact floor(c5 / 3) for c5 in [0..31]
    const uint32_t r3    = c5 - q3 * 3u;                 // c5 % 3 in [0..2] -> ulp_delta = r3 - 1
    const uint32_t prod  = (6u + q3) * (128u + mant);    // [768..4080] -> bit length in [10..12]
    const uint32_t sh    = 24u - static_cast<uint32_t>(__builtin_clz(prod)); // 2, 3, or 4
    const uint32_t hm1   = (1u << (sh - 1u)) - 1u;       // 1, 3, or 7
    const uint32_t q_rne = (prod + hm1 + ((prod >> sh) & 1u)) >> sh;
    const uint32_t b_rne = (sign ^ 0x8000u) | (((s_exp + sh - 1u) << 7u) + q_rne);
    const uint32_t b_u   = b_rne + r3 - 1u;
    out_s_bf16 = static_cast<uint16_t>(s_u);
    out_b_bf16 = static_cast<uint16_t>(b_u);
}

bool TileQ4Cache::encode_psb_bits(uint16_t s_bf16, uint16_t b_bf16, uint32_t exp_base,
                                  uint16_t& out_p, bool& out_flip) noexcept {
    if (try_encode_psb_direct(s_bf16, b_bf16, exp_base, out_p)) {
        out_flip = false;
        return true;
    }
    // Exact ~w gauge-flip fallback (q' = 15 - q, S' = -S, B' = B + 15*S):
    // Accepted ONLY if B + 15*S is exact BF16 (0 bit diff across all 16 nibbles q in 0..15)
    // AND (S', B') round-trips bit-exact through unpack_psb_bits.
    const uint32_t s_exp = (static_cast<uint32_t>(s_bf16) >> 7u) & 0xFFu;
    const uint32_t b_exp = (static_cast<uint32_t>(b_bf16) >> 7u) & 0xFFu;
    if (s_exp < kPsbMinExpBase || s_exp > kPsbMaxScaleExp || b_exp > 254u) return false;
    const float S = bf16_bits_to_f32_local(s_bf16);
    const float B = bf16_bits_to_f32_local(b_bf16);
    const double B_flip_d = static_cast<double>(B) + 15.0 * static_cast<double>(S);
    if (!std::isfinite(B_flip_d)) return false;
    const uint16_t b_flip = f32_to_bf16_bits(static_cast<float>(B_flip_d));
    const float B_flip_f = bf16_bits_to_f32_local(b_flip);
    if (static_cast<double>(B_flip_f) != B_flip_d) return false;
    const uint16_t s_flip = static_cast<uint16_t>(s_bf16 ^ 0x8000u);
    const float S_flip = -S;
    for (int q = 0; q < 16; ++q) {
        if (std::fmaf(static_cast<float>(q), S, B) !=
            std::fmaf(static_cast<float>(15 - q), S_flip, B_flip_f)) {
            return false;
        }
    }
    if (try_encode_psb_direct(s_flip, b_flip, exp_base, out_p)) {
        out_flip = true;
        return true;
    }
    return false;
}

bool TileQ4Cache::check_tile272_eligible(const uint8_t* s_bytes, const uint8_t* b_bytes,
                                         uint32_t N, uint32_t K, uint16_t& out_exp_base) noexcept {
    out_exp_base = 0u;
    if (!s_bytes || !b_bytes || N == 0u || K == 0u || (K & 63u) != 0u) return false;
    const size_t n_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6u);
    if (n_groups == 0u) return false;

    uint32_t min_exp = 255u;
    uint32_t max_exp = 0u;
    for (size_t i = 0u; i < n_groups; ++i) {
        uint16_t sv = 0u;
        std::memcpy(&sv, s_bytes + i * 2u, 2u);
        const uint32_t e = (static_cast<uint32_t>(sv) >> 7u) & 0xFFu;
        if (e < kPsbMinExpBase || e > kPsbMaxScaleExp) return false;
        if (e < min_exp) min_exp = e;
        if (e > max_exp) max_exp = e;
    }
    if (max_exp < min_exp || (max_exp - min_exp) > 7u || min_exp > kPsbMaxExpBase) return false;

    const uint32_t exp_base = min_exp;
    for (size_t i = 0u; i < n_groups; ++i) {
        uint16_t sv = 0u, bv = 0u, packed = 0u;
        bool flipped = false;
        std::memcpy(&sv, s_bytes + i * 2u, 2u);
        std::memcpy(&bv, b_bytes + i * 2u, 2u);
        if (!encode_psb_bits(sv, bv, exp_base, packed, flipped)) {
            return false;
        }
    }
    out_exp_base = static_cast<uint16_t>(exp_base);
    return true;
}

void TileQ4Cache::repack_tile288(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                                 uint32_t N, uint32_t K, uint8_t* dst,
                                 const uint32_t* col_group_perm) {
    const LaneLut& lut = lane_lut();
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = (N + 31u) >> 5u;
    if (col_group_perm) {
        for (uint32_t g = 0u; g < G; ++g) {
            if (col_group_perm[g] >= G) {
                throw std::out_of_range("TileQ4Cache::repack_tile288: col_group_perm index out of bounds");
            }
        }
    }

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = slab << 5u;
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 288u;
        for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t src_g = col_group_perm ? col_group_perm[g] : g;
            uint8_t* g_dst = slab_dst + (static_cast<size_t>(g) * 4u) * 288u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint8_t* tile = g_dst + static_cast<size_t>(t) * 288u;
                const uint32_t rbase = n0 + (t << 3u);
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t r = rbase + lut.fm[lane];
                    if (r < N) {
                        const uint32_t b = lut.b[lane];
                        const size_t woff = (static_cast<size_t>(r) * KW + (src_g << 3u) + (b << 1u)) << 2u;
                        std::memcpy(tile + lane * 8u, w_bytes + woff, 8u);
                    } else {
                        std::memset(tile + lane * 8u, 0, 8u);
                    }
                }
                uint8_t* sb_dst = tile + 256u;
                for (uint32_t fm = 0u; fm < 8u; ++fm) {
                    const uint32_t r = rbase + fm;
                    if (r < N) {
                        const size_t soff = (static_cast<size_t>(r) * G + src_g) << 1u;
                        std::memcpy(sb_dst + fm * 4u + 0u, s_bytes + soff, 2u);
                        std::memcpy(sb_dst + fm * 4u + 2u, b_bytes + soff, 2u);
                    } else {
                        std::memset(sb_dst + fm * 4u, 0, 4u);
                    }
                }
            }
        }
    }
}

void TileQ4Cache::repack_tile576(const uint8_t* w0_bytes, const uint8_t* s0_bytes, const uint8_t* b0_bytes,
                                 const uint8_t* w1_bytes, const uint8_t* s1_bytes, const uint8_t* b1_bytes,
                                 uint32_t N, uint32_t K, uint8_t* dst,
                                 const uint32_t* row_group_perm) {
    const LaneLut& lut = lane_lut();
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = N >> 5u;
    if (row_group_perm) {
        if ((N & 63u) != 0u) {
            throw std::invalid_argument("TileQ4Cache::repack_tile576: row_group_perm requires N % 64 == 0");
        }
        const uint32_t n_row_groups = N >> 6u;
        for (uint32_t rg = 0u; rg < n_row_groups; ++rg) {
            if (row_group_perm[rg] >= n_row_groups) {
                throw std::out_of_range("TileQ4Cache::repack_tile576: row_group_perm index out of bounds");
            }
        }
    }

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = row_group_perm
            ? ((row_group_perm[slab >> 1u] << 6u) + ((slab & 1u) << 5u))
            : (slab << 5u);
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 576u;
        for (uint32_t g = 0u; g < G; ++g) {
            uint8_t* g_dst = slab_dst + (static_cast<size_t>(g) * 4u) * 576u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint8_t* tile = g_dst + static_cast<size_t>(t) * 576u;
                const uint32_t rbase = n0 + (t << 3u);
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t r = rbase + lut.fm[lane];
                    const uint32_t b = lut.b[lane];
                    const size_t woff = (static_cast<size_t>(r) * KW + (g << 3u) + (b << 1u)) << 2u;
                    std::memcpy(tile + 0u   + lane * 8u, w0_bytes + woff, 8u);
                    std::memcpy(tile + 256u + lane * 8u, w1_bytes + woff, 8u);
                }
                uint8_t* sb0_dst = tile + 512u;
                uint8_t* sb1_dst = tile + 544u;
                for (uint32_t fm = 0u; fm < 8u; ++fm) {
                    const size_t soff = (static_cast<size_t>(rbase + fm) * G + g) << 1u;
                    std::memcpy(sb0_dst + fm * 4u + 0u, s0_bytes + soff, 2u);
                    std::memcpy(sb0_dst + fm * 4u + 2u, b0_bytes + soff, 2u);
                    std::memcpy(sb1_dst + fm * 4u + 0u, s1_bytes + soff, 2u);
                    std::memcpy(sb1_dst + fm * 4u + 2u, b1_bytes + soff, 2u);
                }
            }
        }
    }
}

bool TileQ4Cache::repack_tile272(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                                 uint32_t N, uint32_t K, uint16_t exp_base, uint8_t* dst,
                                 const uint32_t* col_group_perm) {
    if (!w_bytes || !s_bytes || !b_bytes || !dst || N == 0u || K == 0u || (K & 63u) != 0u ||
        exp_base < kPsbMinExpBase || exp_base > kPsbMaxExpBase) {
        return false;
    }
    const LaneLut& lut = lane_lut();
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = (N + 31u) >> 5u;
    if (col_group_perm) {
        for (uint32_t g = 0u; g < G; ++g) {
            if (col_group_perm[g] >= G) return false;
        }
    }

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = slab << 5u;
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 272u;
        for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t src_g = col_group_perm ? col_group_perm[g] : g;
            uint8_t* g_dst = slab_dst + (static_cast<size_t>(g) * 4u) * 272u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint8_t* tile = g_dst + static_cast<size_t>(t) * 272u;
                const uint32_t rbase = n0 + (t << 3u);
                uint16_t psb[8] = {};
                bool flip[8] = {};
                for (uint32_t fm = 0u; fm < 8u; ++fm) {
                    const uint32_t r = rbase + fm;
                    if (r < N) {
                        const size_t soff = (static_cast<size_t>(r) * G + src_g) << 1u;
                        uint16_t sv = 0u, bv = 0u;
                        std::memcpy(&sv, s_bytes + soff, 2u);
                        std::memcpy(&bv, b_bytes + soff, 2u);
                        if (!encode_psb_bits(sv, bv, exp_base, psb[fm], flip[fm])) {
                            return false;
                        }
                    }
                }
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t fm = lut.fm[lane];
                    const uint32_t r = rbase + fm;
                    if (r < N) {
                        const uint32_t b = lut.b[lane];
                        const size_t woff = (static_cast<size_t>(r) * KW + (src_g << 3u) + (b << 1u)) << 2u;
                        uint32_t wv[2];
                        std::memcpy(wv, w_bytes + woff, 8u);
                        if (flip[fm]) {
                            wv[0] = ~wv[0];
                            wv[1] = ~wv[1];
                        }
                        std::memcpy(tile + lane * 8u, wv, 8u);
                    } else {
                        std::memset(tile + lane * 8u, 0, 8u);
                    }
                }
                std::memcpy(tile + 256u, psb, 16u);
            }
        }
    }
    return true;
}

bool TileQ4Cache::repack_tile544(const uint8_t* w0_bytes, const uint8_t* s0_bytes, const uint8_t* b0_bytes,
                                 uint16_t exp_base0,
                                 const uint8_t* w1_bytes, const uint8_t* s1_bytes, const uint8_t* b1_bytes,
                                 uint16_t exp_base1,
                                 uint32_t N, uint32_t K, uint8_t* dst,
                                 const uint32_t* row_group_perm) {
    if (!w0_bytes || !s0_bytes || !b0_bytes || !w1_bytes || !s1_bytes || !b1_bytes || !dst ||
        N == 0u || K == 0u || (N & 31u) != 0u || (K & 63u) != 0u ||
        exp_base0 < kPsbMinExpBase || exp_base0 > kPsbMaxExpBase ||
        exp_base1 < kPsbMinExpBase || exp_base1 > kPsbMaxExpBase) {
        return false;
    }
    const LaneLut& lut = lane_lut();
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = N >> 5u;
    if (row_group_perm) {
        if ((N & 63u) != 0u) return false;
        const uint32_t n_row_groups = N >> 6u;
        for (uint32_t rg = 0u; rg < n_row_groups; ++rg) {
            if (row_group_perm[rg] >= n_row_groups) return false;
        }
    }

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = row_group_perm
            ? ((row_group_perm[slab >> 1u] << 6u) + ((slab & 1u) << 5u))
            : (slab << 5u);
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 544u;
        for (uint32_t g = 0u; g < G; ++g) {
            uint8_t* g_dst = slab_dst + (static_cast<size_t>(g) * 4u) * 544u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint8_t* tile = g_dst + static_cast<size_t>(t) * 544u;
                const uint32_t rbase = n0 + (t << 3u);
                uint16_t psb0[8] = {}, psb1[8] = {};
                bool flip0[8] = {}, flip1[8] = {};
                for (uint32_t fm = 0u; fm < 8u; ++fm) {
                    const size_t soff = (static_cast<size_t>(rbase + fm) * G + g) << 1u;
                    uint16_t s0 = 0u, b0 = 0u, s1 = 0u, b1 = 0u;
                    std::memcpy(&s0, s0_bytes + soff, 2u);
                    std::memcpy(&b0, b0_bytes + soff, 2u);
                    std::memcpy(&s1, s1_bytes + soff, 2u);
                    std::memcpy(&b1, b1_bytes + soff, 2u);
                    if (!encode_psb_bits(s0, b0, exp_base0, psb0[fm], flip0[fm]) ||
                        !encode_psb_bits(s1, b1, exp_base1, psb1[fm], flip1[fm])) {
                        return false;
                    }
                }
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t fm = lut.fm[lane];
                    const uint32_t r = rbase + fm;
                    const uint32_t b = lut.b[lane];
                    const size_t woff = (static_cast<size_t>(r) * KW + (g << 3u) + (b << 1u)) << 2u;
                    uint32_t wv0[2], wv1[2];
                    std::memcpy(wv0, w0_bytes + woff, 8u);
                    std::memcpy(wv1, w1_bytes + woff, 8u);
                    if (flip0[fm]) { wv0[0] = ~wv0[0]; wv0[1] = ~wv0[1]; }
                    if (flip1[fm]) { wv1[0] = ~wv1[0]; wv1[1] = ~wv1[1]; }
                    std::memcpy(tile + 0u   + lane * 8u, wv0, 8u);
                    std::memcpy(tile + 256u + lane * 8u, wv1, 8u);
                }
                std::memcpy(tile + 512u, psb0, 16u);
                std::memcpy(tile + 528u, psb1, 16u);
            }
        }
    }
    return true;
}

bool TileQ4Cache::repack_ggml_to_tile288(GgmlType type, const uint8_t* src,
                                         uint32_t N, uint32_t K, uint8_t* dst) {
    if (!src || !dst || N == 0u || K == 0u || (K & 63u) != 0u || !ggml_type_supported_dequant(type)) {
        return false;
    }
    const uint32_t bs = ggml_block_size(type);
    const uint32_t ts = ggml_type_size(type);
    if (bs == 0u || (K % bs) != 0u) return false;
    const size_t row_bytes = static_cast<size_t>(K / bs) * ts;
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = (N + 31u) >> 5u;

    std::vector<float>    row_f32(K);
    std::vector<uint32_t> slab_w(32u * KW);
    std::vector<uint16_t> slab_s(32u * G);
    std::vector<uint16_t> slab_b(32u * G);

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = slab << 5u;
        const uint32_t rows = std::min<uint32_t>(32u, N - n0);
        for (uint32_t lr = 0u; lr < rows; ++lr) {
            const uint32_t r = n0 + lr;
            if (!ggml_dequantize_row(type, src + static_cast<size_t>(r) * row_bytes, K, row_f32.data())) {
                return false;
            }
            quantize_row_f32_to_q4_g64(row_f32.data(), K,
                                       slab_w.data() + static_cast<size_t>(lr) * KW,
                                       slab_s.data() + static_cast<size_t>(lr) * G,
                                       slab_b.data() + static_cast<size_t>(lr) * G);
        }
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 288u;
        repack_tile288(reinterpret_cast<const uint8_t*>(slab_w.data()),
                       reinterpret_cast<const uint8_t*>(slab_s.data()),
                       reinterpret_cast<const uint8_t*>(slab_b.data()),
                       rows, K, slab_dst);
    }
    return true;
}

bool TileQ4Cache::repack_ggml_to_tile576(GgmlType type0, const uint8_t* src0,
                                         GgmlType type1, const uint8_t* src1,
                                         uint32_t N, uint32_t K, uint8_t* dst) {
    if (!src0 || !src1 || !dst || N == 0u || K == 0u || (N & 31u) != 0u || (K & 63u) != 0u ||
        !ggml_type_supported_dequant(type0) || !ggml_type_supported_dequant(type1)) {
        return false;
    }
    const uint32_t bs0 = ggml_block_size(type0), ts0 = ggml_type_size(type0);
    const uint32_t bs1 = ggml_block_size(type1), ts1 = ggml_type_size(type1);
    if (bs0 == 0u || bs1 == 0u || (K % bs0) != 0u || (K % bs1) != 0u) return false;
    const size_t rb0 = static_cast<size_t>(K / bs0) * ts0;
    const size_t rb1 = static_cast<size_t>(K / bs1) * ts1;
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = N >> 5u;

    std::vector<float>    row_f32(K);
    std::vector<uint32_t> slab_w0(32u * KW), slab_w1(32u * KW);
    std::vector<uint16_t> slab_s0(32u * G),  slab_s1(32u * G);
    std::vector<uint16_t> slab_b0(32u * G),  slab_b1(32u * G);

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = slab << 5u;
        for (uint32_t lr = 0u; lr < 32u; ++lr) {
            const uint32_t r = n0 + lr;
            if (!ggml_dequantize_row(type0, src0 + static_cast<size_t>(r) * rb0, K, row_f32.data())) return false;
            quantize_row_f32_to_q4_g64(row_f32.data(), K,
                                       slab_w0.data() + static_cast<size_t>(lr) * KW,
                                       slab_s0.data() + static_cast<size_t>(lr) * G,
                                       slab_b0.data() + static_cast<size_t>(lr) * G);
            if (!ggml_dequantize_row(type1, src1 + static_cast<size_t>(r) * rb1, K, row_f32.data())) return false;
            quantize_row_f32_to_q4_g64(row_f32.data(), K,
                                       slab_w1.data() + static_cast<size_t>(lr) * KW,
                                       slab_s1.data() + static_cast<size_t>(lr) * G,
                                       slab_b1.data() + static_cast<size_t>(lr) * G);
        }
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 576u;
        repack_tile576(reinterpret_cast<const uint8_t*>(slab_w0.data()),
                       reinterpret_cast<const uint8_t*>(slab_s0.data()),
                       reinterpret_cast<const uint8_t*>(slab_b0.data()),
                       reinterpret_cast<const uint8_t*>(slab_w1.data()),
                       reinterpret_cast<const uint8_t*>(slab_s1.data()),
                       reinterpret_cast<const uint8_t*>(slab_b1.data()),
                       32u, K, slab_dst);
    }
    return true;
}

bool TileQ4Cache::open_or_build(id device_id, const std::string& model_dir,
                                const std::vector<TileSpec>& specs, bool prefetch_now,
                                bool allow_lossy_q4, bool allow_packed_sb) {
    release();
    if (specs.empty()) return false;
    if (options::get_bool(options::OptionId::NoTileCache, false)) {
        return false;
    }

    const std::string cache_dir = resolve_cache_dir();
    if (cache_dir.empty()) return false;
    std::error_code ec;
    fs::create_directories(cache_dir, ec);
    if (ec) return false;

    const std::vector<std::string> shard_paths = list_model_shards(model_dir);
    if (shard_paths.empty()) return false;

    std::vector<ShardFingerprint> shards;
    shards.reserve(shard_paths.size());
    for (const auto& sp : shard_paths) {
        struct stat st{};
        if (stat(sp.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
        shards.push_back(ShardFingerprint{
            sp, fs::path(sp).filename().string(),
            static_cast<uint64_t>(st.st_size),
            static_cast<int64_t>(st.st_mtimespec.tv_sec),
            static_cast<int64_t>(st.st_mtimespec.tv_nsec),
            static_cast<uint64_t>(st.st_ino)
        });
    }

    uint64_t fp_lo = 0, fp_hi = 0;
    std::string hex16;
    compute_fingerprint(shards, specs, fp_lo, fp_hi, hex16, nullptr, allow_packed_sb);

    const std::string path = cache_dir + "/tileq4_" + hex16 + ".bin";
    const std::string lock_path = path + ".lock";
    const size_t page_size = static_cast<size_t>(getpagesize());

    std::vector<TileEntryRecord> records;
    size_t fsz = 0;
    ScopedFd cache_fd;

    // Fast path: check existing cache without locking first; if missing/stale, take flock and double-check.
    bool valid = validate_existing_cache(path, fp_lo, fp_hi, specs, page_size, records, fsz, cache_fd,
                                         allow_lossy_q4, allow_packed_sb);
    if (!valid) {
        ScopedFd lfd(open(lock_path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW, 0600));
        if (lfd.fd < 0) return false;
        if (!flock_retry(lfd.fd, LOCK_EX)) return false;
        try {
            valid = validate_existing_cache(path, fp_lo, fp_hi, specs, page_size, records, fsz, cache_fd,
                                            allow_lossy_q4, allow_packed_sb);
            if (!valid) {
                valid = build_cache_file(path, shards, specs, fp_lo, fp_hi, page_size, records, fsz, cache_fd,
                                         allow_lossy_q4, allow_packed_sb);
            }
        } catch (...) {
            (void)flock_retry(lfd.fd, LOCK_UN);
            throw;
        }
        (void)flock_retry(lfd.fd, LOCK_UN);
    }
    if (!valid || cache_fd.fd < 0) return false;

    size_t cnt_272 = 0u, cnt_544 = 0u, cnt_288 = 0u, cnt_576 = 0u;
    // Mmap the validated fd directly (no reopen by path outside flock), then wrap in page-aligned NoCopy MTLBuffers.
    @autoreleasepool {
        id<MTLDevice> device = (id<MTLDevice>)device_id;
        struct stat cst{};
        if (fstat(cache_fd.fd, &cst) != 0 || !S_ISREG(cst.st_mode) ||
            cst.st_size <= 0 || static_cast<size_t>(cst.st_size) != fsz) {
            return false;
        }
        const size_t aligned_sz = align_up(fsz, page_size);
        void* ptr = mmap(nullptr, aligned_sz, PROT_READ, MAP_SHARED, cache_fd.fd, 0);
        if (ptr == MAP_FAILED) return false;
        auto region = std::make_shared<MmapRegion>(ptr, aligned_sz);

        if (prefetch_now) {
            advise_tile_readahead(cache_fd.fd, fsz, device);
        }
        cache_fd.reset();

        const size_t raw_max = static_cast<size_t>([device maxBufferLength]);
        const size_t max_buf = (raw_max >= page_size) ? (raw_max & ~(page_size - 1u)) : raw_max;

        // Partition entries into contiguous page-aligned Metal sub-ranges <= maxBufferLength.
        size_t cur_lo = records[0].data_offset;
        size_t cur_hi = align_up(records[0].data_offset + records[0].data_nbytes, page_size);
        std::vector<std::pair<size_t, size_t>> ranges;
        for (size_t i = 1; i < records.size(); ++i) {
            const size_t r_lo = records[i].data_offset;
            const size_t r_hi = align_up(records[i].data_offset + records[i].data_nbytes, page_size);
            if (max_buf > 0 && (r_hi - cur_lo) > max_buf) {
                ranges.emplace_back(cur_lo, cur_hi);
                cur_lo = r_lo;
                cur_hi = r_hi;
            } else {
                cur_hi = std::max(cur_hi, r_hi);
            }
        }
        ranges.emplace_back(cur_lo, cur_hi);

        sub_ranges_.reserve(ranges.size());
        size_t tot_mapped = 0;
        for (const auto& [r_lo, r_hi] : ranges) {
            const size_t r_len = r_hi - r_lo;
            id<MTLBuffer> buf = make_nocopy_tile_buffer(device, region, r_lo, r_len);
            if (buf == nil) {
                release();
                return false;
            }
            sub_ranges_.push_back(MappedSubRange{r_lo, r_len, buf});
            tot_mapped += r_len;
        }

        views_.reserve(specs.size());
        metas_.reserve(specs.size());
        std::vector<std::pair<ViewMetaKey, ViewMetaEntry>> to_reg;
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& r = records[i];
            size_t sr_idx = 0;
            while (sr_idx < sub_ranges_.size() &&
                   !(r.data_offset >= sub_ranges_[sr_idx].offset &&
                     r.data_offset + r.data_nbytes <= sub_ranges_[sr_idx].offset + sub_ranges_[sr_idx].length)) {
                ++sr_idx;
            }
            if (sr_idx >= sub_ranges_.size()) {
                release();
                return false;
            }
            TensorView tv;
            tv.buffer   = sub_ranges_[sr_idx].mtl_buffer;
            tv.offset   = r.data_offset - sub_ranges_[sr_idx].offset;
            tv.nbytes   = r.data_nbytes;
            tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + r.data_offset;
            tv.dtype    = DType::U8;
            tv.shape    = {static_cast<int64_t>(r.N), static_cast<int64_t>(r.K)};
            const TileKind rk = static_cast<TileKind>(r.kind);
            const TileMeta tm{rk, r.exp_base0, r.exp_base1};
            switch (rk) {
                case TileKind::TILE272: ++cnt_272; break;
                case TileKind::TILE544: ++cnt_544; break;
                case TileKind::TILE288: ++cnt_288; break;
                case TileKind::TILE576: ++cnt_576; break;
            }
            if (is_packed_kind(rk)) {
                const uintptr_t bptr = reinterpret_cast<uintptr_t>((__bridge const void*)tv.buffer);
                to_reg.emplace_back(ViewMetaKey{bptr, tv.offset}, ViewMetaEntry{tv.nbytes, tm});
            }
            views_.emplace(specs[i].key, std::move(tv));
            metas_.emplace(specs[i].key, tm);
        }
        if (!to_reg.empty()) {
            auto& reg = view_meta_registry();
            std::unique_lock<std::shared_mutex> lk(reg.mtx);
            registered_keys_.reserve(to_reg.size());
            for (const auto& [k, v] : to_reg) {
                reg.map[k] = v;
                registered_keys_.push_back(RegisteredKey{k.buf, k.offset});
            }
        }

        region_       = std::move(region);
        file_size_    = fsz;
        mapped_bytes_ = tot_mapped;
        cache_path_   = path;
        ready_        = true;
    }

    std::fprintf(stderr,
                 "[tile-cache] Active MAP_SHARED cache: %.2f GiB "
                 "(%zu entries: %zu T272, %zu T544, %zu T288, %zu T576, %zu MTLBuffer%s)\n",
                 double(mapped_bytes_) / (1024.0 * 1024.0 * 1024.0), views_.size(),
                 cnt_272, cnt_544, cnt_288, cnt_576,
                 sub_ranges_.size(), sub_ranges_.size() == 1 ? "" : "s");
    return true;
}

bool TileQ4Cache::open_or_build_from_gguf(id device_id, const GgufFile& gguf,
                                          const std::vector<TileSpec>& specs, bool prefetch_now,
                                          bool allow_lossy_q4) {
    release();
    if (!allow_lossy_q4) {
        throw std::runtime_error(
            "Refusing silent lossy 4-bit re-quantization of GGUF weights; pass --allow-lossy-q4 to opt in");
    }
    if (specs.empty() || !gguf.valid()) return false;
    if (options::get_bool(options::OptionId::NoTileCache, false)) {
        return false;
    }

    const std::string cache_dir = resolve_cache_dir();
    if (cache_dir.empty()) return false;
    std::error_code ec;
    fs::create_directories(cache_dir, ec);
    if (ec) return false;

    std::vector<ShardFingerprint> shards;
    shards.reserve(gguf.shards().size());
    for (const auto& sm : gguf.shards()) {
        shards.push_back(ShardFingerprint{
            sm.path, fs::path(sm.path).filename().string(),
            sm.file_size, sm.mtime_sec, sm.mtime_nsec, sm.ino
        });
    }

    uint64_t fp_lo = 0, fp_hi = 0;
    std::string hex16;
    compute_fingerprint(shards, specs, fp_lo, fp_hi, hex16, "GGUF_V1", /*allow_packed_sb=*/false);

    const std::string path = cache_dir + "/tileq4_gguf_" + hex16 + ".bin";
    const std::string lock_path = path + ".lock";
    const size_t page_size = static_cast<size_t>(getpagesize());

    std::vector<TileEntryRecord> records;
    size_t fsz = 0;
    ScopedFd cache_fd;

    bool valid = validate_existing_cache(path, fp_lo, fp_hi, specs, page_size, records, fsz, cache_fd,
                                         allow_lossy_q4, /*allow_packed_sb=*/false);
    if (!valid) {
        ScopedFd lfd(open(lock_path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW, 0600));
        if (lfd.fd < 0) return false;
        if (!flock_retry(lfd.fd, LOCK_EX)) return false;
        try {
            valid = validate_existing_cache(path, fp_lo, fp_hi, specs, page_size, records, fsz, cache_fd,
                                            allow_lossy_q4, /*allow_packed_sb=*/false);
            if (!valid) {
                valid = build_gguf_cache_file(path, gguf, specs, fp_lo, fp_hi, page_size, records, fsz, cache_fd);
            }
        } catch (...) {
            (void)flock_retry(lfd.fd, LOCK_UN);
            throw;
        }
        (void)flock_retry(lfd.fd, LOCK_UN);
    }
    if (!valid || cache_fd.fd < 0) return false;

    @autoreleasepool {
        id<MTLDevice> device = (id<MTLDevice>)device_id;
        struct stat cst{};
        if (fstat(cache_fd.fd, &cst) != 0 || !S_ISREG(cst.st_mode) ||
            cst.st_size <= 0 || static_cast<size_t>(cst.st_size) != fsz) {
            return false;
        }
        const size_t aligned_sz = align_up(fsz, page_size);
        void* ptr = mmap(nullptr, aligned_sz, PROT_READ, MAP_SHARED, cache_fd.fd, 0);
        if (ptr == MAP_FAILED) return false;
        auto region = std::make_shared<MmapRegion>(ptr, aligned_sz);

        if (prefetch_now) {
            advise_tile_readahead(cache_fd.fd, fsz, device);
        }
        cache_fd.reset();

        const size_t raw_max = static_cast<size_t>([device maxBufferLength]);
        const size_t max_buf = (raw_max >= page_size) ? (raw_max & ~(page_size - 1u)) : raw_max;

        size_t cur_lo = records[0].data_offset;
        size_t cur_hi = align_up(records[0].data_offset + records[0].data_nbytes, page_size);
        std::vector<std::pair<size_t, size_t>> ranges;
        for (size_t i = 1; i < records.size(); ++i) {
            const size_t r_lo = records[i].data_offset;
            const size_t r_hi = align_up(records[i].data_offset + records[i].data_nbytes, page_size);
            if (max_buf > 0 && (r_hi - cur_lo) > max_buf) {
                ranges.emplace_back(cur_lo, cur_hi);
                cur_lo = r_lo;
                cur_hi = r_hi;
            } else {
                cur_hi = std::max(cur_hi, r_hi);
            }
        }
        ranges.emplace_back(cur_lo, cur_hi);

        sub_ranges_.reserve(ranges.size());
        size_t tot_mapped = 0;
        for (const auto& [r_lo, r_hi] : ranges) {
            const size_t r_len = r_hi - r_lo;
            id<MTLBuffer> buf = make_nocopy_tile_buffer(device, region, r_lo, r_len);
            if (buf == nil) {
                release();
                return false;
            }
            sub_ranges_.push_back(MappedSubRange{r_lo, r_len, buf});
            tot_mapped += r_len;
        }

        views_.reserve(specs.size());
        metas_.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& r = records[i];
            size_t sr_idx = 0;
            while (sr_idx < sub_ranges_.size() &&
                   !(r.data_offset >= sub_ranges_[sr_idx].offset &&
                     r.data_offset + r.data_nbytes <= sub_ranges_[sr_idx].offset + sub_ranges_[sr_idx].length)) {
                ++sr_idx;
            }
            if (sr_idx >= sub_ranges_.size()) {
                release();
                return false;
            }
            TensorView tv;
            tv.buffer   = sub_ranges_[sr_idx].mtl_buffer;
            tv.offset   = r.data_offset - sub_ranges_[sr_idx].offset;
            tv.nbytes   = r.data_nbytes;
            tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + r.data_offset;
            tv.dtype    = DType::U8;
            tv.shape    = {static_cast<int64_t>(r.N), static_cast<int64_t>(r.K)};
            views_.emplace(specs[i].key, std::move(tv));
            metas_.emplace(specs[i].key, TileMeta{static_cast<TileKind>(r.kind), r.exp_base0, r.exp_base1});
        }

        region_       = std::move(region);
        file_size_    = fsz;
        mapped_bytes_ = tot_mapped;
        cache_path_   = path;
        ready_        = true;
    }

    std::fprintf(stderr, "[tile-cache] Active MAP_SHARED GGUF->TileQ4 cache: %.2f GiB (%zu entries, %zu MTLBuffer%s)\n",
                 double(mapped_bytes_) / (1024.0 * 1024.0 * 1024.0), views_.size(),
                 sub_ranges_.size(), sub_ranges_.size() == 1 ? "" : "s");
    return true;
}

TensorView TileQ4Cache::get(const std::string& key) const {
    auto it = views_.find(key);
    if (it == views_.end()) {
        throw std::runtime_error("TileQ4Cache: missing key '" + key + "'");
    }
    return it->second;
}

TileMeta TileQ4Cache::meta(const std::string& key) const {
    auto it = metas_.find(key);
    if (it == metas_.end()) {
        throw std::runtime_error("TileQ4Cache: missing meta key '" + key + "'");
    }
    return it->second;
}

bool TileQ4Cache::lookup_view_meta(const TensorView& tv, TileMeta& out) noexcept {
    if (tv.buffer == nil || tv.nbytes == 0u) return false;
    const uintptr_t bptr = reinterpret_cast<uintptr_t>((__bridge const void*)tv.buffer);
    auto& reg = view_meta_registry();
    std::shared_lock<std::shared_mutex> lk(reg.mtx);
    auto it = reg.map.find(ViewMetaKey{bptr, tv.offset});
    if (it == reg.map.end() || it->second.nbytes != tv.nbytes) return false;
    out = it->second.meta;
    return true;
}

std::vector<id> TileQ4Cache::mtl_buffers() const {
    std::vector<id> out;
    out.reserve(sub_ranges_.size());
    for (const auto& sr : sub_ranges_) {
        if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
    }
    return out;
}

std::string TileQ4Cache::detect_key_prefix(const std::string& model_dir, const std::string& suffix,
                                           const std::vector<std::string>& candidates) {
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    if (fs::exists(index_path)) {
        try {
            Json idx = parse_json(read_file_to_string(index_path));
            if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                const auto& wm = idx["weight_map"];
                for (const auto& c : candidates) {
                    if (wm.contains(c + suffix)) return c;
                }
            }
        } catch (...) {}
    }
    const std::vector<std::string> shards = list_model_shards(model_dir);
    for (const auto& sp : shards) {
        ScopedFd fd(open(sp.c_str(), O_RDONLY));
        if (fd.fd < 0) continue;
        struct stat st{};
        if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(uint64_t))) {
            continue;
        }
        const uint64_t fsz = static_cast<uint64_t>(st.st_size);
        uint64_t hdr_len = 0;
        if (pread(fd.fd, &hdr_len, sizeof(hdr_len), 0) != static_cast<ssize_t>(sizeof(hdr_len))) continue;
        if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || hdr_len > fsz - sizeof(uint64_t)) continue;
        std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
        if (pread(fd.fd, hdr_str.data(), static_cast<size_t>(hdr_len), 8) != static_cast<ssize_t>(hdr_len)) continue;
        try {
            Json hdr = parse_json(hdr_str);
            if (!hdr.is_object()) continue;
            for (const auto& c : candidates) {
                if (hdr.contains(c + suffix)) return c;
            }
        } catch (...) {}
    }
    return "";
}

} // namespace mi
