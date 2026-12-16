// ============================================================================
// fast_lmhead_cache.mm — Zero-Calibration AMX Cache Builder + Zero-Copy Loader
// + Runtime-Loaded Metal 3.0 FastLmHeadEncoder
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonDigest.h>

#include "fast_lmhead_cache.hpp"
#include "json.hpp"
#include "options.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace fs = std::filesystem;

namespace mi {

struct FastLmHeadMmapOwner {
    void*  ptr  = nullptr;
    size_t size = 0;

    FastLmHeadMmapOwner() = default;
    FastLmHeadMmapOwner(void* p, size_t s) : ptr(p), size(s) {}
    ~FastLmHeadMmapOwner() {
        if (ptr && ptr != MAP_FAILED && size > 0) {
            madvise(ptr, size, MADV_DONTNEED);
            munmap(ptr, size);
        }
    }
    FastLmHeadMmapOwner(const FastLmHeadMmapOwner&) = delete;
    FastLmHeadMmapOwner& operator=(const FastLmHeadMmapOwner&) = delete;
};

namespace {

constexpr uint64_t kMaxHeaderBytes = 100ull * 1024ull * 1024ull;

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) { if (fd >= 0) close(fd); fd = f; }
};

struct RawTensorLoc {
    std::string          shard_path;
    size_t               byte_offset = 0;
    size_t               nbytes      = 0;
    DType                dtype       = DType::UNKNOWN;
    std::vector<int64_t> shape;
};

struct ShardFingerprint {
    std::string path;
    std::string basename;
    uint64_t    size       = 0;
    int64_t     mtime_sec  = 0;
    int64_t     mtime_nsec = 0;
};

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline bool is_power_of_two(uint32_t x) noexcept {
    return x != 0u && (x & (x - 1u)) == 0u;
}

inline uint32_t resolve_num_threads(uint32_t requested, uint32_t work_items) noexcept {
    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t cap = (requested > 0u) ? requested : std::min<uint32_t>(hw, 12u);
    return std::max<uint32_t>(1u, std::min<uint32_t>(cap, std::max<uint32_t>(1u, work_items / 64u)));
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    __fp16 v = 0;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

inline uint16_t f32_to_fp16(float f) noexcept {
    if (!std::isfinite(f)) f = 0.0f;
    const float clamped = std::clamp(f, -65504.0f, 65504.0f);
    __fp16 v = static_cast<__fp16>(clamped);
    uint16_t h = 0u;
    std::memcpy(&h, &v, 2);
    return h;
}

DType local_parse_dtype(const std::string& s) noexcept {
    if (s == "F32")     return DType::F32;
    if (s == "F16")     return DType::F16;
    if (s == "BF16")    return DType::BF16;
    if (s == "U32")     return DType::U32;
    if (s == "I32")     return DType::I32;
    if (s == "U8")      return DType::U8;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    return DType::UNKNOWN;
}

std::string local_read_file_string(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    ifs.seekg(0, std::ios::end);
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || static_cast<uint64_t>(sz) > kMaxHeaderBytes) return {};
    ifs.seekg(0, std::ios::beg);
    std::string out(static_cast<size_t>(sz), '\0');
    ifs.read(out.data(), sz);
    return ifs ? out : std::string{};
}

bool pread_all(int fd, void* dst, size_t nbytes, off_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        const ssize_t r = pread(fd, p + done, chunk, off + static_cast<off_t>(done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_all(int fd, const void* src, size_t nbytes, off_t off) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        const ssize_t w = pwrite(fd, p + done, chunk, off + static_cast<off_t>(done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

std::string resolve_cache_dir(const std::string& override_dir) {
    if (!override_dir.empty()) return override_dir;
    if (auto env = options::get_string(options::OptionId::TileCacheDir); env.has_value() && !env->empty()) {
        return *env;
    }
    if (auto home = options::get_string(options::OptionId::Home); home.has_value() && !home->empty()) {
        return *home + "/.cache/mometal";
    }
    return {};
}

std::vector<std::string> list_model_shards(const std::string& model_dir) {
    std::vector<std::string> files;
    std::error_code ec;
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    if (fs::is_regular_file(index_path, ec) && !ec) {
        try {
            Json idx = parse_json(local_read_file_string(index_path));
            if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                std::set<std::string> uniq;
                for (const auto& [k, v] : idx["weight_map"].as_object()) {
                    if (!v.is_string()) continue;
                    const std::string rel = v.as_string();
                    if (rel.empty() || rel.front() == '/' || rel.find("..") != std::string::npos) continue;
                    uniq.insert(rel);
                }
                for (const auto& rel : uniq) {
                    const std::string full = model_dir + "/" + rel;
                    if (fs::exists(full, ec) && !ec) files.push_back(full);
                    ec.clear();
                }
            }
        } catch (...) {
            files.clear();
        }
    }
    ec.clear();
    if (files.empty() && fs::is_directory(model_dir, ec) && !ec) {
        for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) { ec.clear(); continue; }
            const std::string name = entry.path().filename().string();
            if (name.size() > 12u && name.compare(name.size() - 12u, 12u, ".safetensors") == 0 &&
                name.find("mtp") == std::string::npos) {
                files.push_back(entry.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    }
    return files;
}

bool parse_shard_header(const std::string& shard_path,
                        std::unordered_map<std::string, RawTensorLoc>& out_map) {
    ScopedFd fd(open(shard_path.c_str(), O_RDONLY));
    if (fd.fd < 0) return false;
    uint64_t hlen = 0;
    if (!pread_all(fd.fd, &hlen, 8, 0) || hlen == 0 || hlen > kMaxHeaderBytes) return false;
    std::string hstr(static_cast<size_t>(hlen), '\0');
    if (!pread_all(fd.fd, hstr.data(), static_cast<size_t>(hlen), 8)) return false;

    try {
        Json hdr = parse_json(hstr);
        if (!hdr.is_object()) return false;
        const size_t data_base = 8u + static_cast<size_t>(hlen);
        for (const auto& [k, v] : hdr.as_object()) {
            if (k == "__metadata__" || !v.is_object()) continue;
            if (!v.contains("dtype") || !v.contains("data_offsets") || !v.contains("shape")) continue;
            const auto& offs = v["data_offsets"].as_array();
            if (offs.size() != 2) continue;
            const int64_t s_i = offs[0].as_int(-1);
            const int64_t e_i = offs[1].as_int(-1);
            if (s_i < 0 || e_i < s_i) continue;
            const size_t s = static_cast<size_t>(s_i);
            const size_t e = static_cast<size_t>(e_i);
            RawTensorLoc loc;
            loc.shard_path  = shard_path;
            loc.byte_offset = data_base + s;
            loc.nbytes      = e - s;
            loc.dtype       = local_parse_dtype(v["dtype"].as_string());
            for (const auto& dim : v["shape"].as_array()) {
                loc.shape.push_back(dim.as_int());
            }
            out_map.emplace(k, std::move(loc));
        }
    } catch (...) {
        return false;
    }
    return true;
}

const RawTensorLoc* find_tensor_loc(const std::unordered_map<std::string, RawTensorLoc>& tmap,
                                    const std::string& key) {
    if (key.empty()) return nullptr;
    auto it = tmap.find(key);
    if (it != tmap.end()) return &it->second;
    static constexpr const char kLmPfx[] = "language_model.";
    static constexpr size_t     kLmLen   = sizeof(kLmPfx) - 1u;
    if (key.size() > kLmLen && key.compare(0u, kLmLen, kLmPfx) == 0) {
        it = tmap.find(key.substr(kLmLen));
        if (it != tmap.end()) return &it->second;
    } else {
        it = tmap.find(std::string(kLmPfx) + key);
        if (it != tmap.end()) return &it->second;
    }
    return nullptr;
}

struct ShardMmapPool {
    struct Entry {
        void*  ptr  = nullptr;
        size_t size = 0u;
    };
    std::unordered_map<std::string, Entry> maps;

    ~ShardMmapPool() {
        for (auto& [k, e] : maps) {
            if (e.ptr && e.ptr != MAP_FAILED && e.size > 0u) {
                madvise(e.ptr, e.size, MADV_DONTNEED);
                munmap(e.ptr, e.size);
            }
        }
    }

    const uint8_t* view(const RawTensorLoc& loc, size_t rel_off = 0u, size_t nbytes = 0u) {
        if (rel_off > loc.nbytes || nbytes > loc.nbytes - rel_off) return nullptr;
        auto it = maps.find(loc.shard_path);
        if (it == maps.end()) {
            struct stat st{};
            if (stat(loc.shard_path.c_str(), &st) != 0 || st.st_size <= 0) return nullptr;
            const size_t sz = static_cast<size_t>(st.st_size);
            ScopedFd fd(open(loc.shard_path.c_str(), O_RDONLY));
            if (fd.fd < 0) return nullptr;
            void* p = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd.fd, 0);
            if (p == MAP_FAILED) return nullptr;
            it = maps.emplace(loc.shard_path, Entry{p, sz}).first;
        }
        const size_t off = loc.byte_offset + rel_off;
        const size_t len = (nbytes > 0u) ? nbytes : (loc.nbytes - rel_off);
        if (off > it->second.size || len > it->second.size - off) return nullptr;
        return reinterpret_cast<const uint8_t*>(it->second.ptr) + off;
    }
};

inline float load_scalar_from_bytes(const uint8_t* p, DType dt) noexcept {
    if (dt == DType::BF16) {
        uint16_t u = 0u;
        std::memcpy(&u, p, 2);
        return bf16_to_f32(u);
    }
    if (dt == DType::F16) {
        uint16_t u = 0u;
        std::memcpy(&u, p, 2);
        return fp16_to_f32(u);
    }
    float f = 0.0f;
    std::memcpy(&f, p, 4);
    return f;
}

// Multi-threaded zero-copy Q4_G64 dequantization directly from mmap'd shard bytes!
void dequant_q4_bytes_mt(const uint8_t* W, const uint8_t* S, const uint8_t* B,
                         DType s_dt, DType b_dt,
                         float* out, uint32_t R, uint32_t K, uint32_t nthr = 0u) {
    const size_t row_wb = static_cast<size_t>(K >> 3u) * 4u;
    const uint32_t KG   = K >> 6u;
    const size_t s_eb   = (s_dt == DType::F32) ? 4u : 2u;
    const size_t b_eb   = (b_dt == DType::F32) ? 4u : 2u;
    const size_t row_sb = static_cast<size_t>(KG) * s_eb;
    const size_t row_bb = static_cast<size_t>(KG) * b_eb;
    const bool fast_bf16 = (s_dt == DType::BF16 && b_dt == DType::BF16);
    const uint32_t nt = resolve_num_threads(nthr, R);

    auto run_range = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t* wr = W + static_cast<size_t>(r) * row_wb;
            const uint8_t* sr = S + static_cast<size_t>(r) * row_sb;
            const uint8_t* br = B + static_cast<size_t>(r) * row_bb;
            float* dst = out + static_cast<size_t>(r) * K;
            for (uint32_t g = 0u; g < KG; ++g) {
                float sc, bi;
                if (fast_bf16) {
                    uint16_t su = 0u, bu = 0u;
                    std::memcpy(&su, sr + static_cast<size_t>(g) * 2u, 2);
                    std::memcpy(&bu, br + static_cast<size_t>(g) * 2u, 2);
                    sc = bf16_to_f32(su);
                    bi = bf16_to_f32(bu);
                } else {
                    sc = load_scalar_from_bytes(sr + static_cast<size_t>(g) * s_eb, s_dt);
                    bi = load_scalar_from_bytes(br + static_cast<size_t>(g) * b_eb, b_dt);
                }
                float* dg = dst + g * 64u;
                const uint8_t* wg = wr + static_cast<size_t>(g) * 32u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    uint32_t u = 0u;
                    std::memcpy(&u, wg + w * 4u, 4);
                    float* d8 = dg + w * 8u;
                    d8[0] = static_cast<float>( u         & 0xFu) * sc + bi;
                    d8[1] = static_cast<float>((u >>  4u) & 0xFu) * sc + bi;
                    d8[2] = static_cast<float>((u >>  8u) & 0xFu) * sc + bi;
                    d8[3] = static_cast<float>((u >> 12u) & 0xFu) * sc + bi;
                    d8[4] = static_cast<float>((u >> 16u) & 0xFu) * sc + bi;
                    d8[5] = static_cast<float>((u >> 20u) & 0xFu) * sc + bi;
                    d8[6] = static_cast<float>((u >> 24u) & 0xFu) * sc + bi;
                    d8[7] = static_cast<float>((u >> 28u) & 0xFu) * sc + bi;
                }
            }
        }
    };
    if (nt <= 1u) {
        run_range(0u, R);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(R) * ti) / nt);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(R) * (ti + 1u)) / nt);
        ts.emplace_back(run_range, r0, r1);
    }
    for (auto& t : ts) t.join();
}

void compute_fingerprint(const std::vector<ShardFingerprint>& shards,
                         const FastLmHeadSpec& spec,
                         FastLmHeadStage1Format fmt,
                         uint32_t r,
                         uint8_t out_fp[32],
                         std::string& out_hex16) {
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

    feed(kFastLmHeadMagic, sizeof(kFastLmHeadMagic));
    feed(&kFastLmHeadVersion, sizeof(kFastLmHeadVersion));
    const uint32_t fmt_u = static_cast<uint32_t>(fmt);
    feed(&fmt_u, sizeof(fmt_u));
    feed(&r, sizeof(r));
    feed_str("fast_lmhead_wtonly_hadamard_v1");

    feed_str(spec.model_tag);
    feed_str(spec.lm_head_prefix);
    feed_str(spec.final_norm_key);
    feed_str(spec.last_o_proj_prefix);
    feed_str(spec.last_down_prefix);
    feed_str(spec.last_moe_down_prefix);
    feed(&spec.V, sizeof(spec.V));
    feed(&spec.D, sizeof(spec.D));
    feed(&spec.o_proj_in_dim, sizeof(spec.o_proj_in_dim));
    feed(&spec.down_in_dim, sizeof(spec.down_in_dim));
    feed(&spec.moe_num_sample, sizeof(spec.moe_num_sample));
    feed(&spec.moe_expert_dim, sizeof(spec.moe_expert_dim));
    feed(&spec.moe_top_k, sizeof(spec.moe_top_k));
    feed(&spec.hc_num_streams, sizeof(spec.hc_num_streams));
    feed(&spec.alpha_w, sizeof(spec.alpha_w));
    feed(&spec.hadamard_seed, sizeof(spec.hadamard_seed));

    const uint32_t ns = static_cast<uint32_t>(shards.size());
    feed(&ns, sizeof(ns));
    for (const auto& s : shards) {
        feed_str(s.basename);
        feed(&s.size, sizeof(s.size));
        feed(&s.mtime_sec, sizeof(s.mtime_sec));
        feed(&s.mtime_nsec, sizeof(s.mtime_nsec));
    }

    CC_SHA256_Final(out_fp, &ctx);
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%02x%02x%02x%02x%02x%02x%02x%02x",
                  out_fp[0], out_fp[1], out_fp[2], out_fp[3],
                  out_fp[4], out_fp[5], out_fp[6], out_fp[7]);
    out_hex16.assign(buf, 16);
}

id<MTLBuffer> make_nocopy_buffer(id<MTLDevice> device,
                                 std::shared_ptr<FastLmHeadMmapOwner> owner_in,
                                 size_t length) {
    if (!owner_in || !owner_in->ptr || owner_in->ptr == MAP_FAILED || length == 0u || length > owner_in->size) {
        return nil;
    }
    __block std::shared_ptr<FastLmHeadMmapOwner> owner = std::move(owner_in);
    return [device newBufferWithBytesNoCopy:owner->ptr
                                     length:length
                                    options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                deallocator:^(void*, NSUInteger) {
                                    owner.reset();
                                }];
}

bool open_unique_tmp_file(const std::string& cache_path,
                          size_t total_file_bytes,
                          std::string& out_tmp_path,
                          ScopedFd& out_fd) {
    static std::atomic<uint64_t> g_tmp_seq{0};
    for (int attempt = 0; attempt < 16; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        out_tmp_path = cache_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);
        out_fd.reset(open(out_tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0644));
        if (out_fd.fd >= 0) break;
        if (errno != EEXIST) return false;
    }
    if (out_fd.fd < 0) return false;
#ifdef F_PREALLOCATE
    {
        fstore_t fs_req{};
        fs_req.fst_flags = F_ALLOCATECONTIG;
        fs_req.fst_posmode = F_PEOFPOSMODE;
        fs_req.fst_offset = 0;
        fs_req.fst_length = static_cast<off_t>(total_file_bytes);
        if (fcntl(out_fd.fd, F_PREALLOCATE, &fs_req) == -1) {
            fs_req.fst_flags = F_ALLOCATEALL;
            (void)fcntl(out_fd.fd, F_PREALLOCATE, &fs_req);
        }
    }
#endif
    if (ftruncate(out_fd.fd, static_cast<off_t>(total_file_bytes)) != 0) {
        out_fd.reset();
        unlink(out_tmp_path.c_str());
        return false;
    }
    return true;
}

bool validate_existing_cache(const std::string& cache_path,
                             const uint8_t expected_fp[32],
                             FastLmHeadStage1Format fmt,
                             const FastLmHeadSpec& spec,
                             uint32_t r,
                             size_t vm_page_size,
                             FastLmHeadFileHeader& out_hdr) {
    ScopedFd fd(open(cache_path.c_str(), O_RDONLY | O_NOFOLLOW));
    if (fd.fd < 0) return false;

    struct stat st{};
    if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < static_cast<off_t>(kFastLmHeadPageSize)) {
        return false;
    }
    const size_t fsz = static_cast<size_t>(st.st_size);
    const size_t map_align = std::max<size_t>(kFastLmHeadPageSize, vm_page_size);
    if ((fsz % map_align) != 0u) return false;

    FastLmHeadFileHeader hdr{};
    if (!pread_all(fd.fd, &hdr, sizeof(hdr), 0)) return false;

    const bool is_q2 = (fmt == FastLmHeadStage1Format::Q2_0x3C00);
    const uint64_t exp_vr  = static_cast<uint64_t>(r) * spec.D * 2ull;
    const uint64_t exp_uw  = static_cast<uint64_t>(spec.V) * (r / (is_q2 ? 16u : 8u)) * 4ull;
    const uint64_t exp_us  = static_cast<uint64_t>(spec.V) * (r / 64u) * 2ull;
    const uint64_t exp_ub  = is_q2 ? 0ull : exp_us;

    if (std::memcmp(hdr.magic, kFastLmHeadMagic, sizeof(kFastLmHeadMagic)) != 0 ||
        hdr.version != kFastLmHeadVersion ||
        hdr.format != static_cast<uint32_t>(fmt) ||
        hdr.V != spec.V || hdr.D != spec.D || hdr.r != r ||
        hdr.group_size != 64u ||
        hdr.hadamard_seed != spec.hadamard_seed ||
        hdr.header_bytes != kFastLmHeadPageSize ||
        hdr.sz_vr != exp_vr || hdr.sz_u_w != exp_uw || hdr.sz_u_s != exp_us || hdr.sz_u_b != exp_ub ||
        hdr.total_file_bytes != fsz ||
        std::memcmp(hdr.fingerprint, expected_fp, 32u) != 0) {
        return false;
    }
    if ((hdr.off_vr % kFastLmHeadPageSize) != 0u ||
        (hdr.off_u_w % kFastLmHeadPageSize) != 0u ||
        (hdr.off_u_s % kFastLmHeadPageSize) != 0u ||
        (!is_q2 && (hdr.off_u_b % kFastLmHeadPageSize) != 0u)) {
        return false;
    }
    auto in_bounds = [fsz, hbytes = static_cast<uint64_t>(hdr.header_bytes)](uint64_t off, uint64_t sz) -> bool {
        return off >= hbytes && off <= static_cast<uint64_t>(fsz) &&
               sz <= static_cast<uint64_t>(fsz) - off;
    };
    if (!in_bounds(hdr.off_vr, hdr.sz_vr) ||
        !in_bounds(hdr.off_u_w, hdr.sz_u_w) ||
        !in_bounds(hdr.off_u_s, hdr.sz_u_s) ||
        (!is_q2 && !in_bounds(hdr.off_u_b, hdr.sz_u_b))) {
        return false;
    }

    out_hdr = hdr;
    return true;
}

bool build_cache_file(const std::string& cache_path,
                      const std::vector<ShardFingerprint>& shards,
                      const FastLmHeadSpec& spec,
                      FastLmHeadStage1Format fmt,
                      uint32_t r,
                      const uint8_t fp[32],
                      size_t vm_page_size,
                      FastLmHeadFileHeader& out_hdr,
                      double& out_build_s) {
    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t V = spec.V;
    const uint32_t D = spec.D;
    if (V == 0u || D == 0u || (D % 64u) != 0u || r < 64u || r > D || (r % 64u) != 0u || !is_power_of_two(r)) {
        std::fprintf(stderr, "[fast-lmhead] Invalid geometry V=%u D=%u r=%u\n", V, D, r);
        return false;
    }

    // Parse shard headers only (tiny RAM).
    std::unordered_map<std::string, RawTensorLoc> tmap;
    for (const auto& sh : shards) {
        if (!parse_shard_header(sh.path, tmap)) return false;
    }

    ShardMmapPool mpool;
    const uint32_t nthr = std::min<uint32_t>(12u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));

    // Reusable uninitialized float work buffer (avoids > 1.5 GB of wasted std::vector zero-fill!).
    std::unique_ptr<float[]> work_buf;
    size_t work_cap = 0u;
    auto get_work_buf = [&](size_t elems) -> float* {
        if (elems > work_cap) {
            work_buf = std::make_unique_for_overwrite<float[]>(elems);
            work_cap = elems;
        }
        return work_buf.get();
    };

    // 1. Weight-Only Last-Layer Covariance Sigma_L = diag(gamma)(Wd Wd^T + Wo Wo^T [+ MoE])diag(gamma)
    std::vector<float> gamma(D, 1.0f);
    if (const RawTensorLoc* loc_g = find_tensor_loc(tmap, spec.final_norm_key)) {
        const uint32_t streams = std::max<uint32_t>(1u, spec.hc_num_streams);
        const size_t elems = static_cast<size_t>(streams) * D;
        const size_t eb = (loc_g->dtype == DType::F32) ? 4u : 2u;
        if (loc_g->nbytes == elems * eb) {
            if (const uint8_t* raw_g = mpool.view(*loc_g)) {
                if (streams == 1u) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        gamma[d] = load_scalar_from_bytes(raw_g + static_cast<size_t>(d) * eb, loc_g->dtype);
                    }
                } else {
                    const float inv_s = 1.0f / static_cast<float>(streams);
                    for (uint32_t d = 0u; d < D; ++d) {
                        float ss = 0.0f;
                        for (uint32_t s = 0u; s < streams; ++s) {
                            const float v = load_scalar_from_bytes(
                                raw_g + (static_cast<size_t>(s) * D + d) * eb, loc_g->dtype);
                            ss += v * v;
                        }
                        gamma[d] = std::sqrt(ss * inv_s);
                    }
                }
            }
        }
    }

    auto Sigma = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * D);
    bool has_sigma_l = false;

    auto add_q4_cov = [&](const std::string& pfx, uint32_t in_dim) {
        if (pfx.empty() || in_dim == 0u || (in_dim % 64u) != 0u) return;
        const RawTensorLoc* lw = find_tensor_loc(tmap, pfx + ".weight");
        const RawTensorLoc* ls = find_tensor_loc(tmap, pfx + ".scales");
        const RawTensorLoc* lb = find_tensor_loc(tmap, pfx + ".biases");
        if (!lw || !ls || !lb || lw->dtype != DType::U32) return;
        const size_t exp_wb = static_cast<size_t>(D) * (in_dim / 8u) * 4u;
        const size_t exp_se = static_cast<size_t>(D) * (in_dim / 64u);
        const size_t s_eb = (ls->dtype == DType::F32) ? 4u : 2u;
        const size_t b_eb = (lb->dtype == DType::F32) ? 4u : 2u;
        if (lw->nbytes != exp_wb || ls->nbytes != exp_se * s_eb || lb->nbytes != exp_se * b_eb) return;
        const uint8_t* pw = mpool.view(*lw);
        const uint8_t* ps = mpool.view(*ls);
        const uint8_t* pb = mpool.view(*lb);
        if (!pw || !ps || !pb) return;
        float* Wf = get_work_buf(static_cast<size_t>(D) * in_dim);
        dequant_q4_bytes_mt(pw, ps, pb, ls->dtype, lb->dtype, Wf, D, in_dim, nthr);
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                    static_cast<int>(D), static_cast<int>(in_dim),
                    1.0f, Wf, static_cast<int>(in_dim),
                    has_sigma_l ? 1.0f : 0.0f, Sigma.get(), static_cast<int>(D));
        has_sigma_l = true;
    };

    add_q4_cov(spec.last_down_prefix, spec.down_in_dim);
    add_q4_cov(spec.last_o_proj_prefix, spec.o_proj_in_dim);

    // Optional MoE routed down_proj experts (Qwen4: sample 64 experts in 16-expert chunks, < 0.05s).
    if (!spec.last_moe_down_prefix.empty() && spec.moe_num_sample > 0u &&
        spec.moe_expert_dim > 0u && (spec.moe_expert_dim % 64u) == 0u) {
        const RawTensorLoc* loc_w = find_tensor_loc(tmap, spec.last_moe_down_prefix + ".weight");
        const RawTensorLoc* loc_s = find_tensor_loc(tmap, spec.last_moe_down_prefix + ".scales");
        const RawTensorLoc* loc_b = find_tensor_loc(tmap, spec.last_moe_down_prefix + ".biases");
        if (loc_w && loc_s && loc_b && loc_w->dtype == DType::U32) {
            const uint32_t E_K  = spec.moe_expert_dim;
            const size_t   s_eb = (loc_s->dtype == DType::F32) ? 4u : 2u;
            const size_t   b_eb = (loc_b->dtype == DType::F32) ? 4u : 2u;
            const size_t   e_wb = static_cast<size_t>(D) * (E_K / 8u) * 4u;
            const size_t   e_sb = static_cast<size_t>(D) * (E_K / 64u) * s_eb;
            const size_t   e_bb = static_cast<size_t>(D) * (E_K / 64u) * b_eb;
            const uint32_t avail_e = static_cast<uint32_t>(std::min({
                loc_w->nbytes / e_wb, loc_s->nbytes / e_sb, loc_b->nbytes / e_bb
            }));
            const uint32_t e_use = std::min(spec.moe_num_sample, avail_e);
            const uint8_t* pw = (e_use > 0u) ? mpool.view(*loc_w) : nullptr;
            const uint8_t* ps = (e_use > 0u) ? mpool.view(*loc_s) : nullptr;
            const uint8_t* pb = (e_use > 0u) ? mpool.view(*loc_b) : nullptr;
            if (pw && ps && pb) {
                const uint32_t E_CHUNK = 16u;
                float* eF = get_work_buf(static_cast<size_t>(E_CHUNK) * D * E_K);
                const float moe_alpha = static_cast<float>(std::max(1u, spec.moe_top_k)) / static_cast<float>(e_use);
                for (uint32_t e0 = 0u; e0 < e_use; e0 += E_CHUNK) {
                    const uint32_t ec = std::min(E_CHUNK, e_use - e0);
                    dequant_q4_bytes_mt(pw + e0 * e_wb, ps + e0 * e_sb, pb + e0 * e_bb,
                                        loc_s->dtype, loc_b->dtype, eF, ec * D, E_K, nthr);
                    for (uint32_t ei = 0u; ei < ec; ++ei) {
                        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                                    static_cast<int>(D), static_cast<int>(E_K),
                                    moe_alpha, eF + static_cast<size_t>(ei) * D * E_K, static_cast<int>(E_K),
                                    has_sigma_l ? 1.0f : 0.0f, Sigma.get(), static_cast<int>(D));
                        has_sigma_l = true;
                    }
                }
            }
        }
    }

    double total_trace = 0.0;
    if (has_sigma_l) {
        double trL = 0.0;
        for (uint32_t i = 0u; i < D; ++i) {
            const double gi = static_cast<double>(gamma[i]);
            trL += static_cast<double>(Sigma[static_cast<size_t>(i) * D + i]) * gi * gi;
        }
        if (trL > 1e-12) {
            const float inv_trL = static_cast<float>(1.0 / trL);
            for (uint32_t i = 0u; i < D; ++i) {
                const float gi = gamma[i] * inv_trL;
                float* row = Sigma.get() + static_cast<size_t>(i) * D;
                for (uint32_t j = i; j < D; ++j) row[j] *= gi * gamma[j];
            }
            total_trace += 1.0;
        } else {
            has_sigma_l = false;
        }
    }
    if (!has_sigma_l) {
        std::memset(Sigma.get(), 0, static_cast<size_t>(D) * D * sizeof(float));
    }

    // 2. Zero-copy mmap view of raw Q4 lm_head (eliminates 715 MB calloc + 715 MB pread copy!)
    const RawTensorLoc* loc_hw = find_tensor_loc(tmap, spec.lm_head_prefix + ".weight");
    const RawTensorLoc* loc_hs = find_tensor_loc(tmap, spec.lm_head_prefix + ".scales");
    const RawTensorLoc* loc_hb = find_tensor_loc(tmap, spec.lm_head_prefix + ".biases");
    const size_t exp_hwb = static_cast<size_t>(V) * (D / 8u) * 4u;
    const size_t exp_hse = static_cast<size_t>(V) * (D / 64u);
    if (!loc_hw || !loc_hs || !loc_hb || loc_hw->dtype != DType::U32 || loc_hw->nbytes != exp_hwb) {
        std::fprintf(stderr, "[fast-lmhead] Failed locating lm_head '%s' (V=%u, D=%u)\n",
                     spec.lm_head_prefix.c_str(), V, D);
        return false;
    }
    const size_t hs_eb = (loc_hs->dtype == DType::F32) ? 4u : 2u;
    const size_t hb_eb = (loc_hb->dtype == DType::F32) ? 4u : 2u;
    if (loc_hs->nbytes != exp_hse * hs_eb || loc_hb->nbytes != exp_hse * hb_eb) {
        std::fprintf(stderr, "[fast-lmhead] Scale/bias size mismatch for '%s'\n", spec.lm_head_prefix.c_str());
        return false;
    }
    const uint8_t* hW_ptr = mpool.view(*loc_hw);
    const uint8_t* hS_ptr = mpool.view(*loc_hs);
    const uint8_t* hB_ptr = mpool.view(*loc_hb);
    if (!hW_ptr || !hS_ptr || !hB_ptr) return false;

    // 3. Strided W_lm column mean `mu` + trace-normalized Gram `C_W`
    const uint32_t stride = (V > 32768u) ? 8u : 1u;
    const uint32_t SUB = (V + stride - 1u) / stride;
    float* Wsub = get_work_buf(static_cast<size_t>(SUB) * D);
    std::vector<float> mu(D, 0.0f);
    {
        const size_t row_wb = static_cast<size_t>(D >> 3u) * 4u;
        const uint32_t KG   = D >> 6u;
        const size_t row_sb = static_cast<size_t>(KG) * hs_eb;
        const size_t row_bb = static_cast<size_t>(KG) * hb_eb;
        const bool fast_bf16 = (loc_hs->dtype == DType::BF16 && loc_hb->dtype == DType::BF16);
        const uint32_t nt = resolve_num_threads(nthr, SUB);
        std::vector<std::vector<double>> thr_mu(nt, std::vector<double>(D, 0.0));
        auto deq_sub = [&](uint32_t ti) {
            const uint32_t s0 = static_cast<uint32_t>((static_cast<uint64_t>(SUB) * ti) / nt);
            const uint32_t s1 = static_cast<uint32_t>((static_cast<uint64_t>(SUB) * (ti + 1u)) / nt);
            double* lmu = thr_mu[ti].data();
            for (uint32_t s = s0; s < s1; ++s) {
                const uint32_t row = s * stride;
                const uint8_t* wr = hW_ptr + static_cast<size_t>(row) * row_wb;
                const uint8_t* sr = hS_ptr + static_cast<size_t>(row) * row_sb;
                const uint8_t* br = hB_ptr + static_cast<size_t>(row) * row_bb;
                float* dst = Wsub + static_cast<size_t>(s) * D;
                for (uint32_t g = 0u; g < KG; ++g) {
                    float sc, bi;
                    if (fast_bf16) {
                        uint16_t su = 0u, bu = 0u;
                        std::memcpy(&su, sr + static_cast<size_t>(g) * 2u, 2);
                        std::memcpy(&bu, br + static_cast<size_t>(g) * 2u, 2);
                        sc = bf16_to_f32(su);
                        bi = bf16_to_f32(bu);
                    } else {
                        sc = load_scalar_from_bytes(sr + static_cast<size_t>(g) * hs_eb, loc_hs->dtype);
                        bi = load_scalar_from_bytes(br + static_cast<size_t>(g) * hb_eb, loc_hb->dtype);
                    }
                    float* dg = dst + g * 64u;
                    const uint8_t* wg = wr + static_cast<size_t>(g) * 32u;
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        uint32_t u = 0u;
                        std::memcpy(&u, wg + w * 4u, 4);
                        float* d8 = dg + w * 8u;
                        d8[0] = static_cast<float>( u         & 0xFu) * sc + bi;
                        d8[1] = static_cast<float>((u >>  4u) & 0xFu) * sc + bi;
                        d8[2] = static_cast<float>((u >>  8u) & 0xFu) * sc + bi;
                        d8[3] = static_cast<float>((u >> 12u) & 0xFu) * sc + bi;
                        d8[4] = static_cast<float>((u >> 16u) & 0xFu) * sc + bi;
                        d8[5] = static_cast<float>((u >> 20u) & 0xFu) * sc + bi;
                        d8[6] = static_cast<float>((u >> 24u) & 0xFu) * sc + bi;
                        d8[7] = static_cast<float>((u >> 28u) & 0xFu) * sc + bi;
                    }
                }
                for (uint32_t d = 0u; d < D; ++d) lmu[d] += static_cast<double>(dst[d]);
            }
        };
        if (nt <= 1u) {
            deq_sub(0u);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(nt);
            for (uint32_t ti = 0u; ti < nt; ++ti) ts.emplace_back(deq_sub, ti);
            for (auto& t : ts) t.join();
        }
        const double inv_sub = 1.0 / static_cast<double>(SUB);
        for (uint32_t d = 0u; d < D; ++d) {
            double s = 0.0;
            for (uint32_t ti = 0u; ti < nt; ++ti) s += thr_mu[ti][d];
            mu[d] = static_cast<float>(s * inv_sub);
        }
        auto sub_mu = [&](uint32_t ti) {
            const uint32_t s0 = static_cast<uint32_t>((static_cast<uint64_t>(SUB) * ti) / nt);
            const uint32_t s1 = static_cast<uint32_t>((static_cast<uint64_t>(SUB) * (ti + 1u)) / nt);
            for (uint32_t s = s0; s < s1; ++s) {
                float* row = Wsub + static_cast<size_t>(s) * D;
                for (uint32_t d = 0u; d < D; ++d) row[d] -= mu[d];
            }
        };
        if (nt <= 1u) {
            sub_mu(0u);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(nt);
            for (uint32_t ti = 0u; ti < nt; ++ti) ts.emplace_back(sub_mu, ti);
            for (auto& t : ts) t.join();
        }
    }

    auto Cw = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * D);
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans,
                static_cast<int>(D), static_cast<int>(SUB),
                1.0f, Wsub, static_cast<int>(D),
                0.0f, Cw.get(), static_cast<int>(D));

    double trW = 0.0;
    for (uint32_t i = 0u; i < D; ++i) trW += static_cast<double>(Cw[static_cast<size_t>(i) * D + i]);
    const float w_weight = has_sigma_l ? spec.alpha_w : 1.0f;
    const float w_scale = static_cast<float>(static_cast<double>(w_weight) / (trW + 1e-12));
    for (uint32_t i = 0u; i < D; ++i) {
        float* srow = Sigma.get() + static_cast<size_t>(i) * D;
        const float* crow = Cw.get() + static_cast<size_t>(i) * D;
        for (uint32_t j = i; j < D; ++j) srow[j] += w_scale * crow[j];
    }
    total_trace += static_cast<double>(w_weight);
    Cw.reset();

    // Symmetrize Sigma (upper -> full symmetric matrix for cblas_sgemm).
    for (uint32_t i = 0u; i < D; ++i) {
        for (uint32_t j = i + 1u; j < D; ++j) {
            Sigma[static_cast<size_t>(j) * D + i] = Sigma[static_cast<size_t>(i) * D + j];
        }
    }

    // 4. Top-r eigenvectors via q=2 HMT Randomized Subspace Iteration + Offline Folded FWHT
    const uint32_t L = std::min(D, r + 32u);
    auto Q = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * L);
    auto Y = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * L);
    {
        uint64_t st = 1337ull;
        const size_t nq = static_cast<size_t>(D) * L;
        for (size_t i = 0u; i < nq; ++i) {
            st += 0x9e3779b97f4a7c15ull;
            uint64_t z = st;
            z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
            z ^= (z >> 31u);
            Q[i] = static_cast<float>(static_cast<int64_t>(z >> 40u) - (1ll << 23u)) * (1.0f / static_cast<float>(1u << 23u));
        }
    }
    auto qr_inplace = [&](float* A) -> bool {
        __LAPACK_int m = static_cast<__LAPACK_int>(D);
        __LAPACK_int k = static_cast<__LAPACK_int>(L);
        __LAPACK_int info = 0;
        __LAPACK_int lwork = -1;
        std::vector<float> tau(L);
        float wq1 = 0.0f, wq2 = 0.0f;
        sgeqrf_(&m, &k, A, &m, tau.data(), &wq1, &lwork, &info);
        if (info != 0) return false;
        sorgqr_(&m, &k, &k, A, &m, tau.data(), &wq2, &lwork, &info);
        if (info != 0) return false;
        lwork = static_cast<__LAPACK_int>(std::max(wq1, wq2));
        auto wk = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(lwork));
        sgeqrf_(&m, &k, A, &m, tau.data(), wk.get(), &lwork, &info);
        if (info != 0) return false;
        sorgqr_(&m, &k, &k, A, &m, tau.data(), wk.get(), &lwork, &info);
        return (info == 0);
    };

    for (int it = 0; it < 3; ++it) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(D), static_cast<int>(L), static_cast<int>(D),
                    1.0f, Sigma.get(), static_cast<int>(D),
                    Q.get(), static_cast<int>(D),
                    0.0f, Y.get(), static_cast<int>(D));
        Q.swap(Y);
        if (!qr_inplace(Q.get())) return false;
    }

    // Rayleigh-Ritz: B = Q^T @ (Sigma @ Q)
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(D), static_cast<int>(L), static_cast<int>(D),
                1.0f, Sigma.get(), static_cast<int>(D),
                Q.get(), static_cast<int>(D),
                0.0f, Y.get(), static_cast<int>(D));
    auto Bmat = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(L) * L);
    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                static_cast<int>(L), static_cast<int>(L), static_cast<int>(D),
                1.0f, Q.get(), static_cast<int>(D),
                Y.get(), static_cast<int>(D),
                0.0f, Bmat.get(), static_cast<int>(L));
    std::vector<float> evals(L);
    {
        __LAPACK_int nl = static_cast<__LAPACK_int>(L);
        __LAPACK_int info = 0, lwork = -1, liwork = -1;
        float wq = 0.0f;
        __LAPACK_int iwq = 0;
        char jobz = 'V', uplo = 'U';
        ssyevd_(&jobz, &uplo, &nl, Bmat.get(), &nl, evals.data(), &wq, &lwork, &iwq, &liwork, &info);
        if (info != 0) return false;
        lwork  = static_cast<__LAPACK_int>(wq);
        liwork = iwq;
        auto wk  = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(lwork));
        auto iwk = std::make_unique_for_overwrite<__LAPACK_int[]>(static_cast<size_t>(liwork));
        ssyevd_(&jobz, &uplo, &nl, Bmat.get(), &nl, evals.data(), wk.get(), &lwork, iwk.get(), &liwork, &info);
        if (info != 0) return false;
    }

    // Reorder top-r columns of Bmat in descending eigenvalue order -> ColMajor Z[D, r] == RowMajor [r, D]!
    auto Btop = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(L) * r);
    double cap_tr = 0.0;
    for (uint32_t j = 0u; j < r; ++j) {
        const uint32_t src_col = L - 1u - j;
        cap_tr += std::max(0.0, static_cast<double>(evals[src_col]));
        std::memcpy(Btop.get() + static_cast<size_t>(j) * L,
                    Bmat.get() + static_cast<size_t>(src_col) * L,
                    static_cast<size_t>(L) * sizeof(float));
    }
    auto Z = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * r);
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(D), static_cast<int>(r), static_cast<int>(L),
                1.0f, Q.get(), static_cast<int>(D),
                Btop.get(), static_cast<int>(L),
                0.0f, Z.get(), static_cast<int>(D));
    Sigma.reset();
    Q.reset();
    Y.reset();
    Bmat.reset();
    Btop.reset();

    // Fold orthogonal signed Walsh-Hadamard transform H_r offline into V_r = H_r @ Q_r!
    FastLmHeadCache::fwht_left_rows(Z.get(), r, D, spec.hadamard_seed);

    // Precompute c_mu = V_r @ mu ONCE (length r) to fuse row-centering into Stage-1 packing!
    std::vector<float> c_mu(r, 0.0f);
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                static_cast<int>(r), static_cast<int>(D),
                1.0f, Z.get(), static_cast<int>(D),
                mu.data(), 1, 0.0f, c_mu.data(), 1);

    // 5. Chunked AMX projection U_r = (W_lm - mu) @ V_r^T + multi-threaded Q2 / Q4 pack
    const bool is_q2 = (fmt == FastLmHeadStage1Format::Q2_0x3C00);
    const uint32_t CHUNK = std::min<uint32_t>(16384u, V);
    float* Wchunk = get_work_buf(static_cast<size_t>(CHUNK) * D);
    auto Uchunk = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(CHUNK) * r);
    const size_t out_wb = static_cast<size_t>(V) * (r / (is_q2 ? 16u : 8u)) * 4u;
    const size_t out_sb = static_cast<size_t>(V) * (r / 64u) * 2u;
    auto out_W = std::make_unique_for_overwrite<uint32_t[]>(out_wb / 4u);
    auto out_S = std::make_unique_for_overwrite<uint16_t[]>(out_sb / 2u);
    std::unique_ptr<uint16_t[]> out_B;
    if (!is_q2) out_B = std::make_unique_for_overwrite<uint16_t[]>(out_sb / 2u);

    const size_t h_row_wb = static_cast<size_t>(D >> 3u) * 4u;
    const size_t h_row_sb = static_cast<size_t>(D >> 6u) * hs_eb;
    const size_t h_row_bb = static_cast<size_t>(D >> 6u) * hb_eb;

    for (uint32_t r0 = 0u; r0 < V; r0 += CHUNK) {
        const uint32_t rc = std::min(CHUNK, V - r0);
        dequant_q4_bytes_mt(hW_ptr + static_cast<size_t>(r0) * h_row_wb,
                            hS_ptr + static_cast<size_t>(r0) * h_row_sb,
                            hB_ptr + static_cast<size_t>(r0) * h_row_bb,
                            loc_hs->dtype, loc_hb->dtype,
                            Wchunk, rc, D, nthr);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(rc), static_cast<int>(r), static_cast<int>(D),
                    1.0f, Wchunk, static_cast<int>(D),
                    Z.get(), static_cast<int>(D),
                    0.0f, Uchunk.get(), static_cast<int>(r));
        if (is_q2) {
            FastLmHeadCache::pack_q2_0x3c00(Uchunk.get(), rc, r,
                                            out_W.get() + static_cast<size_t>(r0) * (r / 16u),
                                            out_S.get() + static_cast<size_t>(r0) * (r / 64u),
                                            c_mu.data(), nthr);
        } else {
            FastLmHeadCache::pack_q4_g64(Uchunk.get(), rc, r,
                                         out_W.get() + static_cast<size_t>(r0) * (r / 8u),
                                         out_S.get() + static_cast<size_t>(r0) * (r / 64u),
                                         out_B.get() + static_cast<size_t>(r0) * (r / 64u),
                                         c_mu.data(), nthr);
        }
    }

    // 6. Convert V_r -> FP16 & write atomic 4096B-aligned cache file (total size aligned to vm_page_size!)
    const size_t vr_elems = static_cast<size_t>(r) * D;
    auto Vr_f16 = std::make_unique_for_overwrite<uint16_t[]>(vr_elems);
    for (size_t i = 0u; i < vr_elems; ++i) Vr_f16[i] = f32_to_fp16(Z[i]);

    const size_t sz_vr = vr_elems * 2u;
    const size_t off_vr  = kFastLmHeadPageSize;
    const size_t off_u_w = align_up(off_vr + sz_vr, kFastLmHeadPageSize);
    const size_t off_u_s = align_up(off_u_w + out_wb, kFastLmHeadPageSize);
    const size_t off_u_b = is_q2 ? 0u : align_up(off_u_s + out_sb, kFastLmHeadPageSize);
    const size_t raw_end = is_q2 ? (off_u_s + out_sb) : (off_u_b + out_sb);
    const size_t map_align = std::max<size_t>(kFastLmHeadPageSize, vm_page_size);
    const size_t total_file_bytes = align_up(raw_end, map_align);

    FastLmHeadFileHeader hdr{};
    std::memcpy(hdr.magic, kFastLmHeadMagic, sizeof(kFastLmHeadMagic));
    hdr.version          = kFastLmHeadVersion;
    hdr.format           = static_cast<uint32_t>(fmt);
    hdr.flags            = kFastLmHeadFlagHadamardFolded | kFastLmHeadFlagRowCentered |
                           (has_sigma_l ? kFastLmHeadFlagWeightOnlyCov : 0u);
    hdr.V                = V;
    hdr.D                = D;
    hdr.r                = r;
    hdr.group_size       = 64u;
    hdr.hadamard_seed    = spec.hadamard_seed;
    hdr.alpha_w          = spec.alpha_w;
    hdr.captured_trace   = static_cast<float>(cap_tr / std::max(total_trace, 1e-12));
    hdr.header_bytes     = kFastLmHeadPageSize;
    hdr.reserved0        = 0u;
    hdr.off_vr           = off_vr;
    hdr.sz_vr            = sz_vr;
    hdr.off_u_w          = off_u_w;
    hdr.sz_u_w           = out_wb;
    hdr.off_u_s          = off_u_s;
    hdr.sz_u_s           = out_sb;
    hdr.off_u_b          = off_u_b;
    hdr.sz_u_b           = is_q2 ? 0ull : out_sb;
    hdr.total_file_bytes = total_file_bytes;
    std::memcpy(hdr.fingerprint, fp, 32u);

    std::string tmp_path;
    ScopedFd out_fd;
    if (!open_unique_tmp_file(cache_path, total_file_bytes, tmp_path, out_fd)) return false;
    auto cleanup_tmp = [&]() {
        out_fd.reset();
        unlink(tmp_path.c_str());
    };

    std::vector<uint8_t> hdr_page(kFastLmHeadPageSize, 0u);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));

    if (!pwrite_all(out_fd.fd, hdr_page.data(), hdr_page.size(), 0) ||
        !pwrite_all(out_fd.fd, Vr_f16.get(), sz_vr, static_cast<off_t>(off_vr)) ||
        !pwrite_all(out_fd.fd, out_W.get(), out_wb, static_cast<off_t>(off_u_w)) ||
        !pwrite_all(out_fd.fd, out_S.get(), out_sb, static_cast<off_t>(off_u_s)) ||
        (!is_q2 && !pwrite_all(out_fd.fd, out_B.get(), out_sb, static_cast<off_t>(off_u_b))) ||
        fsync(out_fd.fd) != 0) {
        cleanup_tmp();
        return false;
    }
    out_fd.reset();
    if (rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }

    out_hdr = hdr;
    out_build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[fast-lmhead] Built %.1f MB %s cache (%s, V=%u, D=%u, r=%u, CapTr=%.1f%%) in %.3fs\n",
                 static_cast<double>(total_file_bytes) / 1e6,
                 is_q2 ? "Q2_0x3C00" : "Q4_G64",
                 spec.model_tag.empty() ? "custom" : spec.model_tag.c_str(),
                 V, D, r, 100.0 * static_cast<double>(hdr.captured_trace), out_build_s);
    return true;
}

void compute_universal_fingerprint(const FastLmHeadUniversalSpec& spec,
                                   FastLmHeadStage1Format fmt,
                                   uint32_t r,
                                   uint8_t out_fp[32],
                                   std::string& out_hex16) {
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
    feed(kFastLmHeadMagic, sizeof(kFastLmHeadMagic));
    feed(&kFastLmHeadVersion, sizeof(kFastLmHeadVersion));
    const uint32_t fmt_u = static_cast<uint32_t>(fmt);
    feed(&fmt_u, sizeof(fmt_u));
    feed(&r, sizeof(r));
    feed_str("fast_lmhead_universal_v1");
    feed_str(spec.model_tag);
    feed_str(spec.fingerprint_salt);
    feed(&spec.V, sizeof(spec.V));
    feed(&spec.D, sizeof(spec.D));
    feed(&spec.alpha_w, sizeof(spec.alpha_w));
    feed(&spec.hadamard_seed, sizeof(spec.hadamard_seed));
    const uint32_t ng = static_cast<uint32_t>(spec.final_norm_gamma.size());
    feed(&ng, sizeof(ng));
    if (!spec.final_norm_gamma.empty()) {
        feed(spec.final_norm_gamma.data(), spec.final_norm_gamma.size() * sizeof(float));
    }
    const uint32_t ncm = static_cast<uint32_t>(spec.cov_mats.size());
    feed(&ncm, sizeof(ncm));
    for (const auto& cm : spec.cov_mats) {
        feed(&cm.out_dim, sizeof(cm.out_dim));
        feed(&cm.in_dim, sizeof(cm.in_dim));
        feed(&cm.weight, sizeof(cm.weight));
    }
    CC_SHA256_Final(out_fp, &ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    out_hex16.resize(16u);
    for (size_t i = 0; i < 8u; ++i) {
        out_hex16[2u * i]      = kHex[(out_fp[i] >> 4u) & 0xFu];
        out_hex16[2u * i + 1u] = kHex[out_fp[i] & 0xFu];
    }
}

bool build_universal_cache_file(const std::string& cache_path,
                                const FastLmHeadUniversalSpec& spec,
                                FastLmHeadStage1Format fmt,
                                uint32_t r,
                                const uint8_t fp[32],
                                size_t vm_page_size,
                                FastLmHeadFileHeader& out_hdr,
                                double& out_build_s) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t V = spec.V;
    const uint32_t D = spec.D;
    if (V == 0u || D < 64u || (D % 64u) != 0u || r < 64u || r > D || !is_power_of_two(r) || !spec.lm_head_reader) {
        return false;
    }

    const uint32_t nthr = resolve_num_threads(0u, V);
    std::vector<float> gamma(D, 1.0f);
    if (spec.final_norm_gamma.size() == D) {
        gamma = spec.final_norm_gamma;
    }

    std::unique_ptr<float[]> work_buf;
    size_t work_cap = 0u;
    auto get_work_buf = [&](size_t elems) -> float* {
        if (elems > work_cap) {
            work_buf = std::make_unique_for_overwrite<float[]>(elems);
            work_cap = elems;
        }
        return work_buf.get();
    };

    // 1. Build weight-only residual covariance Sigma_L from supplied last-layer projection readers.
    auto Sigma = std::make_unique<float[]>(static_cast<size_t>(D) * D);
    bool has_sigma_l = false;
    for (const auto& cm : spec.cov_mats) {
        if (cm.out_dim != D || cm.in_dim == 0u || !cm.reader) continue;
        float* Wf = get_work_buf(static_cast<size_t>(D) * cm.in_dim);
        if (!cm.reader(0u, D, Wf)) continue;
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                    static_cast<int>(D), static_cast<int>(cm.in_dim),
                    cm.weight, Wf, static_cast<int>(cm.in_dim),
                    has_sigma_l ? 1.0f : 0.0f, Sigma.get(), static_cast<int>(D));
        has_sigma_l = true;
    }

    double total_trace = 0.0;
    if (has_sigma_l) {
        double trL = 0.0;
        for (uint32_t i = 0u; i < D; ++i) {
            const double gi = static_cast<double>(gamma[i]);
            trL += static_cast<double>(Sigma[static_cast<size_t>(i) * D + i]) * gi * gi;
        }
        if (trL > 1e-12) {
            const float inv_trL = static_cast<float>(1.0 / trL);
            for (uint32_t i = 0u; i < D; ++i) {
                const float gi = gamma[i] * inv_trL;
                float* row = Sigma.get() + static_cast<size_t>(i) * D;
                for (uint32_t j = i; j < D; ++j) row[j] *= gi * gamma[j];
            }
            total_trace += 1.0;
        } else {
            has_sigma_l = false;
        }
    }
    if (!has_sigma_l) {
        std::memset(Sigma.get(), 0, static_cast<size_t>(D) * D * sizeof(float));
    }

    // 2. Strided W_lm column mean `mu` + trace-normalized Gram `C_W` via universal row reader.
    const uint32_t stride = (V > 32768u) ? 8u : 1u;
    const uint32_t SUB = (V + stride - 1u) / stride;
    float* Wsub = get_work_buf(static_cast<size_t>(SUB) * D);
    std::vector<float> mu(D, 0.0f);
    {
        if (stride == 1u) {
            if (!spec.lm_head_reader(0u, V, Wsub)) return false;
        } else {
            const uint32_t BCHUNK = 4096u;
            auto tmp = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(BCHUNK) * D);
            uint32_t dst_s = 0u;
            for (uint32_t r0 = 0u; r0 < V; r0 += BCHUNK) {
                const uint32_t rc = std::min(BCHUNK, V - r0);
                if (!spec.lm_head_reader(r0, rc, tmp.get())) return false;
                for (uint32_t loc = (stride - (r0 % stride)) % stride; loc < rc; loc += stride) {
                    std::memcpy(Wsub + static_cast<size_t>(dst_s++) * D,
                                tmp.get() + static_cast<size_t>(loc) * D,
                                static_cast<size_t>(D) * sizeof(float));
                }
            }
        }
        std::vector<double> acc_mu(D, 0.0);
        for (uint32_t s = 0u; s < SUB; ++s) {
            const float* row = Wsub + static_cast<size_t>(s) * D;
            for (uint32_t d = 0u; d < D; ++d) acc_mu[d] += static_cast<double>(row[d]);
        }
        const double inv_sub = 1.0 / static_cast<double>(SUB);
        for (uint32_t d = 0u; d < D; ++d) mu[d] = static_cast<float>(acc_mu[d] * inv_sub);
        for (uint32_t s = 0u; s < SUB; ++s) {
            float* row = Wsub + static_cast<size_t>(s) * D;
            for (uint32_t d = 0u; d < D; ++d) row[d] -= mu[d];
        }
    }

    auto Cw = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * D);
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans,
                static_cast<int>(D), static_cast<int>(SUB),
                1.0f, Wsub, static_cast<int>(D),
                0.0f, Cw.get(), static_cast<int>(D));

    double trW = 0.0;
    for (uint32_t i = 0u; i < D; ++i) trW += static_cast<double>(Cw[static_cast<size_t>(i) * D + i]);
    const float w_weight = has_sigma_l ? spec.alpha_w : 1.0f;
    const float w_scale = static_cast<float>(static_cast<double>(w_weight) / (trW + 1e-12));
    for (uint32_t i = 0u; i < D; ++i) {
        float* srow = Sigma.get() + static_cast<size_t>(i) * D;
        const float* crow = Cw.get() + static_cast<size_t>(i) * D;
        for (uint32_t j = i; j < D; ++j) srow[j] += w_scale * crow[j];
    }
    total_trace += static_cast<double>(w_weight);
    Cw.reset();

    for (uint32_t i = 0u; i < D; ++i) {
        for (uint32_t j = i + 1u; j < D; ++j) {
            Sigma[static_cast<size_t>(j) * D + i] = Sigma[static_cast<size_t>(i) * D + j];
        }
    }

    // 3. Top-r eigenvectors via q=2 HMT Randomized Subspace Iteration + Offline Folded FWHT
    const uint32_t L = std::min(D, r + 32u);
    auto Q = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * L);
    auto Y = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * L);
    {
        uint64_t st = 1337ull;
        const size_t nq = static_cast<size_t>(D) * L;
        for (size_t i = 0u; i < nq; ++i) {
            st += 0x9e3779b97f4a7c15ull;
            uint64_t z = st;
            z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
            z ^= (z >> 31u);
            Q[i] = static_cast<float>(static_cast<int64_t>(z >> 40u) - (1ll << 23u)) * (1.0f / static_cast<float>(1u << 23u));
        }
    }
    auto qr_inplace = [&](float* A) -> bool {
        __LAPACK_int m = static_cast<__LAPACK_int>(D);
        __LAPACK_int k = static_cast<__LAPACK_int>(L);
        __LAPACK_int info = 0;
        __LAPACK_int lwork = -1;
        std::vector<float> tau(L);
        float wq1 = 0.0f, wq2 = 0.0f;
        sgeqrf_(&m, &k, A, &m, tau.data(), &wq1, &lwork, &info);
        if (info != 0) return false;
        sorgqr_(&m, &k, &k, A, &m, tau.data(), &wq2, &lwork, &info);
        if (info != 0) return false;
        lwork = static_cast<__LAPACK_int>(std::max(wq1, wq2));
        auto wk = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(lwork));
        sgeqrf_(&m, &k, A, &m, tau.data(), wk.get(), &lwork, &info);
        if (info != 0) return false;
        sorgqr_(&m, &k, &k, A, &m, tau.data(), wk.get(), &lwork, &info);
        return (info == 0);
    };

    for (int it = 0; it < 3; ++it) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(D), static_cast<int>(L), static_cast<int>(D),
                    1.0f, Sigma.get(), static_cast<int>(D),
                    Q.get(), static_cast<int>(D),
                    0.0f, Y.get(), static_cast<int>(D));
        Q.swap(Y);
        if (!qr_inplace(Q.get())) return false;
    }

    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(D), static_cast<int>(L), static_cast<int>(D),
                1.0f, Sigma.get(), static_cast<int>(D),
                Q.get(), static_cast<int>(D),
                0.0f, Y.get(), static_cast<int>(D));
    auto Bmat = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(L) * L);
    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                static_cast<int>(L), static_cast<int>(L), static_cast<int>(D),
                1.0f, Q.get(), static_cast<int>(D),
                Y.get(), static_cast<int>(D),
                0.0f, Bmat.get(), static_cast<int>(L));
    std::vector<float> evals(L);
    {
        __LAPACK_int nl = static_cast<__LAPACK_int>(L);
        __LAPACK_int info = 0, lwork = -1, liwork = -1;
        float wq = 0.0f;
        __LAPACK_int iwq = 0;
        char jobz = 'V', uplo = 'U';
        ssyevd_(&jobz, &uplo, &nl, Bmat.get(), &nl, evals.data(), &wq, &lwork, &iwq, &liwork, &info);
        if (info != 0) return false;
        lwork  = static_cast<__LAPACK_int>(wq);
        liwork = iwq;
        auto wk  = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(lwork));
        auto iwk = std::make_unique_for_overwrite<__LAPACK_int[]>(static_cast<size_t>(liwork));
        ssyevd_(&jobz, &uplo, &nl, Bmat.get(), &nl, evals.data(), wk.get(), &lwork, iwk.get(), &liwork, &info);
        if (info != 0) return false;
    }

    auto Btop = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(L) * r);
    double cap_tr = 0.0;
    for (uint32_t j = 0u; j < r; ++j) {
        const uint32_t src_col = L - 1u - j;
        cap_tr += std::max(0.0, static_cast<double>(evals[src_col]));
        std::memcpy(Btop.get() + static_cast<size_t>(j) * L,
                    Bmat.get() + static_cast<size_t>(src_col) * L,
                    static_cast<size_t>(L) * sizeof(float));
    }
    auto Z = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(D) * r);
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(D), static_cast<int>(r), static_cast<int>(L),
                1.0f, Q.get(), static_cast<int>(D),
                Btop.get(), static_cast<int>(L),
                0.0f, Z.get(), static_cast<int>(D));
    Sigma.reset(); Q.reset(); Y.reset(); Bmat.reset(); Btop.reset();

    FastLmHeadCache::fwht_left_rows(Z.get(), r, D, spec.hadamard_seed);

    std::vector<float> c_mu(r, 0.0f);
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                static_cast<int>(r), static_cast<int>(D),
                1.0f, Z.get(), static_cast<int>(D),
                mu.data(), 1, 0.0f, c_mu.data(), 1);

    // 4. Chunked AMX projection U_r = (W_lm - mu) @ V_r^T + multi-threaded Q2 / Q4 pack
    const bool is_q2 = (fmt == FastLmHeadStage1Format::Q2_0x3C00);
    const uint32_t CHUNK = std::min<uint32_t>(16384u, V);
    float* Wchunk = get_work_buf(static_cast<size_t>(CHUNK) * D);
    auto Uchunk = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(CHUNK) * r);
    const size_t out_wb = static_cast<size_t>(V) * (r / (is_q2 ? 16u : 8u)) * 4u;
    const size_t out_sb = static_cast<size_t>(V) * (r / 64u) * 2u;
    auto out_W = std::make_unique_for_overwrite<uint32_t[]>(out_wb / 4u);
    auto out_S = std::make_unique_for_overwrite<uint16_t[]>(out_sb / 2u);
    std::unique_ptr<uint16_t[]> out_B;
    if (!is_q2) out_B = std::make_unique_for_overwrite<uint16_t[]>(out_sb / 2u);

    for (uint32_t r0 = 0u; r0 < V; r0 += CHUNK) {
        const uint32_t rc = std::min(CHUNK, V - r0);
        if (!spec.lm_head_reader(r0, rc, Wchunk)) return false;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(rc), static_cast<int>(r), static_cast<int>(D),
                    1.0f, Wchunk, static_cast<int>(D),
                    Z.get(), static_cast<int>(D),
                    0.0f, Uchunk.get(), static_cast<int>(r));
        if (is_q2) {
            FastLmHeadCache::pack_q2_0x3c00(Uchunk.get(), rc, r,
                                            out_W.get() + static_cast<size_t>(r0) * (r / 16u),
                                            out_S.get() + static_cast<size_t>(r0) * (r / 64u),
                                            c_mu.data(), nthr);
        } else {
            FastLmHeadCache::pack_q4_g64(Uchunk.get(), rc, r,
                                         out_W.get() + static_cast<size_t>(r0) * (r / 8u),
                                         out_S.get() + static_cast<size_t>(r0) * (r / 64u),
                                         out_B.get() + static_cast<size_t>(r0) * (r / 64u),
                                         c_mu.data(), nthr);
        }
    }

    // 5. Write atomic 4096B-aligned cache file
    const size_t vr_elems = static_cast<size_t>(r) * D;
    auto Vr_f16 = std::make_unique_for_overwrite<uint16_t[]>(vr_elems);
    for (size_t i = 0u; i < vr_elems; ++i) Vr_f16[i] = f32_to_fp16(Z[i]);

    const size_t sz_vr = vr_elems * 2u;
    const size_t off_vr  = kFastLmHeadPageSize;
    const size_t off_u_w = align_up(off_vr + sz_vr, kFastLmHeadPageSize);
    const size_t off_u_s = align_up(off_u_w + out_wb, kFastLmHeadPageSize);
    const size_t off_u_b = is_q2 ? 0u : align_up(off_u_s + out_sb, kFastLmHeadPageSize);
    const size_t raw_end = is_q2 ? (off_u_s + out_sb) : (off_u_b + out_sb);
    const size_t map_align = std::max<size_t>(kFastLmHeadPageSize, vm_page_size);
    const size_t total_file_bytes = align_up(raw_end, map_align);

    FastLmHeadFileHeader hdr{};
    std::memcpy(hdr.magic, kFastLmHeadMagic, sizeof(kFastLmHeadMagic));
    hdr.version          = kFastLmHeadVersion;
    hdr.format           = static_cast<uint32_t>(fmt);
    hdr.flags            = kFastLmHeadFlagHadamardFolded | kFastLmHeadFlagRowCentered |
                           (has_sigma_l ? kFastLmHeadFlagWeightOnlyCov : 0u);
    hdr.V                = V;
    hdr.D                = D;
    hdr.r                = r;
    hdr.group_size       = 64u;
    hdr.hadamard_seed    = spec.hadamard_seed;
    hdr.alpha_w          = spec.alpha_w;
    hdr.captured_trace   = static_cast<float>(cap_tr / std::max(total_trace, 1e-12));
    hdr.header_bytes     = kFastLmHeadPageSize;
    hdr.reserved0        = 0u;
    hdr.off_vr           = off_vr;
    hdr.sz_vr            = sz_vr;
    hdr.off_u_w          = off_u_w;
    hdr.sz_u_w           = out_wb;
    hdr.off_u_s          = off_u_s;
    hdr.sz_u_s           = out_sb;
    hdr.off_u_b          = off_u_b;
    hdr.sz_u_b           = is_q2 ? 0ull : out_sb;
    hdr.total_file_bytes = total_file_bytes;
    std::memcpy(hdr.fingerprint, fp, 32u);

    std::string tmp_path;
    ScopedFd out_fd;
    if (!open_unique_tmp_file(cache_path, total_file_bytes, tmp_path, out_fd)) return false;
    auto cleanup_tmp = [&]() {
        out_fd.reset();
        unlink(tmp_path.c_str());
    };

    std::vector<uint8_t> hdr_page(kFastLmHeadPageSize, 0u);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    if (!pwrite_all(out_fd.fd, hdr_page.data(), hdr_page.size(), 0) ||
        !pwrite_all(out_fd.fd, Vr_f16.get(), sz_vr, static_cast<off_t>(off_vr)) ||
        !pwrite_all(out_fd.fd, out_W.get(), out_wb, static_cast<off_t>(off_u_w)) ||
        !pwrite_all(out_fd.fd, out_S.get(), out_sb, static_cast<off_t>(off_u_s)) ||
        (!is_q2 && !pwrite_all(out_fd.fd, out_B.get(), out_sb, static_cast<off_t>(off_u_b))) ||
        fsync(out_fd.fd) != 0) {
        cleanup_tmp();
        return false;
    }
    out_fd.reset();
    if (rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }

    out_hdr = hdr;
    out_build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[fast-lmhead] Built %.1f MB %s universal cache (%s, V=%u, D=%u, r=%u, CapTr=%.1f%%) in %.3fs\n",
                 static_cast<double>(total_file_bytes) / 1e6,
                 is_q2 ? "Q2_0x3C00" : "Q4_G64",
                 spec.model_tag.empty() ? "universal" : spec.model_tag.c_str(),
                 V, D, r, 100.0 * static_cast<double>(hdr.captured_trace), out_build_s);
    return true;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev,
                                          id<MTLLibrary> lib,
                                          const char* fn_name,
                                          uint32_t imm_mask,
                                          bool tg_mult32 = true) {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        std::fprintf(stderr, "[fast-lmhead] Missing Metal kernel: %s\n", fn_name);
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = tg_mult32 ? YES : NO;
    for (uint32_t i = 0u; i < 16u; ++i) {
        if ((imm_mask >> i) & 1u) {
            desc.buffers[i].mutability = MTLMutabilityImmutable;
        }
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
    if (!pso) {
        std::fprintf(stderr, "[fast-lmhead] Pipeline creation failed for %s: %s\n",
                     fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

} // namespace

// ============================================================================
// FastLmHeadCache — Pure CPU Helpers & MAP_SHARED Lifecycle
// ============================================================================

void FastLmHeadCache::fwht_left_rows(float* M, uint32_t r, uint32_t D, uint32_t seed) noexcept {
    if (!M || r == 0u || D == 0u || !is_power_of_two(r)) return;
    uint64_t st = static_cast<uint64_t>(seed);
    for (uint32_t i = 0u; i < r; ++i) {
        st += 0x9e3779b97f4a7c15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
        if ((z ^ (z >> 31u)) & 1ull) {
            float* row = M + static_cast<size_t>(i) * D;
            for (uint32_t d = 0u; d < D; ++d) row[d] = -row[d];
        }
    }
    for (uint32_t len = 1u; len < r; len <<= 1u) {
        for (uint32_t i = 0u; i < r; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                float* a = M + static_cast<size_t>(i + j) * D;
                float* b = M + static_cast<size_t>(i + j + len) * D;
                for (uint32_t d = 0u; d < D; ++d) {
                    const float u = a[d], v = b[d];
                    a[d] = u + v;
                    b[d] = u - v;
                }
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(r));
    const size_t n = static_cast<size_t>(r) * D;
    for (size_t i = 0u; i < n; ++i) M[i] *= inv;
}

void FastLmHeadCache::pack_q2_0x3c00(const float* U, uint32_t rows, uint32_t r,
                                     uint32_t* W_out, uint16_t* S_out,
                                     const float* c_mu, uint32_t nthr) {
    const uint32_t KW = r >> 4u;
    const uint32_t KG = r >> 6u;
    const uint32_t nt = resolve_num_threads(nthr, rows);
    auto run_range = [&](uint32_t r0, uint32_t r1) {
        float tmp[64];
        for (uint32_t row = r0; row < r1; ++row) {
            const float* ur = U + static_cast<size_t>(row) * r;
            uint32_t* wo = W_out + static_cast<size_t>(row) * KW;
            uint16_t* so = S_out + static_cast<size_t>(row) * KG;
            for (uint32_t g = 0u; g < KG; ++g) {
                const float* ug = ur + g * 64u;
                const float* mg = c_mu ? (c_mu + g * 64u) : nullptr;
                float ss = 0.0f;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    float val = mg ? (ug[j] - mg[j]) : ug[j];
                    if (!std::isfinite(val)) val = 0.0f;
                    tmp[j] = val;
                    ss += val * val;
                }
                const float step  = (std::isfinite(ss) && ss >= 0.0f)
                    ? (0.9957f * std::sqrt(ss * (1.0f / 64.0f) + 1e-12f))
                    : (0.9957f * 1e-6f);
                const float inv_s = (std::isfinite(step) && step > 0.0f) ? (1.0f / step) : 0.0f;
                so[g] = f32_to_fp16(4.0f * step);
                for (uint32_t w = 0u; w < 4u; ++w) {
                    const float* u16 = tmp + w * 16u;
                    uint32_t q[16];
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        float v = std::round(u16[j] * inv_s + 1.5f);
                        if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
                        else if (v > 3.0f) v = 3.0f;
                        q[j] = static_cast<uint32_t>(v);
                    }
                    wo[g * 4u + w] =
                        (q[0]  <<  8u) | (q[1]  << 24u) | (q[2]  << 10u) | (q[3]  << 26u) |
                        (q[4]  << 12u) | (q[5]  << 28u) | (q[6]  << 14u) | (q[7]  << 30u) |
                        (q[8]  <<  0u) | (q[9]  << 16u) | (q[10] <<  2u) | (q[11] << 18u) |
                        (q[12] <<  4u) | (q[13] << 20u) | (q[14] <<  6u) | (q[15] << 22u);
                }
            }
        }
    };
    if (nt <= 1u) {
        run_range(0u, rows);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * ti) / nt);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * (ti + 1u)) / nt);
        ts.emplace_back(run_range, r0, r1);
    }
    for (auto& t : ts) t.join();
}

void FastLmHeadCache::pack_q4_g64(const float* U, uint32_t rows, uint32_t r,
                                  uint32_t* W_out, uint16_t* S_out, uint16_t* B_out,
                                  const float* c_mu, uint32_t nthr) {
    const uint32_t KW = r >> 3u;
    const uint32_t KG = r >> 6u;
    const uint32_t nt = resolve_num_threads(nthr, rows);
    auto run_range = [&](uint32_t r0, uint32_t r1) {
        float tmp[64];
        for (uint32_t row = r0; row < r1; ++row) {
            const float* ur = U + static_cast<size_t>(row) * r;
            uint32_t* wo = W_out + static_cast<size_t>(row) * KW;
            uint16_t* so = S_out + static_cast<size_t>(row) * KG;
            uint16_t* bo = B_out + static_cast<size_t>(row) * KG;
            for (uint32_t g = 0u; g < KG; ++g) {
                const float* ug = ur + g * 64u;
                const float* mg = c_mu ? (c_mu + g * 64u) : nullptr;
                float mn = mg ? (ug[0] - mg[0]) : ug[0];
                if (!std::isfinite(mn)) mn = 0.0f;
                float mx = mn;
                tmp[0] = mn;
                for (uint32_t j = 1u; j < 64u; ++j) {
                    float val = mg ? (ug[j] - mg[j]) : ug[j];
                    if (!std::isfinite(val)) val = 0.0f;
                    tmp[j] = val;
                    if (val < mn) mn = val;
                    if (val > mx) mx = val;
                }
                const float span  = mx - mn;
                const float sc    = (std::isfinite(span) && span > 0.0f) ? (span * (1.0f / 15.0f)) : 0.0f;
                const float inv_s = (std::isfinite(sc) && sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                so[g] = f32_to_bf16(sc);
                bo[g] = f32_to_bf16(mn);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const float* u8 = tmp + w * 8u;
                    uint32_t packed = 0u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        float v = std::round((u8[j] - mn) * inv_s);
                        if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
                        else if (v > 15.0f) v = 15.0f;
                        packed |= (static_cast<uint32_t>(v) << (4u * j));
                    }
                    wo[g * 8u + w] = packed;
                }
            }
        }
    };
    if (nt <= 1u) {
        run_range(0u, rows);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * ti) / nt);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(rows) * (ti + 1u)) / nt);
        ts.emplace_back(run_range, r0, r1);
    }
    for (auto& t : ts) t.join();
}

FastLmHeadCache::~FastLmHeadCache() { release(); }

void FastLmHeadCache::release() {
    @autoreleasepool {
        ready_        = false;
        header_       = FastLmHeadFileHeader{};
        view_         = FastLmHeadView{};
        mtl_buffer_   = nil;
        owner_.reset();
        mapped_bytes_ = 0u;
        cache_path_.clear();
        last_build_s_ = 0.0;
    }
}

bool FastLmHeadCache::open_or_build(id device_id,
                                    const std::string& model_dir,
                                    const FastLmHeadSpec& spec,
                                    FastLmHeadMode mode,
                                    const std::string& cache_dir_override) {
    @autoreleasepool {
        release();
        if (!device_id || mode == FastLmHeadMode::Off) return false;
        id<MTLDevice> device = device_id;

        const FastLmHeadStage1Format fmt = fast_lmhead_format(mode);
        uint32_t r = (spec.rank_override > 0u) ? spec.rank_override : fast_lmhead_rank(mode);
        if (r > spec.D) {
            // Clamp down to largest power-of-2 <= D (for small synthetic models)
            uint32_t p2 = 64u;
            while ((p2 << 1u) <= spec.D) p2 <<= 1u;
            r = p2;
        }
        if (r < 64u || !is_power_of_two(r) || (spec.D % 64u) != 0u || spec.V == 0u) {
            return false;
        }

        const size_t vm_page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const std::vector<std::string> shard_paths = list_model_shards(model_dir);
        if (shard_paths.empty()) return false;

        std::vector<ShardFingerprint> shards;
        shards.reserve(shard_paths.size());
        for (const auto& sp : shard_paths) {
            struct stat st{};
            if (stat(sp.c_str(), &st) != 0) return false;
            shards.push_back(ShardFingerprint{
                sp,
                fs::path(sp).filename().string(),
                static_cast<uint64_t>(st.st_size),
                static_cast<int64_t>(st.st_mtimespec.tv_sec),
                static_cast<int64_t>(st.st_mtimespec.tv_nsec)
            });
        }

        uint8_t fp[32] = {};
        std::string hex16;
        compute_fingerprint(shards, spec, fmt, r, fp, hex16);

        const std::string cdir = resolve_cache_dir(cache_dir_override);
        if (cdir.empty()) return false;
        std::error_code ec;
        fs::create_directories(cdir, ec);
        if (ec) return false;

        cache_path_ = cdir + "/lmhead_svd_" + std::string(fast_lmhead_mode_name(mode)) + "_" + hex16 + ".bin";
        const std::string lock_path = cache_path_ + ".lock";
        ScopedFd lock_fd(open(lock_path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW, 0644));
        if (lock_fd.fd < 0) return false;
        while (flock(lock_fd.fd, LOCK_EX) != 0) {
            if (errno != EINTR) return false;
        }
        struct FlockGuard {
            int fd = -1;
            ~FlockGuard() { if (fd >= 0) flock(fd, LOCK_UN); }
        } lock_guard{lock_fd.fd};

        FastLmHeadFileHeader hdr{};
        double build_s = 0.0;
        bool ok = validate_existing_cache(cache_path_, fp, fmt, spec, r, vm_page_size, hdr);
        if (!ok) {
            ok = build_cache_file(cache_path_, shards, spec, fmt, r, fp, vm_page_size, hdr, build_s);
        }
        if (!ok || hdr.total_file_bytes == 0u) return false;

        const size_t fsz = static_cast<size_t>(hdr.total_file_bytes);
        ScopedFd fd(open(cache_path_.c_str(), O_RDONLY | O_NOFOLLOW));
        if (fd.fd < 0) return false;
        struct stat map_st{};
        if (fstat(fd.fd, &map_st) != 0 || !S_ISREG(map_st.st_mode) ||
            map_st.st_size < 0 || static_cast<size_t>(map_st.st_size) != fsz) {
            return false;
        }
        void* ptr = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (ptr == MAP_FAILED) return false;
        fd.reset();
        flock(lock_fd.fd, LOCK_UN);
        lock_guard.fd = -1;
        lock_fd.reset();

        auto owner = std::make_shared<FastLmHeadMmapOwner>(ptr, fsz);
        id<MTLBuffer> mb = make_nocopy_buffer(device, owner, fsz);
        if (!mb) return false;

        auto make_tv = [&](uint64_t off, uint64_t nb, DType dt) -> TensorView {
            TensorView tv;
            if (nb == 0u) return tv;
            tv.buffer   = mb;
            tv.offset   = static_cast<size_t>(off);
            tv.nbytes   = static_cast<size_t>(nb);
            tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + off;
            tv.dtype    = dt;
            return tv;
        };

        const bool is_q2 = (fmt == FastLmHeadStage1Format::Q2_0x3C00);
        FastLmHeadView v{};
        v.Vr     = make_tv(hdr.off_vr,  hdr.sz_vr,  DType::F16);
        v.U_w    = make_tv(hdr.off_u_w, hdr.sz_u_w, DType::U32);
        v.U_s    = make_tv(hdr.off_u_s, hdr.sz_u_s, is_q2 ? DType::F16 : DType::BF16);
        v.U_b    = is_q2 ? TensorView{} : make_tv(hdr.off_u_b, hdr.sz_u_b, DType::BF16);
        v.V      = hdr.V;
        v.D      = hdr.D;
        v.r      = hdr.r;
        v.format = fmt;
        if (!v.valid()) return false;

        header_       = hdr;
        view_         = v;
        mtl_buffer_   = mb;
        owner_        = std::move(owner);
        mapped_bytes_ = fsz;
        last_build_s_ = build_s;
        ready_        = true;
        return true;
    }
}

bool FastLmHeadCache::open_or_build_universal(id device_id,
                                              const FastLmHeadUniversalSpec& spec,
                                              FastLmHeadMode mode,
                                              const std::string& cache_dir_override) {
    @autoreleasepool {
        release();
        if (!device_id || mode == FastLmHeadMode::Off || !spec.lm_head_reader) return false;
        id<MTLDevice> device = device_id;

        const FastLmHeadStage1Format fmt = fast_lmhead_format(mode);
        uint32_t r = (spec.rank_override > 0u) ? spec.rank_override : fast_lmhead_rank(mode);
        if (r > spec.D) {
            uint32_t p2 = 64u;
            while ((p2 << 1u) <= spec.D) p2 <<= 1u;
            r = p2;
        }
        if (r < 64u || !is_power_of_two(r) || (spec.D % 64u) != 0u || spec.V < 64u) {
            return false;
        }

        const size_t vm_page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        uint8_t fp[32] = {};
        std::string hex16;
        compute_universal_fingerprint(spec, fmt, r, fp, hex16);

        const std::string cdir = resolve_cache_dir(cache_dir_override);
        if (cdir.empty()) return false;
        std::error_code ec;
        fs::create_directories(cdir, ec);
        if (ec) return false;

        cache_path_ = cdir + "/lmhead_usvd_" + std::string(fast_lmhead_mode_name(mode)) + "_" + hex16 + ".bin";
        const std::string lock_path = cache_path_ + ".lock";
        ScopedFd lock_fd(open(lock_path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW, 0644));
        if (lock_fd.fd < 0) return false;
        while (flock(lock_fd.fd, LOCK_EX) != 0) {
            if (errno != EINTR) return false;
        }
        struct FlockGuard {
            int fd = -1;
            ~FlockGuard() { if (fd >= 0) flock(fd, LOCK_UN); }
        } lock_guard{lock_fd.fd};

        FastLmHeadSpec vspec{};
        vspec.V = spec.V;
        vspec.D = spec.D;
        vspec.hadamard_seed = spec.hadamard_seed;

        FastLmHeadFileHeader hdr{};
        double build_s = 0.0;
        bool ok = validate_existing_cache(cache_path_, fp, fmt, vspec, r, vm_page_size, hdr);
        if (!ok) {
            ok = build_universal_cache_file(cache_path_, spec, fmt, r, fp, vm_page_size, hdr, build_s);
        }
        if (!ok || hdr.total_file_bytes == 0u) return false;

        const size_t fsz = static_cast<size_t>(hdr.total_file_bytes);
        ScopedFd fd(open(cache_path_.c_str(), O_RDONLY | O_NOFOLLOW));
        if (fd.fd < 0) return false;
        struct stat map_st{};
        if (fstat(fd.fd, &map_st) != 0 || !S_ISREG(map_st.st_mode) ||
            map_st.st_size < 0 || static_cast<size_t>(map_st.st_size) != fsz) {
            return false;
        }
        void* ptr = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (ptr == MAP_FAILED) return false;
        fd.reset();
        flock(lock_fd.fd, LOCK_UN);
        lock_guard.fd = -1;
        lock_fd.reset();

        auto owner = std::make_shared<FastLmHeadMmapOwner>(ptr, fsz);
        id<MTLBuffer> mb = make_nocopy_buffer(device, owner, fsz);
        if (!mb) return false;

        auto make_tv = [&](uint64_t off, uint64_t nb, DType dt) -> TensorView {
            TensorView tv;
            if (nb == 0u) return tv;
            tv.buffer   = mb;
            tv.offset   = static_cast<size_t>(off);
            tv.nbytes   = static_cast<size_t>(nb);
            tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + off;
            tv.dtype    = dt;
            return tv;
        };

        const bool is_q2 = (fmt == FastLmHeadStage1Format::Q2_0x3C00);
        FastLmHeadView v{};
        v.Vr     = make_tv(hdr.off_vr,  hdr.sz_vr,  DType::F16);
        v.U_w    = make_tv(hdr.off_u_w, hdr.sz_u_w, DType::U32);
        v.U_s    = make_tv(hdr.off_u_s, hdr.sz_u_s, is_q2 ? DType::F16 : DType::BF16);
        v.U_b    = is_q2 ? TensorView{} : make_tv(hdr.off_u_b, hdr.sz_u_b, DType::BF16);
        v.V      = hdr.V;
        v.D      = hdr.D;
        v.r      = hdr.r;
        v.format = fmt;
        if (!v.valid()) return false;

        header_       = hdr;
        view_         = v;
        mtl_buffer_   = mb;
        owner_        = std::move(owner);
        mapped_bytes_ = fsz;
        last_build_s_ = build_s;
        ready_        = true;
        return true;
    }
}

std::vector<id> FastLmHeadCache::mtl_buffers() const {
    std::vector<id> out;
    if (mtl_buffer_ != nil) out.push_back(mtl_buffer_);
    return out;
}

// ============================================================================
// FastLmHeadEncoder — Runtime Metal 3.0 Library + Zero-CPU-Sync Command Encoder
// ============================================================================

FastLmHeadEncoder::~FastLmHeadEncoder() { release(); }

void FastLmHeadEncoder::release() {
    @autoreleasepool {
        ready_ = false;
        max_V_ = max_D_ = max_M_ = max_r_ = max_K_ = 0u;

        pso_cast_f32_to_f16_ = nil;
        pso_s0_m1_           = nil;
        pso_s0_mma_splitk_   = nil;
        pso_s0_splitk_red_   = nil;
        pso_s1_q4_m1_        = nil;
        pso_s1_q4_m8_        = nil;
        pso_s1_q4_m16_       = nil;
        pso_s1_q4_t64_       = nil;
        pso_s1_q2_m1_        = nil;
        pso_s1_q2_m16_       = nil;
        pso_s1_q2_t64_       = nil;
        pso_tk_zero_         = nil;
        pso_tk_hist10_       = nil;
        pso_tk_find_cut_     = nil;
        pso_tk_compact_      = nil;
        pso_tk_mask_         = nil;
        pso_act_compact_     = nil;
        pso_fin_indirect_    = nil;
        pso_s2_gather_raw_   = nil;
        pso_s2_sparse_raw_   = nil;
        pso_s2_vhot_raw_     = nil;
        pso_s2_gather_tile_  = nil;
        pso_s2_sparse_tile_  = nil;
        pso_s2_vhot_tile_    = nil;
        pso_reduce_argmax2_  = nil;
        pso_s2_argmax_       = nil;
        pso_tailz_s1_lse_    = nil;
        pso_tailz_finalize_  = nil;

        buf_x_f16_      = nil;
        buf_C_f16_      = nil;
        buf_C_part_     = nil;
        buf_Z_hat_      = nil;
        buf_tg_hist_    = nil;
        buf_g_hist_     = nil;
        buf_cut_meta_   = nil;
        buf_tg_plan_    = nil;
        buf_row_mask_   = nil;
        buf_counters_   = nil;
        buf_active_sp_  = nil;
        buf_active_hot_ = nil;
        buf_ind_sp_     = nil;
        buf_ind_hot_    = nil;
        buf_parts_      = nil;
        buf_cids_       = nil;
        buf_cvals_      = nil;
        buf_tail_parts_ = nil;
        buf_dummy_out_  = nil;
    }
}

bool FastLmHeadEncoder::init(id device_id,
                             const std::string& shader_or_metallib_path,
                             uint32_t max_V,
                             uint32_t max_D,
                             uint32_t max_M,
                             uint32_t max_r,
                             uint32_t max_K) {
    @autoreleasepool {
        release();
        if (!device_id || shader_or_metallib_path.empty()) return false;
        id<MTLDevice> dev = device_id;
        id<MTLLibrary> lib = nil;
        NSError* err = nil;

        const bool is_metallib =
            shader_or_metallib_path.size() >= 9u &&
            shader_or_metallib_path.compare(shader_or_metallib_path.size() - 9u, 9u, ".metallib") == 0;

        if (is_metallib) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:shader_or_metallib_path.c_str()]];
            lib = [dev newLibraryWithURL:url error:&err];
        } else {
            const std::string src = local_read_file_string(shader_or_metallib_path);
            if (src.empty()) {
                std::fprintf(stderr, "[fast-lmhead] Failed to read shader file: %s\n",
                             shader_or_metallib_path.c_str());
                return false;
            }
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_0;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeRelaxed;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            }
            NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
            lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        }

        if (!lib) {
            std::fprintf(stderr, "[fast-lmhead] Failed to load Metal library '%s': %s\n",
                         shader_or_metallib_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        return init_with_library(device_id, lib, max_V, max_D, max_M, max_r, max_K);
    }
}

bool FastLmHeadEncoder::init_with_library(id device_id,
                                          id mtl_library,
                                          uint32_t max_V,
                                          uint32_t max_D,
                                          uint32_t max_M,
                                          uint32_t max_r,
                                          uint32_t max_K) {
    @autoreleasepool {
        release();
        if (!device_id || !mtl_library || max_V == 0u || max_D == 0u ||
            max_M == 0u || max_M > kFastLmHeadMaxM || max_r == 0u || max_K == 0u) {
            return false;
        }
        id<MTLDevice> dev  = device_id;
        id<MTLLibrary> lib = mtl_library;

        pso_cast_f32_to_f16_ = make_pipeline(dev, lib, "fast_lmh_cast_f32_to_f16",        0x0005u, false);
        pso_s0_m1_           = make_pipeline(dev, lib, "fast_lmh_stage0_proj_m1",         0x000Bu, true);
        pso_s0_mma_splitk_   = make_pipeline(dev, lib, "fast_lmh_stage0_proj_mma_splitk", 0x000Bu, true);
        pso_s0_splitk_red_   = make_pipeline(dev, lib, "fast_lmh_stage0_splitk_reduce",   0x0005u, false);
        pso_s1_q4_m1_        = make_pipeline(dev, lib, "fast_lmh_s1_q4_m1",               0x002Fu, true);
        pso_s1_q4_m8_        = make_pipeline(dev, lib, "fast_lmh_s1_q4_mma_m8",           0x002Fu, true);
        pso_s1_q4_m16_       = make_pipeline(dev, lib, "fast_lmh_s1_q4_m16_dual",         0x002Fu, true);
        pso_s1_q4_t64_       = make_pipeline(dev, lib, "fast_lmh_s1_q4_tiled_64x64",      0x002Fu, true);
        pso_s1_q2_m1_        = make_pipeline(dev, lib, "fast_lmh_s1_q2_m1",               0x0017u, true);
        pso_s1_q2_m16_       = make_pipeline(dev, lib, "fast_lmh_s1_q2_m16",              0x0017u, true);
        pso_s1_q2_t64_       = make_pipeline(dev, lib, "fast_lmh_s1_q2_tiled_64x64",      0x0017u, true);
        pso_tk_zero_         = make_pipeline(dev, lib, "fast_lmh_topk_zero_state",        0x0004u, false);
        pso_tk_hist10_       = make_pipeline(dev, lib, "fast_lmh_topk_hist10",            0x0005u, true);
        pso_tk_find_cut_     = make_pipeline(dev, lib, "fast_lmh_topk_find_cut",          0x0011u, true);
        pso_tk_compact_      = make_pipeline(dev, lib, "fast_lmh_topk_compact_per_tok",   0x0017u, true);
        pso_tk_mask_         = make_pipeline(dev, lib, "fast_lmh_topk_build_row_mask",    0x0017u, true);
        pso_act_compact_     = make_pipeline(dev, lib, "fast_lmh_compact_active_rows",    0x0011u, false);
        pso_fin_indirect_    = make_pipeline(dev, lib, "fast_lmh_finalize_indirect",      0x0009u, false);
        pso_s2_gather_raw_   = make_pipeline(dev, lib, "fast_lmh_s2_gather_per_tok_raw",  0x009Fu, true);
        pso_s2_sparse_raw_   = make_pipeline(dev, lib, "fast_lmh_s2_row_inv_sparse_raw",  0x011Fu, true);
        pso_s2_vhot_raw_     = make_pipeline(dev, lib, "fast_lmh_s2_row_inv_vhot_mma64_raw", 0x011Fu, true);
        pso_s2_gather_tile_  = make_pipeline(dev, lib, "fast_lmh_s2_gather_per_tok_tile", 0x0027u, true);
        pso_s2_sparse_tile_  = make_pipeline(dev, lib, "fast_lmh_s2_row_inv_sparse_tile", 0x0047u, true);
        pso_s2_vhot_tile_    = make_pipeline(dev, lib, "fast_lmh_s2_row_inv_vhot_mma64_tile", 0x0047u, true);
        pso_reduce_argmax2_  = make_pipeline(dev, lib, "fast_lmh_reduce_argmax2",         0x0011u, true);
        pso_s2_argmax_       = make_pipeline(dev, lib, "fast_lmh_s2_compact_argmax",      0x0047u, true);
        pso_tailz_s1_lse_    = make_pipeline(dev, lib, "fast_lmh_tailz_s1_lse",           0x000Bu, true);
        pso_tailz_finalize_  = make_pipeline(dev, lib, "fast_lmh_tailz_finalize",         0x013Fu, true);

        if (!pso_cast_f32_to_f16_ || !pso_s0_m1_ || !pso_s0_mma_splitk_ || !pso_s0_splitk_red_ ||
            !pso_s1_q4_m1_ || !pso_s1_q4_m8_ || !pso_s1_q4_m16_ || !pso_s1_q4_t64_ ||
            !pso_s1_q2_m1_ || !pso_s1_q2_m16_ || !pso_s1_q2_t64_ ||
            !pso_tk_zero_ || !pso_tk_hist10_ || !pso_tk_find_cut_ || !pso_tk_compact_ ||
            !pso_tk_mask_ || !pso_act_compact_ || !pso_fin_indirect_ ||
            !pso_s2_gather_raw_ || !pso_s2_sparse_raw_ || !pso_s2_vhot_raw_ ||
            !pso_s2_gather_tile_ || !pso_s2_sparse_tile_ || !pso_s2_vhot_tile_ ||
            !pso_reduce_argmax2_ || !pso_s2_argmax_ || !pso_tailz_s1_lse_ || !pso_tailz_finalize_) {
            release();
            return false;
        }

        const MTLResourceOptions opt = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        auto mk = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:std::max<size_t>(bytes, 64u) options:opt];
        };

        const uint32_t max_words    = (max_M + 31u) >> 5u;
        const bool     need_row_inv = (max_M >= 5u);
        const uint32_t min_tgs_v    = std::max<uint32_t>(1u, (max_V + 32767u) / 32768u);
        const uint32_t hi_tgs_x     = std::min<uint32_t>(32u, std::max<uint32_t>(16u, min_tgs_v));
        const size_t   max_tg_slots = std::max<size_t>(
            static_cast<size_t>(std::min<uint32_t>(max_M, 8u)) * 32u,
            static_cast<size_t>(max_M) * hi_tgs_x
        );

        buf_x_f16_      = mk(static_cast<size_t>(max_M) * max_D * 2u);
        buf_C_f16_      = mk(static_cast<size_t>(max_M) * max_r * 2u);
        buf_C_part_     = mk((max_M > 1u) ? (8ull * max_M * max_r * 4u) : 64u);
        buf_Z_hat_      = mk(static_cast<size_t>(max_M) * max_V * 2u);
        buf_tg_hist_    = mk(max_tg_slots * 1024u * 2u);
        buf_g_hist_     = mk(static_cast<size_t>(max_M) * 1024u * 4u);
        buf_cut_meta_   = mk(static_cast<size_t>(max_M) * 16u);
        buf_tg_plan_    = mk(max_tg_slots * 8u);
        buf_row_mask_   = mk(need_row_inv ? (static_cast<size_t>(max_V) * max_words * 4u) : 64u);
        buf_counters_   = mk((2u + max_M) * 4u);
        buf_active_sp_  = mk(need_row_inv ? (static_cast<size_t>(max_V) * sizeof(FastLmHeadActiveRow)) : 64u);
        buf_active_hot_ = mk(need_row_inv ? (static_cast<size_t>(max_V) * sizeof(FastLmHeadActiveRow)) : 64u);
        buf_ind_sp_     = mk(64u);
        buf_ind_hot_    = mk(64u);
        buf_parts_      = mk(static_cast<size_t>(std::min<uint32_t>(max_M, 4u)) * ((max_K + 3u) / 4u) * sizeof(FastLmHeadArgmaxOut));
        buf_cids_       = mk(static_cast<size_t>(max_M) * max_K * 4u);
        buf_cvals_      = mk(static_cast<size_t>(max_M) * max_K * 4u);
        buf_tail_parts_ = mk(max_tg_slots * 16u);
        buf_dummy_out_  = mk(static_cast<size_t>(max_M) * 32u);

        if (!buf_x_f16_ || !buf_C_f16_ || !buf_C_part_ || !buf_Z_hat_ ||
            !buf_tg_hist_ || !buf_g_hist_ || !buf_cut_meta_ || !buf_tg_plan_ ||
            !buf_row_mask_ || !buf_counters_ || !buf_active_sp_ || !buf_active_hot_ ||
            !buf_ind_sp_ || !buf_ind_hot_ || !buf_parts_ || !buf_cids_ || !buf_cvals_ ||
            !buf_tail_parts_ || !buf_dummy_out_) {
            release();
            return false;
        }

        max_V_ = max_V;
        max_D_ = max_D;
        max_M_ = max_M;
        max_r_ = max_r;
        max_K_ = max_K;
        ready_ = true;
        return true;
    }
}

std::vector<id> FastLmHeadEncoder::scratch_buffers() const {
    std::vector<id> out;
    for (id b : {buf_x_f16_, buf_C_f16_, buf_C_part_, buf_Z_hat_,
                 buf_tg_hist_, buf_g_hist_, buf_cut_meta_, buf_tg_plan_,
                 buf_row_mask_, buf_counters_, buf_active_sp_, buf_active_hot_,
                 buf_ind_sp_, buf_ind_hot_, buf_parts_, buf_cids_, buf_cvals_,
                 buf_tail_parts_, buf_dummy_out_}) {
        if (b != nil) out.push_back(b);
    }
    return out;
}

void FastLmHeadEncoder::encode_argmax(id enc,
                                      const FastLmHeadView& stage1,
                                      id x_buf, size_t x_off,
                                      uint32_t M,
                                      const TensorView& native_w,
                                      const TensorView& native_s,
                                      const TensorView& native_b,
                                      id out_argmax_u32_buf, size_t out_argmax_off,
                                      id out_max_val_f32_buf, size_t out_max_val_off,
                                      uint32_t K_sh,
                                      bool x_is_f32) const {
    NativeLmHeadView nh{};
    nh.W = native_w;
    nh.S = native_s;
    nh.B = native_b;
    nh.V = stage1.V;
    nh.D = stage1.D;
    encode_argmax(enc, stage1, nh, x_buf, x_off, M,
                  out_argmax_u32_buf, out_argmax_off,
                  out_max_val_f32_buf, out_max_val_off,
                  K_sh, x_is_f32);
}

void FastLmHeadEncoder::encode_argmax(id enc,
                                      const FastLmHeadView& stage1,
                                      const NativeLmHeadView& native_head,
                                      id x_buf, size_t x_off,
                                      uint32_t M,
                                      id out_argmax_u32_buf, size_t out_argmax_off,
                                      id out_max_val_f32_buf, size_t out_max_val_off,
                                      uint32_t K_sh,
                                      bool x_is_f32) const {
    const uint32_t eff_K = (K_sh > 0u)
        ? K_sh
        : fast_lmhead_default_k(
              (stage1.format == FastLmHeadStage1Format::Q2_0x3C00)
                  ? ((stage1.r >= 1024u) ? FastLmHeadMode::HqQ2 : FastLmHeadMode::SlcQ2)
                  : ((stage1.r >= 512u)  ? FastLmHeadMode::HqQ4 : FastLmHeadMode::SlcQ4),
              stage1.D);
    encode_core(enc, stage1, native_head, x_buf, x_off, M, eff_K,
                buf_cids_, 0u, buf_cvals_, 0u,
                out_argmax_u32_buf, out_argmax_off,
                out_max_val_f32_buf, out_max_val_off,
                nil, 0u,
                FastLmHeadTailMode::Truncated, 1.0f,
                nil, 0u, nil, 0u,
                x_is_f32);
}

void FastLmHeadEncoder::encode_shortlist_logits(id enc,
                                                const FastLmHeadView& stage1,
                                                const NativeLmHeadView& native_head,
                                                id x_buf, size_t x_off,
                                                uint32_t M,
                                                uint32_t K_sh,
                                                id out_ids_u32_buf, size_t out_ids_off,
                                                id out_vals_f32_buf, size_t out_vals_off,
                                                id out_tail_lse_f32_buf, size_t out_tail_lse_off,
                                                FastLmHeadTailMode tail_mode,
                                                float temperature,
                                                id out_tail_meta_buf, size_t out_tail_meta_off,
                                                id out_argmax_u32_buf, size_t out_argmax_off,
                                                id out_max_val_f32_buf, size_t out_max_val_off,
                                                id out_counts_u32_buf, size_t out_counts_off,
                                                bool x_is_f32) const {
    encode_core(enc, stage1, native_head, x_buf, x_off, M, K_sh,
                out_ids_u32_buf, out_ids_off, out_vals_f32_buf, out_vals_off,
                out_argmax_u32_buf, out_argmax_off,
                out_max_val_f32_buf, out_max_val_off,
                out_counts_u32_buf, out_counts_off,
                tail_mode, temperature,
                out_tail_lse_f32_buf, out_tail_lse_off,
                out_tail_meta_buf, out_tail_meta_off,
                x_is_f32);
}

void FastLmHeadEncoder::encode_shortlist_logits(id enc,
                                                const FastLmHeadView& stage1,
                                                id x_buf, size_t x_off,
                                                uint32_t M,
                                                uint32_t K_sh,
                                                const TensorView& native_w,
                                                const TensorView& native_s,
                                                const TensorView& native_b,
                                                id out_ids_u32_buf, size_t out_ids_off,
                                                id out_vals_f32_buf, size_t out_vals_off,
                                                id out_tail_lse_f32_buf, size_t out_tail_lse_off,
                                                FastLmHeadTailMode tail_mode,
                                                float temperature,
                                                id out_tail_meta_buf, size_t out_tail_meta_off,
                                                id out_argmax_u32_buf, size_t out_argmax_off,
                                                id out_max_val_f32_buf, size_t out_max_val_off,
                                                id out_counts_u32_buf, size_t out_counts_off,
                                                bool x_is_f32) const {
    NativeLmHeadView nh{};
    nh.W = native_w;
    nh.S = native_s;
    nh.B = native_b;
    nh.V = stage1.V;
    nh.D = stage1.D;
    encode_shortlist_logits(enc, stage1, nh, x_buf, x_off, M, K_sh,
                            out_ids_u32_buf, out_ids_off, out_vals_f32_buf, out_vals_off,
                            out_tail_lse_f32_buf, out_tail_lse_off, tail_mode, temperature,
                            out_tail_meta_buf, out_tail_meta_off,
                            out_argmax_u32_buf, out_argmax_off,
                            out_max_val_f32_buf, out_max_val_off,
                            out_counts_u32_buf, out_counts_off, x_is_f32);
}

void FastLmHeadEncoder::encode_core(id enc_id,
                                    const FastLmHeadView& stage1,
                                    const NativeLmHeadView& native_head,
                                    id x_buf, size_t x_off,
                                    uint32_t M,
                                    uint32_t K_sh_in,
                                    id out_ids_u32_buf, size_t out_ids_off,
                                    id out_vals_f32_buf, size_t out_vals_off,
                                    id out_argmax_u32_buf, size_t out_argmax_off,
                                    id out_max_val_f32_buf, size_t out_max_val_off,
                                    id out_counts_u32_buf, size_t out_counts_off,
                                    FastLmHeadTailMode tail_mode,
                                    float temperature,
                                    id out_tail_lse_f32_buf, size_t out_tail_lse_off,
                                    id out_tail_meta_buf, size_t out_tail_meta_off,
                                    bool x_is_f32) const {
    if (!ready_ || !enc_id || !stage1.valid() || !native_head.valid() || !x_buf) return;
    if (M == 0u || M > max_M_ || stage1.V > max_V_ || stage1.D > max_D_ || stage1.r > max_r_) return;

    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t V     = stage1.V;
    const uint32_t D     = stage1.D;
    const uint32_t r_dim = stage1.r;
    const uint32_t K_sh  = std::clamp<uint32_t>(K_sh_in > 0u ? K_sh_in : 4096u, 1u, std::min(max_K_, V));
    const bool     is_q2 = (stage1.format == FastLmHeadStage1Format::Q2_0x3C00);
    const bool     use_row_inv = (M >= 5u);
    const uint32_t words = (M + 31u) >> 5u;
    const uint32_t vhot_thr = (M >= 32u) ? 8u : 999u;
    const uint32_t min_tgs  = std::max<uint32_t>(1u, (V + 32767u) / 32768u);
    const uint32_t n_tg_x   = std::min<uint32_t>(32u, (M <= 8u) ? std::max<uint32_t>(32u, min_tgs)
                                                                : std::max<uint32_t>(16u, min_tgs));

    id<MTLBuffer> cids_buf  = out_ids_u32_buf  ? out_ids_u32_buf  : buf_cids_;
    const size_t  cids_off  = out_ids_u32_buf  ? out_ids_off      : 0u;
    id<MTLBuffer> cvals_buf = out_vals_f32_buf ? out_vals_f32_buf : buf_cvals_;
    const size_t  cvals_off = out_vals_f32_buf ? out_vals_off     : 0u;

    // Step 0: Optional FP32 -> FP16 cast
    id<MTLBuffer> x_f16_buf = x_buf;
    size_t        x_f16_off = x_off;
    if (x_is_f32) {
        const uint32_t cnt = M * D;
        [enc setComputePipelineState:pso_cast_f32_to_f16_];
        [enc setBuffer:x_buf      offset:x_off       atIndex:0];
        [enc setBuffer:buf_x_f16_ offset:0           atIndex:1];
        [enc setBytes:&cnt        length:sizeof(cnt) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        x_f16_buf = buf_x_f16_;
        x_f16_off = 0u;
    }

    // Step 1: Stage-0 Projection C[M, r] = X[M, D] @ V_r^T
    if (M == 1u) {
        FastLmHeadQmmParams qp0{1u, r_dim, D, 0u};
        [enc setComputePipelineState:pso_s0_m1_];
        [enc setBuffer:stage1.Vr.buffer offset:stage1.Vr.offset atIndex:0];
        [enc setBuffer:x_f16_buf        offset:x_f16_off        atIndex:1];
        [enc setBuffer:buf_C_f16_       offset:0                atIndex:2];
        [enc setBytes:&qp0              length:sizeof(qp0)      atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((r_dim + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const uint32_t k_split = std::min<uint32_t>((M <= 32u) ? 8u : 4u, std::max<uint32_t>(1u, D / 64u));
        FastLmHeadQmmParams qp0{M, r_dim, D, k_split};
        [enc setComputePipelineState:pso_s0_mma_splitk_];
        [enc setBuffer:stage1.Vr.buffer offset:stage1.Vr.offset atIndex:0];
        [enc setBuffer:x_f16_buf        offset:x_f16_off        atIndex:1];
        [enc setBuffer:buf_C_part_      offset:0                atIndex:2];
        [enc setBytes:&qp0              length:sizeof(qp0)      atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((r_dim + 31u) / 32u, (M + 31u) / 32u, k_split)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pso_s0_splitk_red_];
        [enc setBuffer:buf_C_part_ offset:0           atIndex:0];
        [enc setBuffer:buf_C_f16_  offset:0           atIndex:1];
        [enc setBytes:&qp0         length:sizeof(qp0) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(M * r_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 2: Stage-1 Approximate Logits Z_hat[M, V] (FP16) — zero BM=64 padding waste for any M!
    auto encode_s1_slice = [&](uint32_t m_off, uint32_t m_cnt) {
        const size_t c_off = static_cast<size_t>(m_off) * r_dim * 2u;
        const size_t z_off = static_cast<size_t>(m_off) * V * 2u;
        FastLmHeadQmmParams qp1{m_cnt, V, r_dim, 0u};
        if (!is_q2) {
            if (m_cnt == 1u) {
                const uint32_t rpt = (r_dim == 256u) ? 16u : ((r_dim == 512u) ? 8u : 4u);
                [enc setComputePipelineState:pso_s1_q4_m1_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + rpt - 1u) / rpt, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (m_cnt <= 8u) {
                [enc setComputePipelineState:pso_s1_q4_m8_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (m_cnt <= 32u) {
                [enc setComputePipelineState:pso_s1_q4_m16_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, (m_cnt + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_s1_q4_t64_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (m_cnt + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            if (m_cnt == 1u) {
                const uint32_t rpt = (r_dim == 512u) ? 16u : ((r_dim == 1024u) ? 8u : 4u);
                [enc setComputePipelineState:pso_s1_q2_m1_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:2];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:3];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + rpt - 1u) / rpt, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (m_cnt <= 32u) {
                [enc setComputePipelineState:pso_s1_q2_m16_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:2];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:3];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, (m_cnt + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_s1_q2_t64_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:2];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:3];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (m_cnt + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
    };

    const uint32_t m_full64 = (M / 64u) * 64u;
    const uint32_t m_rem    = M - m_full64;
    if (m_full64 > 0u && m_rem >= 1u && m_rem <= 32u) {
        encode_s1_slice(0u, m_full64);
        encode_s1_slice(m_full64, m_rem);
    } else {
        encode_s1_slice(0u, M);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 3: Deterministic 10-Bit FP16 Radix Top-K
    const float safe_T = (temperature > 1e-5f) ? temperature : 1.0f;
    FastLmHeadTopkParams tp{};
    tp.M        = M;
    tp.V        = V;
    tp.K        = K_sh;
    tp.words    = words;
    tp.vhot_thr = vhot_thr;
    tp.n_tg_x   = n_tg_x;
    tp.inv_T    = 1.0f / safe_T;
    tp.flags    = use_row_inv ? 1u : 0u;

    if (use_row_inv) {
        const uint32_t z_n = std::max(V * words, 2u + M);
        [enc setComputePipelineState:pso_tk_zero_];
        [enc setBuffer:buf_row_mask_ offset:0          atIndex:0];
        [enc setBuffer:buf_counters_ offset:0          atIndex:1];
        [enc setBytes:&tp            length:sizeof(tp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(z_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc setComputePipelineState:pso_tk_hist10_];
    [enc setBuffer:buf_Z_hat_   offset:0          atIndex:0];
    [enc setBuffer:buf_tg_hist_ offset:0          atIndex:1];
    [enc setBytes:&tp           length:sizeof(tp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:pso_tk_find_cut_];
    [enc setBuffer:buf_tg_hist_  offset:0          atIndex:0];
    [enc setBuffer:buf_g_hist_   offset:0          atIndex:1];
    [enc setBuffer:buf_cut_meta_ offset:0          atIndex:2];
    [enc setBuffer:buf_tg_plan_  offset:0          atIndex:3];
    [enc setBytes:&tp            length:sizeof(tp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (!use_row_inv) {
        [enc setComputePipelineState:pso_tk_compact_];
        [enc setBuffer:buf_Z_hat_    offset:0          atIndex:0];
        [enc setBuffer:buf_cut_meta_ offset:0          atIndex:1];
        [enc setBuffer:buf_tg_plan_  offset:0          atIndex:2];
        [enc setBuffer:cids_buf      offset:cids_off   atIndex:3];
        [enc setBytes:&tp            length:sizeof(tp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:pso_tk_mask_];
        [enc setBuffer:buf_Z_hat_    offset:0          atIndex:0];
        [enc setBuffer:buf_cut_meta_ offset:0          atIndex:1];
        [enc setBuffer:buf_tg_plan_  offset:0          atIndex:2];
        [enc setBuffer:buf_row_mask_ offset:0          atIndex:3];
        [enc setBytes:&tp            length:sizeof(tp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:pso_act_compact_];
        [enc setBuffer:buf_row_mask_   offset:0          atIndex:0];
        [enc setBuffer:buf_active_sp_  offset:0          atIndex:1];
        [enc setBuffer:buf_active_hot_ offset:0          atIndex:2];
        [enc setBuffer:buf_counters_   offset:0          atIndex:3];
        [enc setBytes:&tp              length:sizeof(tp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:pso_fin_indirect_];
        [enc setBuffer:buf_counters_ offset:0          atIndex:0];
        [enc setBuffer:buf_ind_sp_   offset:0          atIndex:1];
        [enc setBuffer:buf_ind_hot_  offset:0          atIndex:2];
        [enc setBytes:&tp            length:sizeof(tp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 4: Exact Stage-2 Refinement (Raw Q4 OR Tile288/Tile272)
    const bool use_tile = native_head.use_tile();
    const uint32_t s2_extra = use_tile
        ? (native_head.tile_is_272 ? (0x100u | (native_head.tile_exp_base & 0xFFu)) : 0u)
        : ((((native_head.W.offset & 15u) == 0u) && ((D & 31u) == 0u)) ? 1u : 0u);
    FastLmHeadQmmParams qp2{M, K_sh, D, s2_extra};

    id<MTLBuffer> am_buf  = out_argmax_u32_buf  ? out_argmax_u32_buf  : buf_dummy_out_;
    const size_t  am_off  = out_argmax_u32_buf  ? out_argmax_off      : 0u;
    id<MTLBuffer> mv_buf  = out_max_val_f32_buf ? out_max_val_f32_buf : buf_dummy_out_;
    const size_t  mv_off  = out_max_val_f32_buf ? out_max_val_off     : static_cast<size_t>(max_M_) * 4u;
    id<MTLBuffer> cnt_buf = out_counts_u32_buf  ? out_counts_u32_buf  : buf_dummy_out_;
    const size_t  cnt_off = out_counts_u32_buf  ? out_counts_off      : static_cast<size_t>(max_M_) * 8u;
    const bool    want_am = (out_argmax_u32_buf != nil) || (out_max_val_f32_buf != nil) || (out_counts_u32_buf != nil);

    if (!use_row_inv) {
        const uint32_t n_tg_s2 = (K_sh + 3u) / 4u;
        if (use_tile) {
            [enc setComputePipelineState:pso_s2_gather_tile_];
            [enc setBuffer:native_head.tile.buffer offset:native_head.tile.offset atIndex:0];
            [enc setBuffer:x_f16_buf               offset:x_f16_off               atIndex:1];
            [enc setBuffer:cids_buf                offset:cids_off                atIndex:2];
            [enc setBuffer:cvals_buf               offset:cvals_off               atIndex:3];
            [enc setBuffer:buf_parts_              offset:0                       atIndex:4];
            [enc setBytes:&qp2                     length:sizeof(qp2)             atIndex:5];
        } else {
            [enc setComputePipelineState:pso_s2_gather_raw_];
            [enc setBuffer:native_head.W.buffer offset:native_head.W.offset atIndex:0];
            [enc setBuffer:native_head.S.buffer offset:native_head.S.offset atIndex:1];
            [enc setBuffer:native_head.B.buffer offset:native_head.B.offset atIndex:2];
            [enc setBuffer:x_f16_buf            offset:x_f16_off            atIndex:3];
            [enc setBuffer:cids_buf             offset:cids_off             atIndex:4];
            [enc setBuffer:cvals_buf            offset:cvals_off            atIndex:5];
            [enc setBuffer:buf_parts_           offset:0                    atIndex:6];
            [enc setBytes:&qp2                  length:sizeof(qp2)          atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_s2, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (want_am) {
            FastLmHeadQmmParams qp_am{M, n_tg_s2, K_sh, 0u};
            [enc setComputePipelineState:pso_reduce_argmax2_];
            [enc setBuffer:buf_parts_ offset:0            atIndex:0];
            [enc setBuffer:am_buf     offset:am_off       atIndex:1];
            [enc setBuffer:mv_buf     offset:mv_off       atIndex:2];
            [enc setBuffer:cnt_buf    offset:cnt_off      atIndex:3];
            [enc setBytes:&qp_am      length:sizeof(qp_am) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        if (use_tile) {
            [enc setComputePipelineState:pso_s2_sparse_tile_];
            [enc setBuffer:native_head.tile.buffer offset:native_head.tile.offset atIndex:0];
            [enc setBuffer:x_f16_buf               offset:x_f16_off               atIndex:1];
            [enc setBuffer:buf_active_sp_          offset:0                       atIndex:2];
            [enc setBuffer:buf_counters_           offset:0                       atIndex:3];
            [enc setBuffer:cids_buf                offset:cids_off                atIndex:4];
            [enc setBuffer:cvals_buf               offset:cvals_off               atIndex:5];
            [enc setBytes:&qp2                     length:sizeof(qp2)             atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_sp_ indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_s2_vhot_tile_];
            [enc setBuffer:native_head.tile.buffer offset:native_head.tile.offset atIndex:0];
            [enc setBuffer:x_f16_buf               offset:x_f16_off               atIndex:1];
            [enc setBuffer:buf_active_hot_         offset:0                       atIndex:2];
            [enc setBuffer:buf_counters_           offset:0                       atIndex:3];
            [enc setBuffer:cids_buf                offset:cids_off                atIndex:4];
            [enc setBuffer:cvals_buf               offset:cvals_off               atIndex:5];
            [enc setBytes:&qp2                     length:sizeof(qp2)             atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_hot_ indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_s2_sparse_raw_];
            [enc setBuffer:native_head.W.buffer offset:native_head.W.offset atIndex:0];
            [enc setBuffer:native_head.S.buffer offset:native_head.S.offset atIndex:1];
            [enc setBuffer:native_head.B.buffer offset:native_head.B.offset atIndex:2];
            [enc setBuffer:x_f16_buf            offset:x_f16_off            atIndex:3];
            [enc setBuffer:buf_active_sp_       offset:0                    atIndex:4];
            [enc setBuffer:buf_counters_        offset:0                    atIndex:5];
            [enc setBuffer:cids_buf             offset:cids_off             atIndex:6];
            [enc setBuffer:cvals_buf            offset:cvals_off            atIndex:7];
            [enc setBytes:&qp2                  length:sizeof(qp2)          atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_sp_ indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_s2_vhot_raw_];
            [enc setBuffer:native_head.W.buffer offset:native_head.W.offset atIndex:0];
            [enc setBuffer:native_head.S.buffer offset:native_head.S.offset atIndex:1];
            [enc setBuffer:native_head.B.buffer offset:native_head.B.offset atIndex:2];
            [enc setBuffer:x_f16_buf            offset:x_f16_off            atIndex:3];
            [enc setBuffer:buf_active_hot_      offset:0                    atIndex:4];
            [enc setBuffer:buf_counters_        offset:0                    atIndex:5];
            [enc setBuffer:cids_buf             offset:cids_off             atIndex:6];
            [enc setBuffer:cvals_buf            offset:cvals_off            atIndex:7];
            [enc setBytes:&qp2                  length:sizeof(qp2)          atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:buf_ind_hot_ indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (want_am) {
            [enc setComputePipelineState:pso_s2_argmax_];
            [enc setBuffer:cids_buf      offset:cids_off   atIndex:0];
            [enc setBuffer:cvals_buf     offset:cvals_off  atIndex:1];
            [enc setBuffer:buf_counters_ offset:0          atIndex:2];
            [enc setBuffer:am_buf        offset:am_off     atIndex:3];
            [enc setBuffer:mv_buf        offset:mv_off     atIndex:4];
            [enc setBuffer:cnt_buf       offset:cnt_off    atIndex:5];
            [enc setBytes:&qp2           length:sizeof(qp2) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Step 5: Optional Zero-Extra-DRAM EmpSigMGF Tail-Z Estimator
    const bool want_tail = (tail_mode != FastLmHeadTailMode::Truncated) &&
                           (out_tail_lse_f32_buf != nil || out_tail_meta_buf != nil);
    if (want_tail) {
        [enc setComputePipelineState:pso_tailz_s1_lse_];
        [enc setBuffer:buf_Z_hat_      offset:0          atIndex:0];
        [enc setBuffer:buf_cut_meta_   offset:0          atIndex:1];
        [enc setBuffer:buf_tail_parts_ offset:0          atIndex:2];
        [enc setBytes:&tp              length:sizeof(tp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        id<MTLBuffer> tl_buf = out_tail_lse_f32_buf ? out_tail_lse_f32_buf : buf_dummy_out_;
        const size_t  tl_off = out_tail_lse_f32_buf ? out_tail_lse_off     : static_cast<size_t>(max_M_) * 12u;
        id<MTLBuffer> tm_buf = out_tail_meta_buf    ? out_tail_meta_buf    : buf_dummy_out_;
        const size_t  tm_off = out_tail_meta_buf    ? out_tail_meta_off    : static_cast<size_t>(max_M_) * 16u;

        [enc setComputePipelineState:pso_tailz_finalize_];
        [enc setBuffer:buf_Z_hat_      offset:0          atIndex:0];
        [enc setBuffer:buf_cut_meta_   offset:0          atIndex:1];
        [enc setBuffer:buf_tail_parts_ offset:0          atIndex:2];
        [enc setBuffer:cids_buf        offset:cids_off   atIndex:3];
        [enc setBuffer:cvals_buf       offset:cvals_off  atIndex:4];
        [enc setBuffer:buf_counters_   offset:0          atIndex:5];
        [enc setBuffer:tl_buf          offset:tl_off     atIndex:6];
        [enc setBuffer:tm_buf          offset:tm_off     atIndex:7];
        [enc setBytes:&tp              length:sizeof(tp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void FastLmHeadEncoder::encode_argmax_custom_s2(id enc_id,
                                                const FastLmHeadView& stage1,
                                                id x_buf, size_t x_off,
                                                uint32_t M,
                                                const Stage2Callback& s2_cb,
                                                id out_argmax_u32_buf, size_t out_argmax_off,
                                                id out_max_val_f32_buf, size_t out_max_val_off,
                                                uint32_t K_sh_in,
                                                bool x_is_f32) const {
    if (!ready_ || !enc_id || !stage1.valid() || !x_buf || !s2_cb) return;
    if (M == 0u || M > max_M_ || stage1.V > max_V_ || stage1.D > max_D_ || stage1.r > max_r_) return;

    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t V     = stage1.V;
    const uint32_t D     = stage1.D;
    const uint32_t r_dim = stage1.r;
    const uint32_t def_k = fast_lmhead_default_k(
        (stage1.format == FastLmHeadStage1Format::Q2_0x3C00)
            ? ((stage1.r >= 1024u) ? FastLmHeadMode::HqQ2 : FastLmHeadMode::SlcQ2)
            : ((stage1.r >= 512u)  ? FastLmHeadMode::HqQ4 : FastLmHeadMode::SlcQ4),
        D);
    const uint32_t K_sh  = std::clamp<uint32_t>(K_sh_in > 0u ? K_sh_in : def_k, 1u, std::min(max_K_, V));
    const bool     is_q2 = (stage1.format == FastLmHeadStage1Format::Q2_0x3C00);
    const uint32_t min_tgs = std::max<uint32_t>(1u, (V + 32767u) / 32768u);
    const uint32_t n_tg_x  = std::min<uint32_t>(32u, (M <= 8u) ? std::max<uint32_t>(32u, min_tgs)
                                                               : std::max<uint32_t>(16u, min_tgs));

    // Step 0: Optional FP32 -> FP16 cast
    id<MTLBuffer> x_f16_buf = x_buf;
    size_t        x_f16_off = x_off;
    if (x_is_f32) {
        const uint32_t cnt = M * D;
        [enc setComputePipelineState:pso_cast_f32_to_f16_];
        [enc setBuffer:x_buf      offset:x_off       atIndex:0];
        [enc setBuffer:buf_x_f16_ offset:0           atIndex:1];
        [enc setBytes:&cnt        length:sizeof(cnt) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        x_f16_buf = buf_x_f16_;
        x_f16_off = 0u;
    }

    // Step 1: Stage-0 Projection C[M, r] = X[M, D] @ V_r^T
    if (M == 1u) {
        FastLmHeadQmmParams qp0{1u, r_dim, D, 0u};
        [enc setComputePipelineState:pso_s0_m1_];
        [enc setBuffer:stage1.Vr.buffer offset:stage1.Vr.offset atIndex:0];
        [enc setBuffer:x_f16_buf        offset:x_f16_off        atIndex:1];
        [enc setBuffer:buf_C_f16_       offset:0                atIndex:2];
        [enc setBytes:&qp0              length:sizeof(qp0)      atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((r_dim + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const uint32_t k_split = std::min<uint32_t>((M <= 32u) ? 8u : 4u, std::max<uint32_t>(1u, D / 64u));
        FastLmHeadQmmParams qp0{M, r_dim, D, k_split};
        [enc setComputePipelineState:pso_s0_mma_splitk_];
        [enc setBuffer:stage1.Vr.buffer offset:stage1.Vr.offset atIndex:0];
        [enc setBuffer:x_f16_buf        offset:x_f16_off        atIndex:1];
        [enc setBuffer:buf_C_part_      offset:0                atIndex:2];
        [enc setBytes:&qp0              length:sizeof(qp0)      atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((r_dim + 31u) / 32u, (M + 31u) / 32u, k_split)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pso_s0_splitk_red_];
        [enc setBuffer:buf_C_part_ offset:0           atIndex:0];
        [enc setBuffer:buf_C_f16_  offset:0           atIndex:1];
        [enc setBytes:&qp0         length:sizeof(qp0) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(M * r_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 2: Stage-1 Approximate Logits Z_hat[M, V] (FP16)
    auto encode_s1_slice = [&](uint32_t m_off, uint32_t m_cnt) {
        const size_t c_off = static_cast<size_t>(m_off) * r_dim * 2u;
        const size_t z_off = static_cast<size_t>(m_off) * V * 2u;
        FastLmHeadQmmParams qp1{m_cnt, V, r_dim, 0u};
        if (!is_q2) {
            if (m_cnt == 1u) {
                const uint32_t rpt = (r_dim == 256u) ? 16u : ((r_dim == 512u) ? 8u : 4u);
                [enc setComputePipelineState:pso_s1_q4_m1_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + rpt - 1u) / rpt, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (m_cnt <= 8u) {
                [enc setComputePipelineState:pso_s1_q4_m8_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (m_cnt <= 32u) {
                [enc setComputePipelineState:pso_s1_q4_m16_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, (m_cnt + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_s1_q4_t64_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:stage1.U_b.buffer offset:stage1.U_b.offset atIndex:2];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:3];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:4];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (m_cnt + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            if (m_cnt == 1u) {
                const uint32_t rpt = (r_dim == 512u) ? 16u : ((r_dim == 1024u) ? 8u : 4u);
                [enc setComputePipelineState:pso_s1_q2_m1_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:2];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:3];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + rpt - 1u) / rpt, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (m_cnt <= 32u) {
                [enc setComputePipelineState:pso_s1_q2_m16_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:2];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:3];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, (m_cnt + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_s1_q2_t64_];
                [enc setBuffer:stage1.U_w.buffer offset:stage1.U_w.offset atIndex:0];
                [enc setBuffer:stage1.U_s.buffer offset:stage1.U_s.offset atIndex:1];
                [enc setBuffer:buf_C_f16_        offset:c_off             atIndex:2];
                [enc setBuffer:buf_Z_hat_        offset:z_off             atIndex:3];
                [enc setBytes:&qp1               length:sizeof(qp1)       atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (m_cnt + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
    };
    const uint32_t m_full64 = (M / 64u) * 64u;
    const uint32_t m_rem    = M - m_full64;
    if (m_full64 > 0u && m_rem >= 1u && m_rem <= 32u) {
        encode_s1_slice(0u, m_full64);
        encode_s1_slice(m_full64, m_rem);
    } else {
        encode_s1_slice(0u, M);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 3: Deterministic 10-Bit FP16 Radix Top-K -> buf_cids_[M, K_sh]
    FastLmHeadTopkParams tp{};
    tp.M        = M;
    tp.V        = V;
    tp.K        = K_sh;
    tp.words    = (M + 31u) >> 5u;
    tp.vhot_thr = 999u;
    tp.n_tg_x   = n_tg_x;
    tp.inv_T    = 1.0f;
    tp.flags    = 0u;

    [enc setComputePipelineState:pso_tk_hist10_];
    [enc setBuffer:buf_Z_hat_   offset:0          atIndex:0];
    [enc setBuffer:buf_tg_hist_ offset:0          atIndex:1];
    [enc setBytes:&tp           length:sizeof(tp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:pso_tk_find_cut_];
    [enc setBuffer:buf_tg_hist_  offset:0          atIndex:0];
    [enc setBuffer:buf_g_hist_   offset:0          atIndex:1];
    [enc setBuffer:buf_cut_meta_ offset:0          atIndex:2];
    [enc setBuffer:buf_tg_plan_  offset:0          atIndex:3];
    [enc setBytes:&tp            length:sizeof(tp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:pso_tk_compact_];
    [enc setBuffer:buf_Z_hat_    offset:0          atIndex:0];
    [enc setBuffer:buf_cut_meta_ offset:0          atIndex:1];
    [enc setBuffer:buf_tg_plan_  offset:0          atIndex:2];
    [enc setBuffer:buf_cids_     offset:0          atIndex:3];
    [enc setBytes:&tp            length:sizeof(tp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 4: Caller-supplied universal Stage-2 exact shortlist dot products -> buf_cvals_[M, K_sh]
    s2_cb(enc_id, x_f16_buf, x_f16_off, buf_cids_, buf_cvals_, M, K_sh);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 5: Exact GPU Argmax over [0..K_sh-1] per token row (extra = 0xFFFFFFFFu skips counters[])
    id<MTLBuffer> am_buf  = out_argmax_u32_buf  ? out_argmax_u32_buf  : buf_dummy_out_;
    const size_t  am_off  = out_argmax_u32_buf  ? out_argmax_off      : 0u;
    id<MTLBuffer> mv_buf  = out_max_val_f32_buf ? out_max_val_f32_buf : buf_dummy_out_;
    const size_t  mv_off  = out_max_val_f32_buf ? out_max_val_off     : static_cast<size_t>(max_M_) * 4u;
    id<MTLBuffer> cnt_buf = buf_dummy_out_;
    const size_t  cnt_off = static_cast<size_t>(max_M_) * 8u;

    FastLmHeadQmmParams qp_am{M, K_sh, D, 0xFFFFFFFFu};
    [enc setComputePipelineState:pso_s2_argmax_];
    [enc setBuffer:buf_cids_     offset:0             atIndex:0];
    [enc setBuffer:buf_cvals_    offset:0             atIndex:1];
    [enc setBuffer:buf_counters_ offset:0             atIndex:2];
    [enc setBuffer:am_buf        offset:am_off        atIndex:3];
    [enc setBuffer:mv_buf        offset:mv_off        atIndex:4];
    [enc setBuffer:cnt_buf       offset:cnt_off       atIndex:5];
    [enc setBytes:&qp_am         length:sizeof(qp_am) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace mi
