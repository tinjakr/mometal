#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include "dyn_prec_moe.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "options.hpp"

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
#include <set>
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

constexpr char     kDynMoeMagic[16] = {'M','O','M','E','T','A','L','_','D','Y','N','M','O','E','0','1'};
constexpr uint64_t kDynMoeVersion   = 1ull;
constexpr uint64_t kMaxHeaderBytes  = 100ull * 1024ull * 1024ull;

struct alignas(8) DynMoeHeader {
    char     magic[16];
    uint64_t version;
    uint64_t fp_lo;
    uint64_t fp_hi;
    uint32_t num_layers;
    uint32_t data_start_off;
    uint64_t total_file_bytes;
    uint64_t reserved;
};
static_assert(sizeof(DynMoeHeader) == 64, "DynMoeHeader must be 64 bytes");

struct alignas(8) DynMoeLayerRecord {
    uint64_t off_gu_w2;
    uint64_t off_gu_w4;
    uint64_t off_gu_w6;
    uint64_t off_gu_sc;
    uint64_t off_gu_rms;
    uint64_t off_gu_col_sens;
    uint64_t off_dn_w2;
    uint64_t off_dn_w4;
    uint64_t off_dn_w6;
    uint64_t off_dn_sc;
    uint64_t off_dn_rms;
    uint64_t off_dn_col_sens;
    uint32_t E;
    uint32_t D;
    uint32_t I;
    uint32_t reserved;
};
static_assert(sizeof(DynMoeLayerRecord) == 112, "DynMoeLayerRecord must be 112 bytes");

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) { if (fd >= 0) close(fd); fd = f; }
};

struct RawShardMap {
    void* ptr = nullptr;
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

struct RawTensorLoc {
    size_t shard_idx = 0;
    size_t byte_offset = 0;
    size_t nbytes = 0;
    DType  dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
};

struct ShardFingerprint {
    std::string path;
    std::string basename;
    uint64_t size = 0;
    int64_t  mtime_sec = 0;
    int64_t  mtime_nsec = 0;
};

inline size_t align_up(size_t v, size_t a) noexcept { return (v + a - 1u) & ~(a - 1u); }

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

inline uint16_t f32_to_fp16(float f) noexcept {
    __fp16 v = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &v, 2);
    return h;
}

inline float read_scale16(const uint8_t* ptr, size_t idx, DType dt) noexcept {
    uint16_t raw;
    std::memcpy(&raw, ptr + idx * 2u, 2);
    return (dt == DType::F16) ? fp16_to_f32(raw) : bf16_to_f32(raw);
}

bool pwrite_all(int fd, const uint8_t* data, size_t nbytes, off_t off) {
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        ssize_t w = pwrite(fd, data + done, chunk, off + static_cast<off_t>(done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

std::string resolve_cache_dir() {
    if (auto env = options::get_string(options::OptionId::TileCacheDir)) return *env;
    auto home = options::get_string(options::OptionId::Home);
    if (!home.has_value()) return "";
    return *home + "/.cache/mometal";
}

std::vector<std::string> list_model_shards(const std::string& model_dir) {
    std::vector<std::string> files;
    std::error_code ec;
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    if (fs::is_regular_file(index_path, ec) && !ec) {
        try {
            Json idx = parse_json(read_file_to_string(index_path));
            if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                std::set<std::string> uniq;
                for (const auto& [k, v] : idx["weight_map"].as_object()) {
                    if (!v.is_string()) continue;
                    const std::string rel = v.as_string();
                    if (rel.empty() || rel.front() == '/' || rel.find("..") != std::string::npos) continue;
                    uniq.insert(rel);
                }
                for (const auto& rel : uniq) {
                    std::string full = model_dir + "/" + rel;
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

void compute_fingerprint(const std::vector<ShardFingerprint>& shards,
                         const std::vector<DynPrecMoeSpec>& specs,
                         uint64_t& fp_lo, uint64_t& fp_hi, std::string& hex16) {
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
    feed(kDynMoeMagic, sizeof(kDynMoeMagic));
    feed(&kDynMoeVersion, sizeof(kDynMoeVersion));
    feed_str("cubic246_h32_moe_v1");
    const uint32_t ns = static_cast<uint32_t>(shards.size());
    feed(&ns, sizeof(ns));
    for (const auto& s : shards) {
        feed_str(s.basename);
        feed(&s.size, sizeof(s.size));
        feed(&s.mtime_sec, sizeof(s.mtime_sec));
        feed(&s.mtime_nsec, sizeof(s.mtime_nsec));
    }
    const uint32_t nsp = static_cast<uint32_t>(specs.size());
    feed(&nsp, sizeof(nsp));
    for (const auto& sp : specs) {
        feed(&sp.layer_idx, sizeof(sp.layer_idx));
        feed_str(sp.src_prefix);
        feed(&sp.E, sizeof(sp.E));
        feed(&sp.D, sizeof(sp.D));
        feed(&sp.I, sizeof(sp.I));
        feed(&sp.kl_alpha_gu, sizeof(sp.kl_alpha_gu));
        feed(&sp.kl_alpha_dn, sizeof(sp.kl_alpha_dn));
        feed(&sp.seed, sizeof(sp.seed));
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

id<MTLBuffer> make_nocopy_buffer(id<MTLDevice> device,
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

// Fast deterministic +/-1 sign per row (identical to DynPrecCache).
inline float row_sign_det(uint32_t seed, uint32_t row) noexcept {
    uint32_t h = (row ^ (seed * 2654435761u)) * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h & 1u) ? -1.0f : 1.0f;
}

// In-place length-32 normalized Walsh-Hadamard transform (H_32 / sqrt(32)).
inline void fwht32_inplace(float* v) noexcept {
    for (uint32_t step = 1u; step < 32u; step <<= 1u) {
        for (uint32_t i = 0u; i < 32u; i += (step << 1u)) {
            for (uint32_t j = 0u; j < step; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + step];
                v[i + j]        = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663689f;
    for (uint32_t i = 0u; i < 32u; ++i) v[i] *= kInvSqrt32;
}

// Pack ONE 512-row block from FP32 `W_rn_blk[512, K]` (already row-normalized * sn, BEFORE H_32)
// into coalesced `[K, 32]` uint32 bitplanes W2/W4/W6 and `[K]` fp16 scales Sc.
void pack_rowblock512(const float* W_rn_blk, uint32_t K,
                      uint32_t* w2_rb, uint32_t* w4_rb, uint32_t* w6_rb, uint16_t* sc_rb) {
    float col_h[512];
    for (uint32_t c = 0u; c < K; ++c) {
        for (uint32_t r = 0u; r < 512u; ++r) {
            const float raw = W_rn_blk[static_cast<size_t>(r) * K + c];
            col_h[r] = std::isfinite(raw) ? raw : 0.0f;
        }
        for (uint32_t t = 0u; t < 16u; ++t) fwht32_inplace(col_h + t * 32u);

        double s2 = 0.0;
        for (uint32_t r = 0u; r < 512u; ++r) {
            const double v = std::isfinite(col_h[r]) ? static_cast<double>(col_h[r]) : 0.0;
            s2 += v * v;
        }
        const float sc = (std::isfinite(s2) && s2 >= 0.0)
            ? (static_cast<float>(std::sqrt(s2 / 512.0)) + 1e-8f)
            : 1e-8f;
        const float inv_sc = (std::isfinite(sc) && sc > 0.0f) ? (1.0f / sc) : 0.0f;
        sc_rb[c] = f32_to_fp16(sc);

        uint32_t* d2 = w2_rb + static_cast<size_t>(c) * 32u;
        uint32_t* d4 = w4_rb + static_cast<size_t>(c) * 32u;
        uint32_t* d6 = w6_rb + static_cast<size_t>(c) * 32u;

        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                for (uint32_t half_hi = 0u; half_hi < 2u; ++half_hi) {
                    const uint32_t r = (j * 2u + half_hi) * 32u + lane;
                    float wn = col_h[r] * inv_sc;
                    if (!std::isfinite(wn)) wn = 0.0f;
                    const uint32_t sgn = (wn < 0.0f) ? 1u : 0u;
                    const float ax = std::fabs(wn);
                    float z = std::clamp(ax * (1.0f / 2.08f), 0.0f, 1.0f);
                    for (int it = 0; it < 6; ++it) {
                        const float z2 = z * z;
                        const float f  = z * (1.60f + 1.92f * z2) - ax;
                        const float df = 1.60f + 5.76f * z2;
                        z = std::clamp(z - f / df, 0.0f, 1.0f);
                    }
                    if (!std::isfinite(z) || z < 0.0f) z = 0.0f;
                    else if (z > 1.0f) z = 1.0f;
                    uint32_t m5 = static_cast<uint32_t>(std::floor(z * 32.0f));
                    if (m5 > 31u) m5 = 31u;
                    const uint32_t b4  = (m5 >> 4u) & 1u;
                    const uint32_t b32 = (m5 >> 2u) & 3u;
                    const uint32_t b10 = m5 & 3u;

                    const uint32_t hshift  = half_hi * 16u;
                    const uint32_t sgn_bit = (j < 4u) ? (15u - j) : (11u - j);
                    const uint32_t b4_bit  = (j < 4u) ? (11u - j) : ( 7u - j);
                    u0 |= (sgn << (hshift + sgn_bit)) | (b4 << (hshift + b4_bit));
                    u1 |= (b32 << (hshift + 2u * j));
                    u2 |= (b10 << (hshift + 2u * j));
                }
            }
            d2[lane] = u0;
            d4[lane] = u1;
            d6[lane] = u2;
        }
    }
}

// Exact bit-accurate CPU mirror of `cubic_unpack_{2b,4b,6b}` from shaders/dyn_prec_moe.metal!
inline void cpu_cubic_unpack_pair(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t j, uint8_t tier,
                                  float& out_lo, float& out_hi) noexcept {
    const uint32_t s_j = (j < 4u) ? j : (j + 4u);
    auto u16_to_f32 = [](uint16_t raw) -> float {
        __fp16 h;
        std::memcpy(&h, &raw, 2);
        return static_cast<float>(h);
    };
    if (tier == 1u) {
        const uint32_t p = ((u0 << s_j) & 0x88008800u) | 0x34003400u;
        out_lo = u16_to_f32(static_cast<uint16_t>(p & 0xFFFFu)) * 1.6015f;
        out_hi = u16_to_f32(static_cast<uint16_t>(p >> 16u)) * 1.6015f;
        return;
    }
    const uint32_t w2s = u0 << s_j;
    const uint32_t b4  = (w2s >> 2u) & 0x02000200u;
    const uint32_t b32 = (j <= 3u) ? ((u1 << (7u - 2u * j)) & 0x01800180u)
                                   : ((u1 >> (2u * j - 7u)) & 0x01800180u);
    auto round_h = [](float v) -> float {
        return fp16_to_f32(f32_to_fp16(v));
    };
    if (tier == 2u) {
        const uint32_t zp = b4 | b32 | 0x3C403C40u;
        const float c_a = round_h(1.7637f);
        const float c_b = round_h(1.6331f);
        auto dec4 = [&](uint16_t zr, uint16_t sgn_bits) -> float {
            const float z    = round_h(u16_to_f32(zr) - 1.0f);
            const float z2   = round_h(z * z);
            const float poly = round_h(std::fmaf(c_a, z2, c_b));
            uint16_t mr = f32_to_fp16(z * poly);
            mr |= (sgn_bits & 0x8000u);
            return u16_to_f32(mr);
        };
        out_lo = dec4(static_cast<uint16_t>(zp & 0xFFFFu), static_cast<uint16_t>(w2s & 0xFFFFu));
        out_hi = dec4(static_cast<uint16_t>(zp >> 16u),    static_cast<uint16_t>(w2s >> 16u));
        return;
    }
    const uint32_t b10 = (j <= 2u) ? ((u2 << (5u - 2u * j)) & 0x00600060u)
                                   : ((u2 >> (2u * j - 5u)) & 0x00600060u);
    const uint32_t zp = b4 | b32 | b10 | 0x3C103C10u;
    const float c_a = round_h(1.9212f);
    const float c_b = round_h(1.5988f);
    auto dec6 = [&](uint16_t zr, uint16_t sgn_bits) -> float {
        const float z    = round_h(u16_to_f32(zr) - 1.0f);
        const float z2   = round_h(z * z);
        const float poly = round_h(std::fmaf(c_a, z2, c_b));
        uint16_t mr = f32_to_fp16(z * poly);
        mr |= (sgn_bits & 0x8000u);
        return u16_to_f32(mr);
    };
    out_lo = dec6(static_cast<uint16_t>(zp & 0xFFFFu), static_cast<uint16_t>(w2s & 0xFFFFu));
    out_hi = dec6(static_cast<uint16_t>(zp >> 16u),    static_cast<uint16_t>(w2s >> 16u));
}

// Dequantize `n_rows` rows starting at `r0` for expert `e` from 3D MLX Q4_g64 `[E, N, K/8]` into FP32 `[n_rows, K]`.
void dequant_q4_g64_expert_rows(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                                DType sb_dtype, uint32_t e, uint32_t N, uint32_t r0, uint32_t n_rows,
                                uint32_t K, float* dst) {
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const size_t exp_w_off = static_cast<size_t>(e) * N * KW;
    const size_t exp_s_off = static_cast<size_t>(e) * N * G;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_bytes) + exp_w_off;
    for (uint32_t rr = 0u; rr < n_rows; ++rr) {
        const uint32_t r = r0 + rr;
        const uint32_t* wr = w32 + static_cast<size_t>(r) * KW;
        float* dr = dst + static_cast<size_t>(rr) * K;
        for (uint32_t g = 0u; g < G; ++g) {
            const size_t sg_idx = exp_s_off + static_cast<size_t>(r) * G + g;
            const float sc = read_scale16(s_bytes, sg_idx, sb_dtype);
            const float bi = read_scale16(b_bytes, sg_idx, sb_dtype);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                const uint32_t u = wr[g * 8u + wi];
                float* d8 = dr + g * 64u + wi * 8u;
                d8[0] = static_cast<float>((u >>  0u) & 15u) * sc + bi;
                d8[1] = static_cast<float>((u >>  4u) & 15u) * sc + bi;
                d8[2] = static_cast<float>((u >>  8u) & 15u) * sc + bi;
                d8[3] = static_cast<float>((u >> 12u) & 15u) * sc + bi;
                d8[4] = static_cast<float>((u >> 16u) & 15u) * sc + bi;
                d8[5] = static_cast<float>((u >> 20u) & 15u) * sc + bi;
                d8[6] = static_cast<float>((u >> 24u) & 15u) * sc + bi;
                d8[7] = static_cast<float>((u >> 28u) & 15u) * sc + bi;
            }
        }
    }
}

bool validate_existing_cache(const std::string& path,
                             uint64_t fp_lo, uint64_t fp_hi,
                             const std::vector<DynPrecMoeSpec>& specs,
                             size_t page_size,
                             std::vector<DynMoeLayerRecord>& out_records,
                             size_t& out_file_size) {
    ScopedFd fd(open(path.c_str(), O_RDONLY | O_NOFOLLOW));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    const size_t fsz = static_cast<size_t>(st.st_size);
    if (fsz < sizeof(DynMoeHeader) || (fsz % page_size) != 0u) return false;

    DynMoeHeader hdr{};
    if (pread(fd.fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, kDynMoeMagic, sizeof(kDynMoeMagic)) != 0) return false;
    if (hdr.version != kDynMoeVersion) return false;
    if (hdr.fp_lo != fp_lo || hdr.fp_hi != fp_hi) return false;
    if (hdr.num_layers != specs.size()) return false;
    if (hdr.total_file_bytes != fsz) return false;
    if ((hdr.data_start_off % page_size) != 0u) return false;

    const size_t rec_bytes = specs.size() * sizeof(DynMoeLayerRecord);
    if (sizeof(hdr) + rec_bytes > hdr.data_start_off || hdr.data_start_off > fsz) return false;
    out_records.resize(specs.size());
    if (pread(fd.fd, out_records.data(), rec_bytes, sizeof(hdr)) != static_cast<ssize_t>(rec_bytes)) return false;

    auto in_bounds = [fsz, dstart = static_cast<uint64_t>(hdr.data_start_off)](uint64_t off, size_t sz) -> bool {
        return off >= dstart && off <= static_cast<uint64_t>(fsz) && sz <= fsz - static_cast<size_t>(off);
    };
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& r = out_records[i];
        if (r.E != specs[i].E || r.D != specs[i].D || r.I != specs[i].I) return false;
        if (r.E == 0u || r.D == 0u || (r.D % 512u) != 0u || r.I == 0u || (r.I % 512u) != 0u) return false;
        if ((r.off_gu_w2 % page_size) != 0u) return false;

        const size_t gu_plane_b = static_cast<size_t>(r.E) * (2u * r.I) * r.D / 4u;
        const size_t gu_sc_b    = static_cast<size_t>(r.E) * ((2u * r.I) / 512u) * r.D * 2u;
        const size_t gu_rms_b   = static_cast<size_t>(r.E) * (2u * r.I) * 2u;
        const size_t gu_cs_b    = static_cast<size_t>(r.D) * 4u;
        const size_t dn_plane_b = static_cast<size_t>(r.E) * r.D * r.I / 4u;
        const size_t dn_sc_b    = static_cast<size_t>(r.E) * (r.D / 512u) * r.I * 2u;
        const size_t dn_rms_b   = static_cast<size_t>(r.E) * r.D * 2u;
        const size_t dn_cs_b    = static_cast<size_t>(r.I) * 4u;

        if (!in_bounds(r.off_gu_w2, gu_plane_b) ||
            !in_bounds(r.off_gu_w4, gu_plane_b) ||
            !in_bounds(r.off_gu_w6, gu_plane_b) ||
            !in_bounds(r.off_gu_sc, gu_sc_b) ||
            !in_bounds(r.off_gu_rms, gu_rms_b) ||
            !in_bounds(r.off_gu_col_sens, gu_cs_b) ||
            !in_bounds(r.off_dn_w2, dn_plane_b) ||
            !in_bounds(r.off_dn_w4, dn_plane_b) ||
            !in_bounds(r.off_dn_w6, dn_plane_b) ||
            !in_bounds(r.off_dn_sc, dn_sc_b) ||
            !in_bounds(r.off_dn_rms, dn_rms_b) ||
            !in_bounds(r.off_dn_col_sens, dn_cs_b)) {
            return false;
        }
    }
    out_file_size = fsz;
    return true;
}

bool build_cache_file(const std::string& cache_path,
                      const std::vector<ShardFingerprint>& shards,
                      const std::vector<DynPrecMoeSpec>& specs,
                      uint64_t fp_lo, uint64_t fp_hi,
                      size_t page_size,
                      std::vector<DynMoeLayerRecord>& out_records,
                      size_t& out_file_size) {
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Mmap source safetensors shards read-only and parse tensor index.
    std::vector<RawShardMap> maps(shards.size());
    std::unordered_map<std::string, RawTensorLoc> index;
    for (size_t si = 0; si < shards.size(); ++si) {
        ScopedFd fd(open(shards[si].path.c_str(), O_RDONLY));
        if (fd.fd < 0) return false;
        const size_t fsz = static_cast<size_t>(shards[si].size);
        if (fsz < 16u) return false;
        void* p = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (p == MAP_FAILED) p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd.fd, 0);
        if (p == MAP_FAILED) return false;
        madvise(p, fsz, MADV_SEQUENTIAL);
        maps[si].ptr = p;
        maps[si].size = fsz;

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, p, 8);
        if (hdr_len == 0 || hdr_len > kMaxHeaderBytes || 8u + hdr_len > fsz) return false;
        std::string hdr_str(reinterpret_cast<const char*>(p) + 8u, static_cast<size_t>(hdr_len));
        Json hdr = parse_json(hdr_str);
        if (!hdr.is_object()) return false;
        const size_t data_base = 8u + static_cast<size_t>(hdr_len);
        for (const auto& [name, val] : hdr.as_object()) {
            if (name == "__metadata__" || !val.is_object()) continue;
            if (!val.contains("dtype") || !val.contains("shape") || !val.contains("data_offsets")) continue;
            const auto& offs = val["data_offsets"].as_array();
            if (offs.size() != 2) continue;
            const int64_t beg_i = offs[0].as_int(-1);
            const int64_t end_i = offs[1].as_int(-1);
            if (beg_i < 0 || end_i < beg_i) continue;
            const size_t beg = static_cast<size_t>(beg_i);
            const size_t end = static_cast<size_t>(end_i);
            if (end > fsz - data_base) continue;
            RawTensorLoc loc;
            loc.shard_idx = si;
            loc.byte_offset = data_base + beg;
            loc.nbytes = end - beg;
            loc.dtype = parse_dtype(val["dtype"].as_string());
            for (const auto& d : val["shape"].as_array()) loc.shape.push_back(d.as_int());
            index.emplace(name, std::move(loc));
        }
    }

    auto find_q4_3d = [&](const std::string& pfx, const char* proj, uint32_t E, uint32_t N, uint32_t K,
                          const RawTensorLoc*& out_w, const RawTensorLoc*& out_s, const RawTensorLoc*& out_b) -> bool {
        const std::string cands[2] = {
            pfx + "." + proj,
            std::string("language_model.") + pfx + "." + proj,
        };
        for (const auto& base : cands) {
            auto iw = index.find(base + ".weight");
            auto is = index.find(base + ".scales");
            auto ib = index.find(base + ".biases");
            if (iw == index.end() || is == index.end() || ib == index.end()) continue;
            const auto& w = iw->second; const auto& s = is->second; const auto& b = ib->second;
            if (w.dtype != DType::U32) return false;
            if ((s.dtype != DType::BF16 && s.dtype != DType::F16) || s.dtype != b.dtype) return false;
            if (w.shape.size() != 3 ||
                w.shape[0] != static_cast<int64_t>(E) ||
                w.shape[1] != static_cast<int64_t>(N) ||
                w.shape[2] != static_cast<int64_t>(K / 8u)) return false;
            if (s.shape.size() != 3 ||
                s.shape[0] != static_cast<int64_t>(E) ||
                s.shape[1] != static_cast<int64_t>(N) ||
                s.shape[2] != static_cast<int64_t>(K / 64u)) return false;
            if (b.shape.size() != 3 ||
                b.shape[0] != static_cast<int64_t>(E) ||
                b.shape[1] != static_cast<int64_t>(N) ||
                b.shape[2] != static_cast<int64_t>(K / 64u)) return false;
            const size_t exp_w_bytes  = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K / 8u) * sizeof(uint32_t);
            const size_t exp_sb_bytes = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K / 64u) * sizeof(uint16_t);
            if (w.nbytes != exp_w_bytes || s.nbytes != exp_sb_bytes || b.nbytes != exp_sb_bytes) return false;
            out_w = &w; out_s = &s; out_b = &b;
            return true;
        }
        return false;
    };

    struct LayerJob {
        size_t spec_idx = 0;
        const RawTensorLoc* wg = nullptr; const RawTensorLoc* sg = nullptr; const RawTensorLoc* bg = nullptr;
        const RawTensorLoc* wu = nullptr; const RawTensorLoc* su = nullptr; const RawTensorLoc* bu = nullptr;
        const RawTensorLoc* wd = nullptr; const RawTensorLoc* sd = nullptr; const RawTensorLoc* bd = nullptr;
    };

    std::vector<LayerJob> jobs;
    jobs.reserve(specs.size());
    out_records.resize(specs.size());

    const size_t data_start = align_up(sizeof(DynMoeHeader) + specs.size() * sizeof(DynMoeLayerRecord), page_size);
    size_t cur_off = data_start;

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        if (sp.E == 0u || sp.D == 0u || (sp.D % 512u) != 0u || sp.I == 0u || (sp.I % 512u) != 0u) return false;
        LayerJob job;
        job.spec_idx = i;
        if (!find_q4_3d(sp.src_prefix, "gate_proj", sp.E, sp.I, sp.D, job.wg, job.sg, job.bg) ||
            !find_q4_3d(sp.src_prefix, "up_proj",   sp.E, sp.I, sp.D, job.wu, job.su, job.bu) ||
            !find_q4_3d(sp.src_prefix, "down_proj", sp.E, sp.D, sp.I, job.wd, job.sd, job.bd)) {
            return false;
        }

        const size_t gu_plane_b = static_cast<size_t>(sp.E) * (2u * sp.I) * sp.D / 4u;
        const size_t gu_sc_b    = static_cast<size_t>(sp.E) * ((2u * sp.I) / 512u) * sp.D * 2u;
        const size_t gu_rms_b   = static_cast<size_t>(sp.E) * (2u * sp.I) * 2u;
        const size_t gu_cs_b    = static_cast<size_t>(sp.D) * 4u;

        const size_t dn_plane_b = static_cast<size_t>(sp.E) * sp.D * sp.I / 4u;
        const size_t dn_sc_b    = static_cast<size_t>(sp.E) * (sp.D / 512u) * sp.I * 2u;
        const size_t dn_rms_b   = static_cast<size_t>(sp.E) * sp.D * 2u;
        const size_t dn_cs_b    = static_cast<size_t>(sp.I) * 4u;

        DynMoeLayerRecord rec{};
        rec.E = sp.E;
        rec.D = sp.D;
        rec.I = sp.I;
        rec.off_gu_w2       = cur_off; cur_off += align_up(gu_plane_b, 256u);
        rec.off_gu_w4       = cur_off; cur_off += align_up(gu_plane_b, 256u);
        rec.off_gu_w6       = cur_off; cur_off += align_up(gu_plane_b, 256u);
        rec.off_gu_sc       = cur_off; cur_off += align_up(gu_sc_b,    256u);
        rec.off_gu_rms      = cur_off; cur_off += align_up(gu_rms_b,   256u);
        rec.off_gu_col_sens = cur_off; cur_off += align_up(gu_cs_b,    256u);
        rec.off_dn_w2       = cur_off; cur_off += align_up(dn_plane_b, 256u);
        rec.off_dn_w4       = cur_off; cur_off += align_up(dn_plane_b, 256u);
        rec.off_dn_w6       = cur_off; cur_off += align_up(dn_plane_b, 256u);
        rec.off_dn_sc       = cur_off; cur_off += align_up(dn_sc_b,    256u);
        rec.off_dn_rms      = cur_off; cur_off += align_up(dn_rms_b,   256u);
        rec.off_dn_col_sens = cur_off; cur_off = align_up(cur_off + dn_cs_b, page_size);
        out_records[i] = rec;
        jobs.push_back(job);
    }

    const size_t total_bytes = cur_off;

    // 2. Check free disk space (+ 2 GiB headroom).
    {
        struct statvfs vfs{};
        const std::string parent = fs::path(cache_path).parent_path().string();
        if (statvfs(parent.c_str(), &vfs) != 0) return false;
        const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
        if (avail < total_bytes + (2ull << 30u)) {
            std::fprintf(stderr, "[dyn-prec-moe] Skipping cache build (need %.2f GiB + 2 GiB headroom, %.2f GiB free)\n",
                         double(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         double(avail) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
    }

    static std::atomic<uint64_t> g_tmp_seq{0};
    std::string tmp_path;
    ScopedFd out_fd;
    for (int attempt = 0; attempt < 16; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        tmp_path = cache_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);
        out_fd.reset(open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0644));
        if (out_fd.fd >= 0) break;
        if (errno != EEXIST) return false;
    }
    if (out_fd.fd < 0) return false;
    auto cleanup_tmp = [&]() { out_fd.reset(); unlink(tmp_path.c_str()); };
#ifdef F_PREALLOCATE
    {
        fstore_t fs_req{};
        fs_req.fst_flags = F_ALLOCATECONTIG;
        fs_req.fst_posmode = F_PEOFPOSMODE;
        fs_req.fst_offset = 0;
        fs_req.fst_length = static_cast<off_t>(total_bytes);
        if (fcntl(out_fd.fd, F_PREALLOCATE, &fs_req) == -1) {
            fs_req.fst_flags = F_ALLOCATEALL;
            (void)fcntl(out_fd.fd, F_PREALLOCATE, &fs_req);
        }
    }
#endif
    if (ftruncate(out_fd.fd, static_cast<off_t>(total_bytes)) != 0) { cleanup_tmp(); return false; }

    std::fprintf(stderr, "[dyn-prec-moe] Building %.2f GiB MoE Cubic-246 + H_32 cache (%zu layers) -> %s ...\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), specs.size(), cache_path.c_str());

    // 3. Stream-pack layers in parallel with tiny (~40 MiB/thread) expert-chunked staging buffers.
    constexpr uint32_t kExpChunk = 8u;
    std::atomic<size_t> next_job{0};
    std::atomic<bool> failed{false};
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n_threads = std::min<unsigned>(std::max<unsigned>(1u, hw > 2u ? hw - 2u : 1u),
                                                  std::min<unsigned>(10u, static_cast<unsigned>(jobs.size())));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    for (unsigned ti = 0; ti < n_threads; ++ti) {
        workers.emplace_back([&]() {
            std::vector<float> blk_f32;
            std::vector<uint32_t> gu_w2_c, gu_w4_c, gu_w6_c;
            std::vector<uint16_t> gu_sc_c, gu_rms_c;
            std::vector<uint32_t> dn_w2_c, dn_w4_c, dn_w6_c;
            std::vector<uint16_t> dn_sc_c, dn_rms_c;
            std::vector<double> ce_gu, ce_dn;
            std::vector<float> cs_gu, cs_dn;

            while (!failed.load(std::memory_order_relaxed)) {
                const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (ji >= jobs.size()) break;
                const LayerJob& job = jobs[ji];
                const DynPrecMoeSpec& sp = specs[job.spec_idx];
                const DynMoeLayerRecord& rec = out_records[job.spec_idx];

                const uint32_t E = sp.E, D = sp.D, I = sp.I;
                const uint32_t n_rb_i  = I / 512u;
                const uint32_t n_rb_gu = (2u * I) / 512u;
                const uint32_t n_rb_dn = D / 512u;

                const size_t exp_gu_u32 = static_cast<size_t>(n_rb_gu) * D * 32u;
                const size_t exp_gu_sc  = static_cast<size_t>(n_rb_gu) * D;
                const size_t exp_gu_rms = static_cast<size_t>(2u * I);
                const size_t exp_dn_u32 = static_cast<size_t>(n_rb_dn) * I * 32u;
                const size_t exp_dn_sc  = static_cast<size_t>(n_rb_dn) * I;
                const size_t exp_dn_rms = static_cast<size_t>(D);

                blk_f32.resize(static_cast<size_t>(512u) * std::max(D, I));
                ce_gu.assign(D, 0.0);
                ce_dn.assign(I, 0.0);

                const uint8_t* wgp = reinterpret_cast<const uint8_t*>(maps[job.wg->shard_idx].ptr) + job.wg->byte_offset;
                const uint8_t* sgp = reinterpret_cast<const uint8_t*>(maps[job.sg->shard_idx].ptr) + job.sg->byte_offset;
                const uint8_t* bgp = reinterpret_cast<const uint8_t*>(maps[job.bg->shard_idx].ptr) + job.bg->byte_offset;
                const uint8_t* wup = reinterpret_cast<const uint8_t*>(maps[job.wu->shard_idx].ptr) + job.wu->byte_offset;
                const uint8_t* sup = reinterpret_cast<const uint8_t*>(maps[job.su->shard_idx].ptr) + job.su->byte_offset;
                const uint8_t* bup = reinterpret_cast<const uint8_t*>(maps[job.bu->shard_idx].ptr) + job.bu->byte_offset;
                const uint8_t* wdp = reinterpret_cast<const uint8_t*>(maps[job.wd->shard_idx].ptr) + job.wd->byte_offset;
                const uint8_t* sdp = reinterpret_cast<const uint8_t*>(maps[job.sd->shard_idx].ptr) + job.sd->byte_offset;
                const uint8_t* bdp = reinterpret_cast<const uint8_t*>(maps[job.bd->shard_idx].ptr) + job.bd->byte_offset;

                for (uint32_t e0 = 0u; e0 < E; e0 += kExpChunk) {
                    const uint32_t ec = std::min(kExpChunk, E - e0);
                    gu_w2_c.resize(static_cast<size_t>(ec) * exp_gu_u32);
                    gu_w4_c.resize(static_cast<size_t>(ec) * exp_gu_u32);
                    gu_w6_c.resize(static_cast<size_t>(ec) * exp_gu_u32);
                    gu_sc_c.resize(static_cast<size_t>(ec) * exp_gu_sc);
                    gu_rms_c.resize(static_cast<size_t>(ec) * exp_gu_rms);

                    dn_w2_c.resize(static_cast<size_t>(ec) * exp_dn_u32);
                    dn_w4_c.resize(static_cast<size_t>(ec) * exp_dn_u32);
                    dn_w6_c.resize(static_cast<size_t>(ec) * exp_dn_u32);
                    dn_sc_c.resize(static_cast<size_t>(ec) * exp_dn_sc);
                    dn_rms_c.resize(static_cast<size_t>(ec) * exp_dn_rms);

                    for (uint32_t ee = 0u; ee < ec; ++ee) {
                        const uint32_t e = e0 + ee;
                        const uint32_t seed_gu = sp.seed + e * 3u + 1u;
                        const uint32_t seed_dn = sp.seed + e * 3u + 2u;

                        // Pack Gate [0..I) and Up [I..2*I) stacked into GU [0..2*I)
                        for (uint32_t rb = 0u; rb < n_rb_gu; ++rb) {
                            const bool is_up = (rb >= n_rb_i);
                            const uint32_t local_row0 = (is_up ? (rb - n_rb_i) : rb) * 512u;
                            if (!is_up) {
                                dequant_q4_g64_expert_rows(wgp, sgp, bgp, job.sg->dtype, e, I, local_row0, 512u, D, blk_f32.data());
                            } else {
                                dequant_q4_g64_expert_rows(wup, sup, bup, job.su->dtype, e, I, local_row0, 512u, D, blk_f32.data());
                            }
                            const uint32_t row_base = rb * 512u;
                            uint16_t* rms_dst = gu_rms_c.data() + static_cast<size_t>(ee) * exp_gu_rms + row_base;
                            for (uint32_t r = 0u; r < 512u; ++r) {
                                float* rp = blk_f32.data() + static_cast<size_t>(r) * D;
                                double r2 = 0.0;
                                for (uint32_t c = 0u; c < D; ++c) {
                                    const double v2 = static_cast<double>(rp[c]) * rp[c];
                                    r2 += v2;
                                    ce_gu[c] += v2;
                                }
                                const float r_rms = static_cast<float>(std::sqrt(r2 / static_cast<double>(D))) + 1e-8f;
                                const float sn = row_sign_det(seed_gu, row_base + r);
                                rms_dst[r] = f32_to_fp16(sn * r_rms);
                                const float inv_rn = sn / r_rms;
                                for (uint32_t c = 0u; c < D; ++c) rp[c] *= inv_rn;
                            }
                            const size_t u32_off = static_cast<size_t>(ee) * exp_gu_u32 + static_cast<size_t>(rb) * D * 32u;
                            const size_t sc_off  = static_cast<size_t>(ee) * exp_gu_sc  + static_cast<size_t>(rb) * D;
                            pack_rowblock512(blk_f32.data(), D,
                                             gu_w2_c.data() + u32_off,
                                             gu_w4_c.data() + u32_off,
                                             gu_w6_c.data() + u32_off,
                                             gu_sc_c.data() + sc_off);
                        }

                        // Pack Down [0..D) x I
                        for (uint32_t rb = 0u; rb < n_rb_dn; ++rb) {
                            const uint32_t row_base = rb * 512u;
                            dequant_q4_g64_expert_rows(wdp, sdp, bdp, job.sd->dtype, e, D, row_base, 512u, I, blk_f32.data());
                            uint16_t* rms_dst = dn_rms_c.data() + static_cast<size_t>(ee) * exp_dn_rms + row_base;
                            for (uint32_t r = 0u; r < 512u; ++r) {
                                float* rp = blk_f32.data() + static_cast<size_t>(r) * I;
                                double r2 = 0.0;
                                for (uint32_t c = 0u; c < I; ++c) {
                                    const double v2 = static_cast<double>(rp[c]) * rp[c];
                                    r2 += v2;
                                    ce_dn[c] += v2;
                                }
                                const float r_rms = static_cast<float>(std::sqrt(r2 / static_cast<double>(I))) + 1e-8f;
                                const float sn = row_sign_det(seed_dn, row_base + r);
                                rms_dst[r] = f32_to_fp16(sn * r_rms);
                                const float inv_rn = sn / r_rms;
                                for (uint32_t c = 0u; c < I; ++c) rp[c] *= inv_rn;
                            }
                            const size_t u32_off = static_cast<size_t>(ee) * exp_dn_u32 + static_cast<size_t>(rb) * I * 32u;
                            const size_t sc_off  = static_cast<size_t>(ee) * exp_dn_sc  + static_cast<size_t>(rb) * I;
                            pack_rowblock512(blk_f32.data(), I,
                                             dn_w2_c.data() + u32_off,
                                             dn_w4_c.data() + u32_off,
                                             dn_w6_c.data() + u32_off,
                                             dn_sc_c.data() + sc_off);
                        }
                    }

                    // Stream chunk to disk
                    const off_t gu_p_off = static_cast<off_t>(static_cast<size_t>(e0) * exp_gu_u32 * 4u);
                    const off_t gu_s_off = static_cast<off_t>(static_cast<size_t>(e0) * exp_gu_sc  * 2u);
                    const off_t gu_r_off = static_cast<off_t>(static_cast<size_t>(e0) * exp_gu_rms * 2u);
                    const off_t dn_p_off = static_cast<off_t>(static_cast<size_t>(e0) * exp_dn_u32 * 4u);
                    const off_t dn_s_off = static_cast<off_t>(static_cast<size_t>(e0) * exp_dn_sc  * 2u);
                    const off_t dn_r_off = static_cast<off_t>(static_cast<size_t>(e0) * exp_dn_rms * 2u);

                    if (!pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(gu_w2_c.data()),  gu_w2_c.size()  * 4u, static_cast<off_t>(rec.off_gu_w2)  + gu_p_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(gu_w4_c.data()),  gu_w4_c.size()  * 4u, static_cast<off_t>(rec.off_gu_w4)  + gu_p_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(gu_w6_c.data()),  gu_w6_c.size()  * 4u, static_cast<off_t>(rec.off_gu_w6)  + gu_p_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(gu_sc_c.data()),  gu_sc_c.size()  * 2u, static_cast<off_t>(rec.off_gu_sc)  + gu_s_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(gu_rms_c.data()), gu_rms_c.size() * 2u, static_cast<off_t>(rec.off_gu_rms) + gu_r_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(dn_w2_c.data()),  dn_w2_c.size()  * 4u, static_cast<off_t>(rec.off_dn_w2)  + dn_p_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(dn_w4_c.data()),  dn_w4_c.size()  * 4u, static_cast<off_t>(rec.off_dn_w4)  + dn_p_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(dn_w6_c.data()),  dn_w6_c.size()  * 4u, static_cast<off_t>(rec.off_dn_w6)  + dn_p_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(dn_sc_c.data()),  dn_sc_c.size()  * 2u, static_cast<off_t>(rec.off_dn_sc)  + dn_s_off) ||
                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(dn_rms_c.data()), dn_rms_c.size() * 2u, static_cast<off_t>(rec.off_dn_rms) + dn_r_off)) {
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                }
                if (failed.load(std::memory_order_relaxed)) break;

                // Write layer-wide shared column sensitivities
                cs_gu.resize(D);
                cs_dn.resize(I);
                const double inv_gu_rows = 1.0 / (static_cast<double>(E) * static_cast<double>(2u * I));
                const double inv_dn_rows = 1.0 / (static_cast<double>(E) * static_cast<double>(D));
                for (uint32_t c = 0u; c < D; ++c) cs_gu[c] = static_cast<float>(sp.kl_alpha_gu * ce_gu[c] * inv_gu_rows);
                for (uint32_t c = 0u; c < I; ++c) cs_dn[c] = static_cast<float>(sp.kl_alpha_dn * ce_dn[c] * inv_dn_rows);
                if (!pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(cs_gu.data()), cs_gu.size() * 4u, static_cast<off_t>(rec.off_gu_col_sens)) ||
                    !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(cs_dn.data()), cs_dn.size() * 4u, static_cast<off_t>(rec.off_dn_col_sens))) {
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    }
    for (auto& th : workers) th.join();
    maps.clear();

    if (failed.load(std::memory_order_acquire)) { cleanup_tmp(); return false; }

    std::vector<uint8_t> hdr_page(data_start, 0u);
    DynMoeHeader hdr{};
    std::memcpy(hdr.magic, kDynMoeMagic, sizeof(kDynMoeMagic));
    hdr.version = kDynMoeVersion;
    hdr.fp_lo = fp_lo;
    hdr.fp_hi = fp_hi;
    hdr.num_layers = static_cast<uint32_t>(specs.size());
    hdr.data_start_off = static_cast<uint32_t>(data_start);
    hdr.total_file_bytes = total_bytes;
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_page.data() + sizeof(hdr), out_records.data(), out_records.size() * sizeof(DynMoeLayerRecord));

    if (!pwrite_all(out_fd.fd, hdr_page.data(), hdr_page.size(), 0) || fsync(out_fd.fd) != 0) {
        cleanup_tmp();
        return false;
    }
    out_fd.reset();
    if (rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[dyn-prec-moe] Built %.2f GiB MoE Cubic-246 cache in %.2fs (%.2f GB/s)\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), secs,
                 (secs > 0.0) ? (double(total_bytes) / (secs * 1e9)) : 0.0);
    out_file_size = total_bytes;
    return true;
}

} // namespace

// ============================================================================
// DynPrecMoeCache
// ============================================================================
DynPrecMoeCache::~DynPrecMoeCache() { release(); }

void DynPrecMoeCache::release() {
    @autoreleasepool {
        ready_ = false;
        layers_.clear();
        for (auto& sr : sub_ranges_) sr.mtl_buffer = nil;
        sub_ranges_.clear();
        region_.reset();
        file_size_ = 0;
        mapped_bytes_ = 0;
        cache_path_.clear();
    }
}

std::vector<DynPrecMoeSpec> DynPrecMoeCache::build_qwen4_specs(uint32_t num_layers,
                                                               uint32_t E,
                                                               uint32_t D,
                                                               uint32_t I) {
    std::vector<DynPrecMoeSpec> specs;
    specs.reserve(num_layers);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        DynPrecMoeSpec sp;
        sp.layer_idx   = l;
        sp.src_prefix  = "model.layers." + std::to_string(l) + ".mlp.switch_mlp";
        sp.E           = E;
        sp.D           = D;
        sp.I           = I;
        sp.kl_alpha_gu = 1.0f;
        sp.kl_alpha_dn = 1.0f;
        sp.seed        = 100003u + l * 4099u;
        specs.push_back(std::move(sp));
    }
    return specs;
}

void DynPrecMoeCache::pack_cubic246_matrix_f32(const float* W, uint32_t N, uint32_t K, uint32_t seed,
                                               uint32_t* out_w2, uint32_t* out_w4, uint32_t* out_w6,
                                               uint16_t* out_sc, uint16_t* out_rms,
                                               double* accum_col_e) {
    if (N == 0u || (N % 512u) != 0u || K == 0u || (K % 32u) != 0u) {
        throw std::invalid_argument("pack_cubic246_matrix_f32: N must be multiple of 512 and K multiple of 32");
    }
    const uint32_t n_rb = N / 512u;
    std::vector<float> blk(static_cast<size_t>(512u) * K);

    for (uint32_t rb = 0u; rb < n_rb; ++rb) {
        const uint32_t row_base = rb * 512u;
        for (uint32_t r = 0u; r < 512u; ++r) {
            const float* src = W + static_cast<size_t>(row_base + r) * K;
            float* dst = blk.data() + static_cast<size_t>(r) * K;
            double r2 = 0.0;
            for (uint32_t c = 0u; c < K; ++c) {
                const double v2 = static_cast<double>(src[c]) * src[c];
                r2 += v2;
                if (accum_col_e) accum_col_e[c] += v2;
            }
            const float r_rms = static_cast<float>(std::sqrt(r2 / static_cast<double>(K))) + 1e-8f;
            const float sn = row_sign_det(seed, row_base + r);
            out_rms[row_base + r] = f32_to_fp16(sn * r_rms);
            const float inv_rn = sn / r_rms;
            for (uint32_t c = 0u; c < K; ++c) dst[c] = src[c] * inv_rn;
        }
        const size_t rb_u32_off = static_cast<size_t>(rb) * K * 32u;
        pack_rowblock512(blk.data(), K,
                         out_w2 + rb_u32_off, out_w4 + rb_u32_off, out_w6 + rb_u32_off,
                         out_sc + static_cast<size_t>(rb) * K);
    }
}

void DynPrecMoeCache::dequant_cubic246_matrix_f32(const uint32_t* w2, const uint32_t* w4, const uint32_t* w6,
                                                  const uint16_t* sc, const uint16_t* rms,
                                                  const uint8_t* tier_per_col,
                                                  uint32_t N, uint32_t K, float* out_W) {
    if (N == 0u || (N % 512u) != 0u || K == 0u) {
        throw std::invalid_argument("dequant_cubic246_matrix_f32: invalid shape");
    }
    const uint32_t n_rb = N / 512u;
    std::vector<float> col_h(512u);

    for (uint32_t rb = 0u; rb < n_rb; ++rb) {
        const uint32_t row_base = rb * 512u;
        const uint32_t* w2b = w2 + static_cast<size_t>(rb) * K * 32u;
        const uint32_t* w4b = w4 + static_cast<size_t>(rb) * K * 32u;
        const uint32_t* w6b = w6 + static_cast<size_t>(rb) * K * 32u;
        const uint16_t* scb = sc + static_cast<size_t>(rb) * K;

        for (uint32_t c = 0u; c < K; ++c) {
            const uint8_t tier = tier_per_col ? tier_per_col[c] : 3u;
            if (tier == 0u) {
                for (uint32_t r = 0u; r < 512u; ++r) out_W[static_cast<size_t>(row_base + r) * K + c] = 0.0f;
                continue;
            }
            const float sc_val = fp16_to_f32(scb[c]);
            const size_t co = static_cast<size_t>(c) * 32u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t u0 = w2b[co + lane];
                const uint32_t u1 = (tier >= 2u) ? w4b[co + lane] : 0u;
                const uint32_t u2 = (tier >= 3u) ? w6b[co + lane] : 0u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    float lo = 0.0f, hi = 0.0f;
                    cpu_cubic_unpack_pair(u0, u1, u2, j, tier, lo, hi);
                    col_h[(2u * j + 0u) * 32u + lane] = lo * sc_val;
                    col_h[(2u * j + 1u) * 32u + lane] = hi * sc_val;
                }
            }
            for (uint32_t t = 0u; t < 16u; ++t) fwht32_inplace(col_h.data() + t * 32u);
            for (uint32_t r = 0u; r < 512u; ++r) {
                out_W[static_cast<size_t>(row_base + r) * K + c] = col_h[r] * fp16_to_f32(rms[row_base + r]);
            }
        }
    }
}

bool DynPrecMoeCache::open_or_build(id device_id, const std::string& model_dir,
                                    const std::vector<DynPrecMoeSpec>& specs) {
    @autoreleasepool {
        release();
        if (specs.empty() || !device_id) return false;
        id<MTLDevice> device = device_id;
        const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

        const std::vector<std::string> shard_paths = list_model_shards(model_dir);
        if (shard_paths.empty()) return false;
        std::vector<ShardFingerprint> shards;
        shards.reserve(shard_paths.size());
        for (const auto& sp : shard_paths) {
            struct stat st{};
            if (stat(sp.c_str(), &st) != 0) return false;
            shards.push_back(ShardFingerprint{sp, fs::path(sp).filename().string(),
                                              static_cast<uint64_t>(st.st_size),
                                              static_cast<int64_t>(st.st_mtimespec.tv_sec),
                                              static_cast<int64_t>(st.st_mtimespec.tv_nsec)});
        }

        uint64_t fp_lo = 0, fp_hi = 0;
        std::string hex16;
        compute_fingerprint(shards, specs, fp_lo, fp_hi, hex16);

        const std::string cdir = resolve_cache_dir();
        if (cdir.empty()) return false;
        std::error_code ec;
        fs::create_directories(cdir, ec);
        if (ec) return false;

        cache_path_ = cdir + "/dynprec_moe_" + hex16 + ".bin";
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

        std::vector<DynMoeLayerRecord> records;
        size_t fsz = 0;
        bool valid = validate_existing_cache(cache_path_, fp_lo, fp_hi, specs, page_size, records, fsz);
        if (!valid) {
            valid = build_cache_file(cache_path_, shards, specs, fp_lo, fp_hi, page_size, records, fsz);
        }
        if (!valid || fsz == 0) return false;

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

        region_ = std::make_shared<MmapRegion>();
        region_->ptr = ptr;
        region_->size = fsz;
        file_size_ = fsz;

        const size_t max_buf = std::max<size_t>(page_size, static_cast<size_t>([device maxBufferLength]) & ~(page_size - 1u));
        size_t pos = 0;
        while (pos < fsz) {
            size_t len = std::min(fsz - pos, max_buf);
            if (pos + len < fsz) {
                for (const auto& r : records) {
                    const size_t r_end = align_up(r.off_dn_col_sens + static_cast<size_t>(r.I) * 4u, page_size);
                    if (r.off_gu_w2 < pos + len && r_end > pos + len) {
                        len = r.off_gu_w2 - pos;
                        break;
                    }
                }
            }
            if (len == 0) { release(); return false; }
            id<MTLBuffer> mb = make_nocopy_buffer(device, region_, pos, len);
            if (!mb) { release(); return false; }
            sub_ranges_.push_back(MappedSubRange{pos, len, mb});
            pos += len;
        }

        auto make_tv = [&](uint64_t off, size_t nb, DType dt) -> TensorView {
            for (const auto& sr : sub_ranges_) {
                if (off >= sr.offset && off + nb <= sr.offset + sr.length) {
                    TensorView tv;
                    tv.buffer = sr.mtl_buffer;
                    tv.offset = static_cast<size_t>(off - sr.offset);
                    tv.nbytes = nb;
                    tv.dtype = dt;
                    return tv;
                }
            }
            return {};
        };

        layers_.resize(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& r = records[i];
            const size_t gu_plane_b = static_cast<size_t>(r.E) * (2u * r.I) * r.D / 4u;
            const size_t gu_sc_b    = static_cast<size_t>(r.E) * ((2u * r.I) / 512u) * r.D * 2u;
            const size_t gu_rms_b   = static_cast<size_t>(r.E) * (2u * r.I) * 2u;
            const size_t gu_cs_b    = static_cast<size_t>(r.D) * 4u;

            const size_t dn_plane_b = static_cast<size_t>(r.E) * r.D * r.I / 4u;
            const size_t dn_sc_b    = static_cast<size_t>(r.E) * (r.D / 512u) * r.I * 2u;
            const size_t dn_rms_b   = static_cast<size_t>(r.E) * r.D * 2u;
            const size_t dn_cs_b    = static_cast<size_t>(r.I) * 4u;

            DynPrecMoeLayerView lv;
            lv.gu_w2       = make_tv(r.off_gu_w2,       gu_plane_b, DType::U32);
            lv.gu_w4       = make_tv(r.off_gu_w4,       gu_plane_b, DType::U32);
            lv.gu_w6       = make_tv(r.off_gu_w6,       gu_plane_b, DType::U32);
            lv.gu_sc       = make_tv(r.off_gu_sc,       gu_sc_b,    DType::F16);
            lv.gu_rms      = make_tv(r.off_gu_rms,      gu_rms_b,   DType::F16);
            lv.gu_col_sens = make_tv(r.off_gu_col_sens, gu_cs_b,    DType::F32);
            lv.dn_w2       = make_tv(r.off_dn_w2,       dn_plane_b, DType::U32);
            lv.dn_w4       = make_tv(r.off_dn_w4,       dn_plane_b, DType::U32);
            lv.dn_w6       = make_tv(r.off_dn_w6,       dn_plane_b, DType::U32);
            lv.dn_sc       = make_tv(r.off_dn_sc,       dn_sc_b,    DType::F16);
            lv.dn_rms      = make_tv(r.off_dn_rms,      dn_rms_b,   DType::F16);
            lv.dn_col_sens = make_tv(r.off_dn_col_sens, dn_cs_b,    DType::F32);
            lv.E = r.E;
            lv.D = r.D;
            lv.I = r.I;
            if (!lv.valid()) { release(); return false; }
            layers_[i] = std::move(lv);
        }

        mapped_bytes_ = fsz;
        ready_ = true;
        std::fprintf(stderr, "[dyn-prec-moe] Active MAP_SHARED MoE Cubic-246 cache: %.2f GiB (%zu layers, %zu MTLBuffer%s)\n",
                     double(fsz) / (1024.0 * 1024.0 * 1024.0), layers_.size(),
                     sub_ranges_.size(), sub_ranges_.size() == 1 ? "" : "s");
        return true;
    }
}

const DynPrecMoeLayerView& DynPrecMoeCache::layer(size_t idx) const {
    if (idx >= layers_.size()) throw std::out_of_range("DynPrecMoeCache::layer index out of range");
    return layers_[idx];
}

std::vector<id> DynPrecMoeCache::mtl_buffers() const {
    std::vector<id> out;
    out.reserve(sub_ranges_.size());
    for (const auto& sr : sub_ranges_) {
        if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
    }
    return out;
}

// ============================================================================
// DynPrecMoeEncoder
// ============================================================================
DynPrecMoeEncoder::~DynPrecMoeEncoder() { release(); }

void DynPrecMoeEncoder::release() {
    @autoreleasepool {
        ready_ = false;
        pso_route_gu_ = pso_gu_p1_ = pso_gu_p2_ = pso_gu_fused_ = nil;
        pso_route_dn_ = pso_dn_p1_ = pso_dn_p2_inj_ = nil;
        st_gu_ = l2_gu_ = l4_gu_ = l6_gu_ = yp_gu_ = nil;
        st_dn_ = l2_dn_ = l4_dn_ = l6_dn_ = yp_dn_ = nil;
    }
}

uint32_t DynPrecMoeEncoder::pick_sk_gu(uint32_t M, uint32_t K_top) noexcept {
    // Target ~256 simdgroups (6.4 sg/core on 40-core M4 Max) while keeping sk * M <= 16.
    const uint32_t base_tgs = std::max(1u, 2u * M * K_top);
    uint32_t sk = (256u + base_tgs - 1u) / base_tgs;
    if (sk > 16u) sk = 16u;
    if (sk == 0u) sk = 1u;
    return sk;
}

uint32_t DynPrecMoeEncoder::pick_sk_dn(uint32_t M, uint32_t K_top, uint32_t D) noexcept {
    const uint32_t n_rb = std::max(1u, D / 512u);
    const uint32_t base_tgs = std::max(1u, n_rb * M * K_top);
    uint32_t sk = (256u + base_tgs - 1u) / base_tgs;
    if (sk > 8u) sk = 8u;
    if (sk == 0u) sk = 1u;
    return sk;
}

bool DynPrecMoeEncoder::init(MetalContext& ctx, const std::string& shader_dir,
                             uint32_t D, uint32_t I, uint32_t K_top,
                             uint32_t HC, uint32_t max_m) {
    @autoreleasepool {
        release();
        if (D == 0u || (D % 512u) != 0u || I == 0u || (I % 512u) != 0u || K_top == 0u || max_m == 0u) {
            return false;
        }
        D_ = D; I_ = I; K_top_ = K_top; HC_ = HC; max_m_ = max_m;

        ctx.load_shader_file("dyn_prec_moe", shader_dir + "/dyn_prec_moe.metal");
        const PipelineHints h32 = PipelineHints::immutable_buffers(0u, /*tg_mult32=*/true);
        pso_route_gu_  = ctx.pipeline("dyn_prec_moe", "dyn_moe_route_gu",     h32);
        pso_gu_p1_     = ctx.pipeline("dyn_prec_moe", "dyn_moe_gu_p1",        h32);
        pso_gu_p2_     = ctx.pipeline("dyn_prec_moe", "dyn_moe_gu_p2_swiglu", h32);
        pso_gu_fused_  = ctx.pipeline("dyn_prec_moe", "dyn_moe_gu_fused",     h32);
        pso_route_dn_  = ctx.pipeline("dyn_prec_moe", "dyn_moe_route_dn",     h32);
        pso_dn_p1_     = ctx.pipeline("dyn_prec_moe", "dyn_moe_dn_p1",        h32);
        pso_dn_p2_inj_ = ctx.pipeline("dyn_prec_moe", "dyn_moe_dn_p2_inject", h32);

        if (!pso_route_gu_ || !pso_gu_p1_ || !pso_gu_p2_ || !pso_gu_fused_ ||
            !pso_route_dn_ || !pso_dn_p1_ || !pso_dn_p2_inj_) {
            release();
            return false;
        }

        // Compute worst-case sk * M across all M in 1..max_m so Yp buffers never overflow.
        max_sk_gu_ = 0u;
        max_sk_dn_ = 0u;
        for (uint32_t m = 1u; m <= max_m_; ++m) {
            max_sk_gu_ = std::max(max_sk_gu_, pick_sk_gu(m, K_top_) * m);
            max_sk_dn_ = std::max(max_sk_dn_, pick_sk_dn(m, K_top_, D_) * m);
        }

        const size_t max_slots = static_cast<size_t>(max_m_) * K_top_;
        st_gu_ = ctx.alloc_shared(static_cast<size_t>(max_m_) * sizeof(DynMoeRouteState));
        l2_gu_ = ctx.alloc_shared(static_cast<size_t>(max_m_) * D_ * sizeof(uint16_t));
        l4_gu_ = ctx.alloc_shared(static_cast<size_t>(max_m_) * D_ * sizeof(uint16_t));
        l6_gu_ = ctx.alloc_shared(static_cast<size_t>(max_m_) * D_ * sizeof(uint16_t));
        yp_gu_ = ctx.alloc_shared(static_cast<size_t>(max_sk_gu_) * K_top_ * (2u * I_) * sizeof(float));

        st_dn_ = ctx.alloc_shared(max_slots * sizeof(DynMoeRouteState));
        l2_dn_ = ctx.alloc_shared(max_slots * I_ * sizeof(uint16_t));
        l4_dn_ = ctx.alloc_shared(max_slots * I_ * sizeof(uint16_t));
        l6_dn_ = ctx.alloc_shared(max_slots * I_ * sizeof(uint16_t));
        yp_dn_ = ctx.alloc_shared(static_cast<size_t>(max_sk_dn_) * K_top_ * D_ * sizeof(float));

        ready_ = (st_gu_ && l2_gu_ && l4_gu_ && l6_gu_ && yp_gu_ &&
                  st_dn_ && l2_dn_ && l4_dn_ && l6_dn_ && yp_dn_);
        if (!ready_) release();
        return ready_;
    }
}

void DynPrecMoeEncoder::encode_gu_dn_inject(id enc_id,
                                            const DynPrecMoeLayerView& lv,
                                            const TensorView& sh_dn_w,
                                            const TensorView& sh_dn_s,
                                            const TensorView& sh_dn_b,
                                            id x, id idx, id wt, id sg, id mid,
                                            id y, id h, id inject,
                                            uint32_t M,
                                            DynPrecMode mode,
                                            bool inject_hc,
                                            bool use_fused_gu,
                                            DynMoeLamMode lam_mode,
                                            float lam_override) const {
    if (!ready_ || !lv.valid() || M == 0u || M > max_m_) {
        throw std::runtime_error("DynPrecMoeEncoder::encode_gu_dn_inject: invalid state or M");
    }
    if (lv.D != D_ || lv.I != I_) {
        throw std::runtime_error("DynPrecMoeEncoder::encode_gu_dn_inject: layer D/I mismatch");
    }

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto barrier = [&]() {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    };
    auto set_tv = [&](const TensorView& tv, NSUInteger index) {
        [enc setBuffer:(id<MTLBuffer>)tv.buffer offset:tv.offset atIndex:index];
    };

    const float lam_val = (lam_override >= 0.0f) ? lam_override : dyn_prec_moe_lambda_rel(mode);
    const uint32_t sk_gu = pick_sk_gu(M, K_top_);
    const uint32_t sk_dn = pick_sk_dn(M, K_top_, D_);
    const uint32_t slots = M * K_top_;

    DynMoeParams p{};
    p.M        = M;
    p.D        = D_;
    p.I        = I_;
    p.K_top    = K_top_;
    p.HC       = inject_hc ? HC_ : 0u;
    p.sk       = sk_gu;
    p.lam_mode = static_cast<uint32_t>(lam_mode);
    p.lam      = lam_val;

    // 1. Per-token deterministic GU column router (shared across W_G, W_U and all K_top experts of token m!)
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_route_gu_];
    [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:0];
    set_tv(lv.gu_col_sens, 1);
    [enc setBuffer:(id<MTLBuffer>)st_gu_ offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)l2_gu_ offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)l4_gu_ offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)l6_gu_ offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // 2. Routed Gate + Up + H_32 inverse + SwiGLU -> MID[0 .. M*K_top)
    if (use_fused_gu && M >= 4u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu_fused_];
        set_tv(lv.gu_w2,  0);
        set_tv(lv.gu_w4,  1);
        set_tv(lv.gu_w6,  2);
        set_tv(lv.gu_sc,  3);
        set_tv(lv.gu_rms, 4);
        [enc setBuffer:(id<MTLBuffer>)x     offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)idx   offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)l2_gu_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)l4_gu_ offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)l6_gu_ offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)st_gu_ offset:0 atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)mid   offset:0 atIndex:11];
        [enc setBytes:&p length:sizeof(p) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(I_ / 512u, slots, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu_p1_];
        set_tv(lv.gu_w2, 0);
        set_tv(lv.gu_w4, 1);
        set_tv(lv.gu_w6, 2);
        set_tv(lv.gu_sc, 3);
        [enc setBuffer:(id<MTLBuffer>)x      offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)idx    offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)l2_gu_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)l4_gu_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)l6_gu_ offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)st_gu_ offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)yp_gu_ offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((2u * I_) / 512u, slots, sk_gu) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu_p2_];
        [enc setBuffer:(id<MTLBuffer>)yp_gu_ offset:0 atIndex:0];
        set_tv(lv.gu_rms, 1);
        [enc setBuffer:(id<MTLBuffer>)idx    offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)mid    offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(I_ / 32u, slots, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    }

    // 3. Per-slot deterministic Down column router (exploits ~50% SwiGLU sparsity!)
    p.sk = sk_dn;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_route_dn_];
    [enc setBuffer:(id<MTLBuffer>)mid offset:0 atIndex:0];
    set_tv(lv.dn_col_sens, 1);
    [enc setBuffer:(id<MTLBuffer>)st_dn_ offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)l2_dn_ offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)l4_dn_ offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)l6_dn_ offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // 4. Routed Down Cubic-246 L2-Split-K GEMV
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn_p1_];
    set_tv(lv.dn_w2, 0);
    set_tv(lv.dn_w4, 1);
    set_tv(lv.dn_w6, 2);
    set_tv(lv.dn_sc, 3);
    [enc setBuffer:(id<MTLBuffer>)mid    offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)idx    offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)l2_dn_ offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)l4_dn_ offset:0 atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)l6_dn_ offset:0 atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)st_dn_ offset:0 atIndex:9];
    [enc setBuffer:(id<MTLBuffer>)yp_dn_ offset:0 atIndex:10];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(D_ / 512u, slots, sk_dn) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    barrier();

    // 5. L2 reduce + H_32 inverse + deterministic slot-order weighted sum + Q4_G64 shared Down + Y & HC inject
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn_p2_inj_];
    [enc setBuffer:(id<MTLBuffer>)yp_dn_ offset:0 atIndex:0];
    set_tv(lv.dn_rms, 1);
    set_tv(sh_dn_w,   2);
    set_tv(sh_dn_s,   3);
    set_tv(sh_dn_b,   4);
    [enc setBuffer:(id<MTLBuffer>)mid    offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)idx    offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)wt     offset:0 atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)sg     offset:0 atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)y      offset:0 atIndex:9];
    [enc setBuffer:(id<MTLBuffer>)(h ? h : y)           offset:0 atIndex:10];
    [enc setBuffer:(id<MTLBuffer>)(inject ? inject : y) offset:0 atIndex:11];
    [enc setBytes:&p length:sizeof(p) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(D_ / 32u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

} // namespace mi
