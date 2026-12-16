// Apple9 Zero-LUT QTIP-256st (L=8) Bitshift Trellis MoE Cache & Metal 3.0 Encoder.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonDigest.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define MOMETAL_QTIP_NEON 1
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define MOMETAL_QTIP_NEON_FP16 1
#else
#define MOMETAL_QTIP_NEON_FP16 0
#endif
#else
#define MOMETAL_QTIP_NEON 0
#define MOMETAL_QTIP_NEON_FP16 0
#endif

#include "json.hpp"
#include "metal_ctx.hpp"
#include "options.hpp"
#include "qtip_moe_cache.hpp"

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
#include <numeric>
#include <set>
#include <stdexcept>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace fs = std::filesystem;

namespace mi {

namespace {

constexpr char     kQtipMoeMagic[16] = {'M','O','M','E','T','A','L','_','Q','T','I','P','M','O','E','1'};
constexpr uint64_t kQtipMoeVersion   = 1ull;
constexpr uint64_t kMaxStHeaderBytes = 100ull * 1024ull * 1024ull;
constexpr size_t   kSectionAlign     = 4096u;
constexpr uint32_t kTrellisL         = 8u;
constexpr uint32_t kTrellisS         = 1u << kTrellisL; // 256 states

struct alignas(8) QtipMoeHeader {
    char     magic[16];
    uint64_t version;
    uint64_t fp_lo;
    uint64_t fp_hi;
    uint32_t num_layers;
    uint32_t data_start_off;
    uint64_t total_file_bytes;
    uint32_t mode_u32;
    uint32_t reserved;
};
static_assert(sizeof(QtipMoeHeader) == 64, "QtipMoeHeader must be 64 bytes");

struct alignas(8) QtipMoeLayerRecord {
    uint64_t off_gate_pay;
    uint64_t off_gate_tail;
    uint64_t off_gate_sc;
    uint64_t off_up_pay;
    uint64_t off_up_tail;
    uint64_t off_up_sc;
    uint64_t off_dn_pay;
    uint64_t off_dn_tail;
    uint64_t off_dn_sc;
    uint32_t layer_idx;
    uint32_t E;
    uint32_t D;
    uint32_t I;
    uint32_t rate_u32;   // gate_proj QtipRate (and legacy uniform rate when reserved==0)
    uint32_t seed_gu;
    uint32_t seed_dn;
    uint32_t reserved;   // bits 0..7 = rate_up, bits 8..15 = rate_down (0 => inherit rate_u32)
};
static_assert(sizeof(QtipMoeLayerRecord) == 104, "QtipMoeLayerRecord must be 104 bytes");

inline uint32_t pack_record_subrates(QtipRate rg, QtipRate ru, QtipRate rd) noexcept {
    if (rg == QtipRate::NativeQ4 || (ru == rg && rd == rg)) return 0u;
    return (static_cast<uint32_t>(ru) & 0xFFu) | ((static_cast<uint32_t>(rd) & 0xFFu) << 8u);
}

inline void unpack_record_rates(const QtipMoeLayerRecord& r,
                                QtipRate& out_g, QtipRate& out_u, QtipRate& out_d) noexcept {
    out_g = static_cast<QtipRate>(r.rate_u32);
    if (out_g == QtipRate::NativeQ4 || r.reserved == 0u) {
        out_u = out_g;
        out_d = out_g;
        return;
    }
    const uint32_t ru_u = r.reserved & 0xFFu;
    const uint32_t rd_u = (r.reserved >> 8u) & 0xFFu;
    out_u = (ru_u != 0u) ? static_cast<QtipRate>(ru_u) : out_g;
    out_d = (rd_u != 0u) ? static_cast<QtipRate>(rd_u) : out_g;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) { if (fd >= 0) close(fd); fd = f; }
};

struct RawShardMap {
    void*  ptr  = nullptr;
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
            if (ptr && ptr != MAP_FAILED && size > 0) {
                madvise(ptr, size, MADV_DONTNEED);
                munmap(ptr, size);
            }
            ptr = o.ptr; size = o.size; o.ptr = nullptr; o.size = 0;
        }
        return *this;
    }
    RawShardMap(const RawShardMap&) = delete;
    RawShardMap& operator=(const RawShardMap&) = delete;
};

struct RawTensorLoc {
    size_t shard_idx   = 0;
    size_t byte_offset = 0;
    size_t nbytes      = 0;
    DType  dtype       = DType::UNKNOWN;
    std::vector<int64_t> shape;
};

struct ShardFingerprint {
    std::string path;
    std::string basename;
    uint64_t size       = 0;
    int64_t  mtime_sec  = 0;
    int64_t  mtime_nsec = 0;
};

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    __fp16 v = 0;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

inline uint16_t f32_to_fp16(float f) noexcept {
    __fp16 v = static_cast<__fp16>(f);
    uint16_t h = 0;
    std::memcpy(&h, &v, 2);
    return h;
}

inline float read_scale16(const uint8_t* ptr, size_t idx, DType dt) noexcept {
    uint16_t raw = 0;
    std::memcpy(&raw, ptr + idx * 2u, 2);
    return (dt == DType::F16) ? fp16_to_f32(raw) : bf16_to_f32(raw);
}

bool pwrite_all(int fd, const uint8_t* data, size_t nbytes, off_t off) {
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        const ssize_t w = pwrite(fd, data + done, chunk, off + static_cast<off_t>(done));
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

void compute_fingerprint(const std::vector<ShardFingerprint>& shards,
                         const std::vector<QtipMoeLayerSpec>& specs,
                         QtipMoeMode mode,
                         const std::string& hessian_path,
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

    feed(kQtipMoeMagic, sizeof(kQtipMoeMagic));
    feed(&kQtipMoeVersion, sizeof(kQtipMoeVersion));
    feed_str("qtip256st_l8_v2_fwht256_poly7bt_v2");
    const uint32_t mode_u = static_cast<uint32_t>(mode);
    feed(&mode_u, sizeof(mode_u));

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
        const uint32_t r_u = static_cast<uint32_t>(sp.eff_rate_gate());
        feed(&r_u, sizeof(r_u));
        const uint32_t sub_u = pack_record_subrates(sp.eff_rate_gate(), sp.eff_rate_up(), sp.eff_rate_down());
        if (sub_u != 0u) feed(&sub_u, sizeof(sub_u));
        feed(&sp.seed_gu, sizeof(sp.seed_gu));
        feed(&sp.seed_dn, sizeof(sp.seed_dn));
    }

    if (!hessian_path.empty()) {
        struct stat hst{};
        if (stat(hessian_path.c_str(), &hst) == 0) {
            feed_str("blk256_ldlq_damp1_hopt_v1");
            feed_str(fs::path(hessian_path).filename().string());
            const uint64_t hsz = static_cast<uint64_t>(hst.st_size);
            const int64_t hm1 = static_cast<int64_t>(hst.st_mtimespec.tv_sec);
            const int64_t hm2 = static_cast<int64_t>(hst.st_mtimespec.tv_nsec);
            feed(&hsz, sizeof(hsz));
            feed(&hm1, sizeof(hm1));
            feed(&hm2, sizeof(hm2));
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

// ============================================================================
// Zero-LUT 1Mul + 0x3C00 Half2 BitTrick + Odd Poly7 Gaussian Shaper (V=2)
// Exact binary16-representable constants match shaders/qtip_moe.metal `qtip_poly7_bt`
// with 0 bit diffs across all 65,536 FP16 edge weights!
// ============================================================================
inline void eval_poly7_bt_f16(uint32_t edge, uint16_t& out0_bits, uint16_t& out1_bits) noexcept {
    uint32_t h = edge * 0x9E3779B1u;
    h ^= (h >> 16u);
    // Metal `qtip_poly7_bt` computes `.yx` swap: out0 = hi16 lane, out1 = lo16 lane.
    const uint16_t u0_b = static_cast<uint16_t>(((h >> 16u) & 0x03FFu) | 0x3C00u);
    const uint16_t u1_b = static_cast<uint16_t>((h & 0x03FFu) | 0x3C00u);

    constexpr float kC2  =  2.0f;
    constexpr float kCm3 = -2.998046875f;
    constexpr float kC1  =  0.98583984375f;
    constexpr float kC3  =  3.306640625f;
    constexpr float kC5  = -7.77734375f;
    constexpr float kC7  =  6.16015625f;

#if MOMETAL_QTIP_NEON_FP16
    uint16_t pb[4] = {u0_b, u1_b, 0x3C00u, 0x3C00u};
    float16x4_t vu;
    std::memcpy(&vu, pb, sizeof(pb));
    const float16x4_t vz  = vfma_f16(vdup_n_f16(static_cast<__fp16>(kCm3)), vu, vdup_n_f16(static_cast<__fp16>(kC2)));
    const float16x4_t vzz = vmul_f16(vz, vz);
    float16x4_t vp        = vfma_f16(vdup_n_f16(static_cast<__fp16>(kC5)), vzz, vdup_n_f16(static_cast<__fp16>(kC7)));
    vp                    = vfma_f16(vdup_n_f16(static_cast<__fp16>(kC3)), vzz, vp);
    vp                    = vfma_f16(vdup_n_f16(static_cast<__fp16>(kC1)), vzz, vp);
    const float16x4_t vr  = vmul_f16(vz, vp);
    uint16_t ob[4];
    std::memcpy(ob, &vr, sizeof(ob));
    out0_bits = ob[0];
    out1_bits = ob[1];
#else
    auto eval_lane = [](uint16_t u_bits) noexcept -> uint16_t {
        auto fma16 = [](__fp16 a, __fp16 b, __fp16 c) noexcept -> __fp16 {
            return static_cast<__fp16>(std::fmaf(static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)));
        };
        __fp16 u = 0;
        std::memcpy(&u, &u_bits, 2);
        const __fp16 z  = fma16(u, static_cast<__fp16>(kC2), static_cast<__fp16>(kCm3));
        const __fp16 zz = static_cast<__fp16>(static_cast<float>(z) * static_cast<float>(z));
        __fp16 p        = fma16(zz, static_cast<__fp16>(kC7), static_cast<__fp16>(kC5));
        p               = fma16(zz, p, static_cast<__fp16>(kC3));
        p               = fma16(zz, p, static_cast<__fp16>(kC1));
        const __fp16 r  = static_cast<__fp16>(static_cast<float>(z) * static_cast<float>(p));
        uint16_t bits = 0;
        std::memcpy(&bits, &r, 2);
        return bits;
    };
    out0_bits = eval_lane(u0_b);
    out1_bits = eval_lane(u1_b);
#endif
}

struct CodebookSoaF32 {
    uint32_t B = 0;
    uint32_t V = 0;
    uint32_t pay_u32 = 0;
    uint32_t n_edges = 0;
    std::vector<float>  ev0;   // [n_edges] exact FP16-rounded values
    std::vector<float>  ev1;   // [n_edges] exact FP16-rounded values (V=2)
    std::vector<__fp16> e0_h;  // [n_edges] FP16 for 8-wide NEON Viterbi
    std::vector<__fp16> e1_h;  // [n_edges] FP16 for 8-wide NEON Viterbi
    std::vector<__fp16> en2_h; // [n_edges] 0.5 * (e0^2 + e1^2) in FP16
};

CodebookSoaF32 make_codebook_soa_f32(QtipRate rate) {
    CodebookSoaF32 cb;
    if (!qtip_rate_params(rate, cb.B, cb.V, cb.pay_u32, cb.n_edges)) {
        throw std::invalid_argument("QtipMoeCache: invalid QtipRate");
    }
    std::vector<uint16_t> lut_f16;
    QtipMoeCache::build_codebook_f16(rate, lut_f16);
    cb.ev0.resize(cb.n_edges);
    cb.ev1.resize(cb.n_edges);
    cb.e0_h.resize(cb.n_edges);
    cb.e1_h.resize(cb.n_edges);
    cb.en2_h.resize(cb.n_edges);
    for (uint32_t c = 0u; c < cb.n_edges; ++c) {
        const float f0 = fp16_to_f32(lut_f16[2u * c]);
        const float f1 = fp16_to_f32(lut_f16[2u * c + 1u]);
        cb.ev0[c]   = f0;
        cb.ev1[c]   = f1;
        cb.e0_h[c]  = static_cast<__fp16>(f0);
        cb.e1_h[c]  = static_cast<__fp16>(f1);
        cb.en2_h[c] = static_cast<__fp16>(0.5f * (f0 * f0 + f1 * f1));
    }
    return cb;
}

// In-place length-256 normalized Sylvester Walsh-Hadamard transform (H_256 / 16).
inline void fwht256_inplace(float* v) noexcept {
    for (uint32_t step = 1u; step < 256u; step <<= 1u) {
        const uint32_t stride = step << 1u;
        for (uint32_t i = 0u; i < 256u; i += stride) {
            for (uint32_t j = 0u; j < step; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + step];
                v[i + j]        = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    constexpr float kInvSqrt256 = 0.0625f;
    for (uint32_t i = 0u; i < 256u; ++i) v[i] *= kInvSqrt256;
}

inline void write_bits_lsb(uint32_t* dst, uint64_t bit_pos, uint32_t val, uint32_t nbits) noexcept {
    const uint64_t w = bit_pos >> 5ull;
    const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ull);
    const uint64_t v = (static_cast<uint64_t>(val) & ((1ull << nbits) - 1ull)) << sh;
    dst[w] |= static_cast<uint32_t>(v & 0xFFFFFFFFull);
    if (sh + nbits > 32u) {
        dst[w + 1ull] |= static_cast<uint32_t>(v >> 32ull);
    }
}

inline uint32_t read_bits_lsb(const uint32_t* src, uint64_t bit_pos, uint32_t mask) noexcept {
    const uint64_t w = bit_pos >> 5ull;
    const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ull);
    if (sh == 0u) return src[w] & mask;
    if (sh + 15u <= 32u) return (src[w] >> sh) & mask;
    return ((src[w] >> sh) | (src[w + 1ull] << (32u - sh))) & mask;
}

// ============================================================================
// Exact L=8 V=2 Bitshift-Trellis Viterbi Encoder (8-Wide FP16 NEON + Scalar)
// Sliding-window invariant:
//   bits[t*B .. t*B+B-1] = lo_t  (t in 0..127),  bits[128*B .. 128*B+7] = s_128 (tail byte)
//   edge_t = (s_{t+1} << B) | lo_t,  s_t = ((s_{t+1} & keep_mask) << B) | lo_t
// Both `s_t` and `edge_t` are 100% unit-stride contiguous over `lo in [0 .. 2^B-1]`!
// ============================================================================
struct ViterbiScratch {
    alignas(16) __fp16 dp_ha[kTrellisS];
    alignas(16) __fp16 dp_hb[kTrellisS];
    alignas(16) float  dp_fa[kTrellisS];
    alignas(16) float  dp_fb[kTrellisS];
    uint8_t  bp[128u * kTrellisS]; // T=128 steps x 256 states = 32 KiB (L1 resident!)
    uint32_t blk_buf[32];          // max pay_u32=28 + tail word
};

void viterbi_encode_block256(const float* blk_in,
                             float sc,
                             const CodebookSoaF32& cb,
                             ViterbiScratch& st,
                             uint32_t* out_pay_lane,
                             uint8_t*  out_tail_lane,
                             float*    out_w_hat_blk) noexcept {
    constexpr uint32_t T = 128u;
    const uint32_t B         = cb.B;
    const uint32_t P         = 1u << B; // 16, 32, 64, or 128 (always multiple of 16!)
    const uint32_t keep_mask = (1u << (kTrellisL - B)) - 1u;
    const float*   ev0       = cb.ev0.data();
    const float*   ev1       = cb.ev1.data();

#if MOMETAL_QTIP_NEON_FP16
    const __fp16* e0_h  = cb.e0_h.data();
    const __fp16* e1_h  = cb.e1_h.data();
    const __fp16* en2_h = cb.en2_h.data();

    __fp16* dp_cur = st.dp_ha;
    __fp16* dp_nxt = st.dp_hb;
    std::memset(dp_cur, 0, sizeof(__fp16) * kTrellisS);

    const uint16x8_t v16   = vdupq_n_u16(16u);
    const uint16x8_t vini0 = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    const uint16x8_t vini1 = {8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u};
    const float16x8_t vinf = vdupq_n_f16(static_cast<__fp16>(60000.0f));
    const uint16x8_t  vfff = vdupq_n_u16(0xFFFFu);

    for (uint32_t t = 0u; t < T; ++t) {
        const float16x8_t vnw0 = vdupq_n_f16(static_cast<__fp16>(-blk_in[2u * t]));
        const float16x8_t vnw1 = vdupq_n_f16(static_cast<__fp16>(-blk_in[2u * t + 1u]));
        uint8_t* bpt = st.bp + static_cast<size_t>(t) * kTrellisS;

        for (uint32_t sn = 0u; sn < kTrellisS; ++sn) {
            const __fp16* cp = dp_cur + ((sn & keep_mask) << B);
            const uint32_t ed_base = sn << B;
            const __fp16* p0 = e0_h  + ed_base;
            const __fp16* p1 = e1_h  + ed_base;
            const __fp16* pn = en2_h + ed_base;

            float16x8_t vm0 = vinf, vm1 = vinf;
            uint16x8_t  vi0 = vdupq_n_u16(0u), vi1 = vdupq_n_u16(0u);
            uint16x8_t  vl0 = vini0, vl1 = vini1;

            for (uint32_t lo = 0u; lo < P; lo += 16u) {
                float16x8_t c0 = vfmaq_f16(vld1q_f16(pn + lo), vnw0, vld1q_f16(p0 + lo));
                float16x8_t c1 = vfmaq_f16(vld1q_f16(pn + lo + 8u), vnw0, vld1q_f16(p0 + lo + 8u));
                c0 = vfmaq_f16(c0, vnw1, vld1q_f16(p1 + lo));
                c1 = vfmaq_f16(c1, vnw1, vld1q_f16(p1 + lo + 8u));
                c0 = vaddq_f16(c0, vld1q_f16(cp + lo));
                c1 = vaddq_f16(c1, vld1q_f16(cp + lo + 8u));

                const uint16x8_t m0 = vcltq_f16(c0, vm0);
                const uint16x8_t m1 = vcltq_f16(c1, vm1);
                vm0 = vbslq_f16(m0, c0, vm0);
                vm1 = vbslq_f16(m1, c1, vm1);
                vi0 = vbslq_u16(m0, vl0, vi0);
                vi1 = vbslq_u16(m1, vl1, vi1);
                vl0 = vaddq_u16(vl0, v16);
                vl1 = vaddq_u16(vl1, v16);
            }
            const uint16x8_t mc = vcltq_f16(vm1, vm0);
            const float16x8_t vm = vbslq_f16(mc, vm1, vm0);
            const uint16x8_t  vi = vbslq_u16(mc, vi1, vi0);
            const __fp16 mval = vminvq_f16(vm);
            const uint16x8_t eq = vceqq_f16(vm, vdupq_n_f16(mval));
            dp_nxt[sn] = mval;
            bpt[sn]    = static_cast<uint8_t>(vminvq_u16(vbslq_u16(eq, vi, vfff)));
        }

        // Re-center every 4 steps so FP16 cumulative costs stay in [0, ~16] with full mantissa precision!
        if ((t & 3u) == 3u) {
            float16x8_t gmin = vinf;
            for (uint32_t s = 0u; s < kTrellisS; s += 8u) {
                gmin = vminq_f16(gmin, vld1q_f16(dp_nxt + s));
            }
            const float16x8_t vsub = vdupq_n_f16(vminvq_f16(gmin));
            for (uint32_t s = 0u; s < kTrellisS; s += 8u) {
                vst1q_f16(dp_cur + s, vsubq_f16(vld1q_f16(dp_nxt + s), vsub));
            }
        } else {
            std::swap(dp_cur, dp_nxt);
        }
    }

    uint32_t best_sn = 0u;
    float best_val = static_cast<float>(dp_cur[0]);
    for (uint32_t s = 1u; s < kTrellisS; ++s) {
        const float v = static_cast<float>(dp_cur[s]);
        if (v < best_val) { best_val = v; best_sn = s; }
    }
#else
    float* dp_cur = st.dp_fa;
    float* dp_nxt = st.dp_fb;
    std::memset(dp_cur, 0, sizeof(float) * kTrellisS);

    for (uint32_t t = 0u; t < T; ++t) {
        const float x0 = blk_in[2u * t], x1 = blk_in[2u * t + 1u];
        uint8_t* bpt = st.bp + static_cast<size_t>(t) * kTrellisS;
        for (uint32_t sn = 0u; sn < kTrellisS; ++sn) {
            const uint32_t sp_base = (sn & keep_mask) << B;
            const uint32_t ed_base = sn << B;
            float best_c = 1e30f;
            uint8_t best_lo = 0u;
            for (uint32_t lo = 0u; lo < P; ++lo) {
                const uint32_t edge = ed_base | lo;
                const float d0 = x0 - ev0[edge];
                const float d1 = x1 - ev1[edge];
                const float c = dp_cur[sp_base | lo] + 0.5f * (d0 * d0 + d1 * d1);
                if (c < best_c) { best_c = c; best_lo = static_cast<uint8_t>(lo); }
            }
            dp_nxt[sn] = best_c;
            bpt[sn]    = best_lo;
        }
        std::swap(dp_cur, dp_nxt);
    }

    uint32_t best_sn = 0u;
    float best_val = dp_cur[0];
    for (uint32_t s = 1u; s < kTrellisS; ++s) {
        if (dp_cur[s] < best_val) { best_val = dp_cur[s]; best_sn = s; }
    }
#endif

    std::memset(st.blk_buf, 0, sizeof(uint32_t) * (cb.pay_u32 + 2u));
    *out_tail_lane = static_cast<uint8_t>(best_sn & 0xFFu);

    uint32_t sn = best_sn;
    for (int t = static_cast<int>(T) - 1; t >= 0; --t) {
        const uint32_t lo   = st.bp[static_cast<size_t>(t) * kTrellisS + sn];
        const uint32_t edge = (sn << B) | lo;
        write_bits_lsb(st.blk_buf, static_cast<uint64_t>(t) * B, lo, B);
        if (out_w_hat_blk) {
            out_w_hat_blk[2u * static_cast<uint32_t>(t)]      = ev0[edge] * sc;
            out_w_hat_blk[2u * static_cast<uint32_t>(t) + 1u] = ev1[edge] * sc;
        }
        sn = ((sn & keep_mask) << B) | lo;
    }

    for (uint32_t w = 0u; w < cb.pay_u32; ++w) {
        out_pay_lane[static_cast<size_t>(w) * 32u] = st.blk_buf[w];
    }
}

// Dequantizes one expert `e` of 3D BF16 `[E, row_stride_rows, K]` (with optional row offset for fused gate_up_proj) into FP32 `[N, K]`.
void dequant_bf16_expert(const uint8_t* w_bytes, uint32_t e, uint32_t N, uint32_t K,
                         size_t row_stride_elems, size_t row_offset_elems, float* dst) {
    const uint8_t* src = w_bytes + (static_cast<size_t>(e) * row_stride_elems + row_offset_elems) * 2u;
    const size_t total = static_cast<size_t>(N) * K;
    for (size_t idx = 0u; idx < total; ++idx) {
        uint16_t raw = 0u;
        std::memcpy(&raw, src + idx * 2u, 2u);
        dst[idx] = bf16_to_f32(raw);
    }
}

void madvise_dontneed_range(const RawShardMap& m, size_t byte_offset, size_t nbytes, size_t page_size) {
    if (!m.ptr || m.ptr == MAP_FAILED || nbytes == 0 || page_size == 0) return;
    const size_t aligned_beg = byte_offset & ~(page_size - 1u);
    const size_t end = std::min(m.size, byte_offset + nbytes);
    if (end > aligned_beg) {
        madvise(reinterpret_cast<uint8_t*>(m.ptr) + aligned_beg, end - aligned_beg, MADV_DONTNEED);
    }
}

// Dequantizes one expert `e` of 3D MLX Q4_G64 `[E, N, K/8]` into FP32 `[N, K]`.
void dequant_q4_g64_expert(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                           DType sb_dtype, uint32_t e, uint32_t N, uint32_t K, float* dst) {
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const size_t exp_w_off = static_cast<size_t>(e) * N * KW;
    const size_t exp_s_off = static_cast<size_t>(e) * N * G;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_bytes) + exp_w_off;

    for (uint32_t r = 0u; r < N; ++r) {
        const uint32_t* wr = w32 + static_cast<size_t>(r) * KW;
        float* dr = dst + static_cast<size_t>(r) * K;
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

void encode_expert_matrix_into(const float* W_raw,
                               uint32_t N, uint32_t K,
                               const CodebookSoaF32& cb,
                               uint32_t fwht_seed,
                               bool apply_fwht,
                               ViterbiScratch& vsc,
                               std::vector<float>& row_buf,
                               uint32_t* out_pay,
                               uint8_t*  out_tail,
                               uint16_t* out_scales,
                               float*    out_W_rot_hat) {
    const uint32_t n_kblks = K >> 8u;
    const size_t blk_pay_stride = static_cast<size_t>(cb.pay_u32) * 32u;
    row_buf.resize(K);

    // Precompute deterministic Block-256 FWHT signs once per call.
    std::vector<float> signs;
    if (apply_fwht) {
        signs.resize(K);
        for (uint32_t k = 0u; k < K; ++k) signs[k] = QtipMoeCache::fwht_sign(fwht_seed, k);
    }

    for (uint32_t n = 0u; n < N; ++n) {
        const float* src_row = W_raw + static_cast<size_t>(n) * K;
        if (apply_fwht) {
            for (uint32_t k = 0u; k < K; ++k) row_buf[k] = src_row[k] * signs[k];
            for (uint32_t kb = 0u; kb < n_kblks; ++kb) fwht256_inplace(row_buf.data() + kb * 256u);
        } else {
            std::memcpy(row_buf.data(), src_row, static_cast<size_t>(K) * sizeof(float));
        }

        double s2 = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            const double v = static_cast<double>(row_buf[k]);
            s2 += v * v;
        }
        float rms = static_cast<float>(std::sqrt(s2 / static_cast<double>(K) + 1e-12));
        uint16_t sc_h = f32_to_fp16(rms);
        float sc = fp16_to_f32(sc_h);
        if (sc <= 0.0f) {
            sc_h = f32_to_fp16(1e-4f);
            sc = fp16_to_f32(sc_h);
        }
        out_scales[n] = sc_h;
        const float inv_sc = 1.0f / sc;

        const uint32_t rg = n >> 5u;
        const uint32_t ln = n & 31u;
        float blk_norm[256];
        for (uint32_t kb = 0u; kb < n_kblks; ++kb) {
            const float* src_blk = row_buf.data() + kb * 256u;
            for (uint32_t i = 0u; i < 256u; ++i) blk_norm[i] = src_blk[i] * inv_sc;
            uint32_t* pay_dst  = out_pay  + (static_cast<size_t>(rg) * n_kblks + kb) * blk_pay_stride + ln;
            uint8_t*  tail_dst = out_tail + (static_cast<size_t>(rg) * n_kblks + kb) * 32u + ln;
            float*    hat_dst  = out_W_rot_hat ? (out_W_rot_hat + static_cast<size_t>(n) * K + kb * 256u) : nullptr;
            viterbi_encode_block256(blk_norm, sc, cb, vsc, pay_dst, tail_dst, hat_dst);
        }
    }
}

void proj_byte_sizes(uint32_t E, uint32_t N, uint32_t K, QtipRate rate,
                     size_t& out_pay_b, size_t& out_tail_b, size_t& out_sc_b) noexcept {
    uint32_t B = 0u, V = 0u, pay_u32 = 0u, n_edges = 0u;
    if (!qtip_rate_params(rate, B, V, pay_u32, n_edges)) {
        out_pay_b = out_tail_b = out_sc_b = 0u;
        return;
    }
    const size_t n_kblks = K / 256u;
    out_pay_b  = static_cast<size_t>(E) * N * n_kblks * pay_u32 * 4u;
    out_tail_b = static_cast<size_t>(E) * N * n_kblks;
    out_sc_b   = static_cast<size_t>(E) * N * 2u;
}

// Double-precision length-256 normalized Sylvester Walsh-Hadamard transform (H_256 / 16) for exact Hessian rotation.
inline void fwht256_inplace_f64(double* v) noexcept {
    for (uint32_t step = 1u; step < 256u; step <<= 1u) {
        const uint32_t stride = step << 1u;
        for (uint32_t i = 0u; i < 256u; i += stride) {
            for (uint32_t j = 0u; j < step; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + step];
                v[i + j]        = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    constexpr double kInvSqrt256 = 0.0625;
    for (uint32_t i = 0u; i < 256u; ++i) v[i] *= kInvSqrt256;
}

struct CalibHessianStore {
    bool loaded = false;
    uint32_t num_layers = 0;
    uint32_t D = 0;
    uint32_t I = 0;
    uint64_t total_tokens = 0;
    std::vector<float> h_gu; // [num_layers, D * D] row-major symmetric
};

bool load_calib_hessians(const std::string& path, CalibHessianStore& out) {
    out = CalibHessianStore{};
    if (path.empty()) return false;
    ScopedFd fd(open(path.c_str(), O_RDONLY | O_NOFOLLOW));
    if (fd.fd < 0) return false;
    struct alignas(8) HessHdr {
        char magic[16];
        uint32_t version;
        uint32_t num_layers;
        uint32_t D;
        uint32_t I;
        uint32_t K;
        uint32_t flags;
        uint64_t total_tokens;
        uint64_t total_dn_rows;
        uint64_t pad0;
    };
    HessHdr hdr{};
    if (pread(fd.fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, "MOMETAL_QTIP_H1\0", 16) != 0 || hdr.version != 1u ||
        hdr.num_layers == 0u || hdr.D == 0u || (hdr.D % 256u) != 0u) {
        return false;
    }
    const size_t gu_elems = static_cast<size_t>(hdr.num_layers) * hdr.D * hdr.D;
    out.h_gu.resize(gu_elems);
    size_t done = 0u;
    const size_t need = gu_elems * sizeof(float);
    uint8_t* dst = reinterpret_cast<uint8_t*>(out.h_gu.data());
    while (done < need) {
        const size_t chunk = std::min<size_t>(need - done, 64ull * 1024ull * 1024ull);
        const ssize_t r = pread(fd.fd, dst + done, chunk, static_cast<off_t>(sizeof(hdr) + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            out = CalibHessianStore{};
            return false;
        }
        done += static_cast<size_t>(r);
    }
    out.loaded       = true;
    out.num_layers   = hdr.num_layers;
    out.D            = hdr.D;
    out.I            = hdr.I;
    out.total_tokens = hdr.total_tokens;
    return true;
}

// Rotates H (K x K symmetric) by Q = diag(s) * blkdiag(H_256), applies shrunk regularization
// H_reg = Q^T H Q + damp * mean(diag) * I, and computes exact Block-256 LDL factorization
// H_reg = L_B D_B L_B^T via Accelerate LAPACK (dpotrf_ + dpotrs_ + cblas_dgemm).
// Output:
//   out_h_reg_f32: [K, K] row-major FP32 (for GPU H-optimal scale s*)
//   out_L_rows[j]: [256, j * 256] row-major FP32 for j = 1..nb-1, containing [L_{j,0} | ... | L_{j,j-1}]
bool compute_block256_ldl(const float* H_raw,
                          uint32_t K,
                          uint32_t seed,
                          double damp,
                          std::vector<float>& out_h_reg_f32,
                          std::vector<std::vector<float>>& out_L_rows) {
    if (!H_raw || K == 0u || (K % 256u) != 0u) return false;
    const uint32_t nb = K >> 8u;
    std::vector<double> signs(K);
    for (uint32_t k = 0u; k < K; ++k) signs[k] = static_cast<double>(QtipMoeCache::fwht_sign(seed, k));

    // Step 1: tmp[r, :] = fwht256(H_raw[r, :] * s)
    std::vector<double> tmp(static_cast<size_t>(K) * K);
    for (uint32_t r = 0u; r < K; ++r) {
        const float* sr = H_raw + static_cast<size_t>(r) * K;
        double* dr = tmp.data() + static_cast<size_t>(r) * K;
        for (uint32_t c = 0u; c < K; ++c) dr[c] = static_cast<double>(sr[c]) * signs[c];
        for (uint32_t b = 0u; b < nb; ++b) fwht256_inplace_f64(dr + b * 256u);
    }
    // Step 2: A[r, c] = tmp[c, r] * s[c], then fwht256 along rows -> A = Q^T H Q
    std::vector<double> A(static_cast<size_t>(K) * K);
    for (uint32_t r = 0u; r < K; ++r) {
        double* dr = A.data() + static_cast<size_t>(r) * K;
        for (uint32_t c = 0u; c < K; ++c) dr[c] = tmp[static_cast<size_t>(c) * K + r] * signs[c];
        for (uint32_t b = 0u; b < nb; ++b) fwht256_inplace_f64(dr + b * 256u);
    }
    double tr = 0.0;
    for (uint32_t r = 0u; r < K; ++r) {
        tr += A[static_cast<size_t>(r) * K + r];
        for (uint32_t c = r + 1u; c < K; ++c) {
            const double sym = 0.5 * (A[static_cast<size_t>(r) * K + c] + A[static_cast<size_t>(c) * K + r]);
            A[static_cast<size_t>(r) * K + c] = sym;
            A[static_cast<size_t>(c) * K + r] = sym;
        }
    }
    const double hbar = std::max(tr / static_cast<double>(K), 1e-12);
    const double diag_add = damp * hbar;
    for (uint32_t r = 0u; r < K; ++r) {
        A[static_cast<size_t>(r) * K + r] += diag_add;
    }

    out_h_reg_f32.resize(static_cast<size_t>(K) * K);
    for (size_t i = 0u; i < A.size(); ++i) out_h_reg_f32[i] = static_cast<float>(A[i]);

    out_L_rows.assign(nb, {});
    for (uint32_t j = 1u; j < nb; ++j) {
        out_L_rows[j].assign(256u * static_cast<size_t>(j) * 256u, 0.0f);
    }

    std::vector<double> Db_col(256u * 256u);
    std::vector<std::vector<double>> L_cur_col(nb);
    for (uint32_t b = 0u; b < nb; ++b) {
        const size_t b0 = static_cast<size_t>(b) * 256u;
        for (uint32_t r = 0u; r < 256u; ++r) {
            std::memcpy(Db_col.data() + static_cast<size_t>(r) * 256u,
                        A.data() + (b0 + r) * K + b0, 256u * sizeof(double));
        }
        __LAPACK_int n256 = 256;
        __LAPACK_int info = 0;
        char uplo = 'L';
        dpotrf_(&uplo, &n256, Db_col.data(), &n256, &info);
        if (info != 0) return false;

        for (uint32_t j = b + 1u; j < nb; ++j) {
            const size_t j0 = static_cast<size_t>(j) * 256u;
            L_cur_col[j].resize(256u * 256u);
            // Copy A[j, b] row-major -> interpreted col-major, this is A[j, b]^T = A[b, j].
            for (uint32_t r = 0u; r < 256u; ++r) {
                std::memcpy(L_cur_col[j].data() + static_cast<size_t>(r) * 256u,
                            A.data() + (j0 + r) * K + b0, 256u * sizeof(double));
            }
            dpotrs_(&uplo, &n256, &n256, Db_col.data(), &n256, L_cur_col[j].data(), &n256, &info);
            if (info != 0) return false;
            // Result in row-major is exactly L_{j, b} = A_{j, b} D_b^{-1}.
            float* dst_row = out_L_rows[j].data();
            const size_t ld_j = static_cast<size_t>(j) * 256u;
            for (uint32_t r = 0u; r < 256u; ++r) {
                for (uint32_t c = 0u; c < 256u; ++c) {
                    dst_row[static_cast<size_t>(r) * ld_j + b0 + c] =
                        static_cast<float>(L_cur_col[j][static_cast<size_t>(r) * 256u + c]);
                }
            }
        }
        // Schur complement: A[i, j] -= L[i, b] @ A[b, j] for i, j > b
        for (uint32_t i = b + 1u; i < nb; ++i) {
            const size_t i0 = static_cast<size_t>(i) * 256u;
            for (uint32_t j = i; j < nb; ++j) {
                const size_t j0 = static_cast<size_t>(j) * 256u;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            256, 256, 256,
                            -1.0,
                            L_cur_col[i].data(), 256,
                            A.data() + b0 * K + j0, static_cast<int>(K),
                            1.0,
                            A.data() + i0 * K + j0, static_cast<int>(K));
                if (i != j) {
                    for (uint32_t r = 0u; r < 256u; ++r) {
                        for (uint32_t c = 0u; c < 256u; ++c) {
                            A[(j0 + c) * K + (i0 + r)] = A[(i0 + r) * K + (j0 + c)];
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool validate_existing_cache(const std::string& path,
                             uint64_t fp_lo, uint64_t fp_hi,
                             QtipMoeMode mode,
                             const std::vector<QtipMoeLayerSpec>& specs,
                             size_t page_size,
                             std::vector<QtipMoeLayerRecord>& out_records,
                             size_t& out_file_size) {
    ScopedFd fd(open(path.c_str(), O_RDONLY | O_NOFOLLOW));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    const size_t fsz = static_cast<size_t>(st.st_size);
    if (fsz < sizeof(QtipMoeHeader) || (fsz % page_size) != 0u) return false;

    QtipMoeHeader hdr{};
    if (pread(fd.fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, kQtipMoeMagic, sizeof(kQtipMoeMagic)) != 0) return false;
    if (hdr.version != kQtipMoeVersion) return false;
    if (hdr.fp_lo != fp_lo || hdr.fp_hi != fp_hi) return false;
    if (hdr.mode_u32 != static_cast<uint32_t>(mode)) return false;
    if (hdr.num_layers != specs.size()) return false;
    if (hdr.total_file_bytes != fsz) return false;
    if ((hdr.data_start_off % page_size) != 0u) return false;

    const size_t rec_bytes = specs.size() * sizeof(QtipMoeLayerRecord);
    if (sizeof(hdr) + rec_bytes > hdr.data_start_off || hdr.data_start_off > fsz) return false;
    out_records.resize(specs.size());
    if (pread(fd.fd, out_records.data(), rec_bytes, sizeof(hdr)) != static_cast<ssize_t>(rec_bytes)) return false;

    auto in_bounds = [fsz, dstart = static_cast<uint64_t>(hdr.data_start_off)](uint64_t off, size_t sz) -> bool {
        return off >= dstart && (off % kSectionAlign) == 0u &&
               off <= static_cast<uint64_t>(fsz) && sz <= fsz - static_cast<size_t>(off);
    };
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& r = out_records[i];
        const auto& sp = specs[i];
        QtipRate rg = QtipRate::NativeQ4, ru = QtipRate::NativeQ4, rd = QtipRate::NativeQ4;
        unpack_record_rates(r, rg, ru, rd);
        if (r.layer_idx != sp.layer_idx || r.E != sp.E || r.D != sp.D || r.I != sp.I ||
            rg != sp.eff_rate_gate() || ru != sp.eff_rate_up() || rd != sp.eff_rate_down() ||
            r.seed_gu != sp.seed_gu || r.seed_dn != sp.seed_dn) {
            return false;
        }
        if (rg != QtipRate::NativeQ4) {
            if (r.E == 0u || r.D == 0u || (r.D % 256u) != 0u || r.I == 0u || (r.I % 256u) != 0u) return false;
            size_t g_pay_b = 0, g_tail_b = 0, g_sc_b = 0;
            size_t u_pay_b = 0, u_tail_b = 0, u_sc_b = 0;
            size_t dn_pay_b = 0, dn_tail_b = 0, dn_sc_b = 0;
            proj_byte_sizes(r.E, r.I, r.D, rg, g_pay_b, g_tail_b, g_sc_b);
            proj_byte_sizes(r.E, r.I, r.D, ru, u_pay_b, u_tail_b, u_sc_b);
            proj_byte_sizes(r.E, r.D, r.I, rd, dn_pay_b, dn_tail_b, dn_sc_b);
            if ((r.off_gate_pay % page_size) != 0u) return false;
            if (!in_bounds(r.off_gate_pay,  g_pay_b)  ||
                !in_bounds(r.off_gate_tail, g_tail_b) ||
                !in_bounds(r.off_gate_sc,   g_sc_b)   ||
                !in_bounds(r.off_up_pay,    u_pay_b)  ||
                !in_bounds(r.off_up_tail,   u_tail_b) ||
                !in_bounds(r.off_up_sc,     u_sc_b)   ||
                !in_bounds(r.off_dn_pay,    dn_pay_b) ||
                !in_bounds(r.off_dn_tail,   dn_tail_b)||
                !in_bounds(r.off_dn_sc,     dn_sc_b)) {
                return false;
            }
        }
    }
    out_file_size = fsz;
    return true;
}

bool validate_standalone_bin(const std::string& path,
                             uint32_t expected_layers,
                             uint32_t expected_E,
                             uint32_t expected_D,
                             uint32_t expected_I,
                             size_t page_size,
                             std::vector<QtipMoeLayerRecord>& out_records,
                             size_t& out_file_size,
                             QtipMoeMode& out_mode) {
    ScopedFd fd(open(path.c_str(), O_RDONLY | O_NOFOLLOW));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    const size_t fsz = static_cast<size_t>(st.st_size);
    if (fsz < sizeof(QtipMoeHeader) || (fsz % page_size) != 0u) return false;

    QtipMoeHeader hdr{};
    if (pread(fd.fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, kQtipMoeMagic, sizeof(kQtipMoeMagic)) != 0) return false;
    if (hdr.version != kQtipMoeVersion) return false;
    if (hdr.num_layers != expected_layers || expected_layers == 0u) return false;
    if (hdr.total_file_bytes != fsz) return false;
    if ((hdr.data_start_off % page_size) != 0u) return false;

    const size_t rec_bytes = static_cast<size_t>(expected_layers) * sizeof(QtipMoeLayerRecord);
    if (sizeof(hdr) + rec_bytes > hdr.data_start_off || hdr.data_start_off > fsz) return false;
    out_records.resize(expected_layers);
    if (pread(fd.fd, out_records.data(), rec_bytes, sizeof(hdr)) != static_cast<ssize_t>(rec_bytes)) return false;

    auto in_bounds = [fsz, dstart = static_cast<uint64_t>(hdr.data_start_off)](uint64_t off, size_t sz) -> bool {
        return off >= dstart && (off % kSectionAlign) == 0u &&
               off <= static_cast<uint64_t>(fsz) && sz <= fsz - static_cast<size_t>(off);
    };
    size_t qtip_count = 0u;
    for (uint32_t i = 0u; i < expected_layers; ++i) {
        const auto& r = out_records[i];
        if (r.layer_idx != i || r.E != expected_E || r.D != expected_D || r.I != expected_I) return false;
        QtipRate rg = QtipRate::NativeQ4, ru = QtipRate::NativeQ4, rd = QtipRate::NativeQ4;
        unpack_record_rates(r, rg, ru, rd);
        if (rg == QtipRate::NativeQ4) continue;
        uint32_t B = 0, V = 0, pu = 0, ne = 0;
        if (!qtip_rate_params(rg, B, V, pu, ne) ||
            !qtip_rate_params(ru, B, V, pu, ne) ||
            !qtip_rate_params(rd, B, V, pu, ne)) return false;
        if (r.E == 0u || r.D == 0u || (r.D % 256u) != 0u || r.I == 0u || (r.I % 256u) != 0u) return false;
        size_t g_pay_b = 0, g_tail_b = 0, g_sc_b = 0;
        size_t u_pay_b = 0, u_tail_b = 0, u_sc_b = 0;
        size_t dn_pay_b = 0, dn_tail_b = 0, dn_sc_b = 0;
        proj_byte_sizes(r.E, r.I, r.D, rg, g_pay_b, g_tail_b, g_sc_b);
        proj_byte_sizes(r.E, r.I, r.D, ru, u_pay_b, u_tail_b, u_sc_b);
        proj_byte_sizes(r.E, r.D, r.I, rd, dn_pay_b, dn_tail_b, dn_sc_b);
        if ((r.off_gate_pay % page_size) != 0u) return false;
        if (!in_bounds(r.off_gate_pay,  g_pay_b)  ||
            !in_bounds(r.off_gate_tail, g_tail_b) ||
            !in_bounds(r.off_gate_sc,   g_sc_b)   ||
            !in_bounds(r.off_up_pay,    u_pay_b)  ||
            !in_bounds(r.off_up_tail,   u_tail_b) ||
            !in_bounds(r.off_up_sc,     u_sc_b)   ||
            !in_bounds(r.off_dn_pay,    dn_pay_b) ||
            !in_bounds(r.off_dn_tail,   dn_tail_b)||
            !in_bounds(r.off_dn_sc,     dn_sc_b)) {
            return false;
        }
        ++qtip_count;
    }
    if (qtip_count == 0u) return false;
    out_file_size = fsz;
    out_mode = static_cast<QtipMoeMode>(hdr.mode_u32);
    if (out_mode == QtipMoeMode::Off) out_mode = QtipMoeMode::FisherC;
    return true;
}

bool build_cache_file(const std::string& cache_path,
                      const std::vector<ShardFingerprint>& shards,
                      const std::vector<QtipMoeLayerSpec>& specs,
                      QtipMoeMode mode,
                      uint64_t fp_lo, uint64_t fp_hi,
                      size_t page_size,
                      std::vector<QtipMoeLayerRecord>& out_records,
                      size_t& out_file_size,
                      MetalContext* ctx = nullptr,
                      const std::string& hessian_path = "") {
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
        maps[si].ptr  = p;
        maps[si].size = fsz;

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, p, 8);
        if (hdr_len == 0 || hdr_len > kMaxStHeaderBytes || 8u + hdr_len > fsz) return false;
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
            loc.shard_idx   = si;
            loc.byte_offset = data_base + beg;
            loc.nbytes      = end - beg;
            loc.dtype       = parse_dtype(val["dtype"].as_string());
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

    auto find_bf16_experts = [&](uint32_t layer_idx, uint32_t E, uint32_t D, uint32_t I,
                                 const RawTensorLoc*& out_wg, size_t& out_g_stride, size_t& out_g_off,
                                 const RawTensorLoc*& out_wu, size_t& out_u_stride, size_t& out_u_off,
                                 const RawTensorLoc*& out_wd) -> bool {
        const std::string ls = std::to_string(layer_idx);
        const std::string pfxs[3] = {
            "model.language_model.layers." + ls + ".mlp.experts",
            "language_model.model.layers." + ls + ".mlp.experts",
            "model.layers." + ls + ".mlp.experts",
        };
        for (const auto& ep : pfxs) {
            // Down projection: BF16 [E, D, I]
            const RawTensorLoc* wd = nullptr;
            for (const char* suf : {".down_proj", ".down_proj.weight"}) {
                auto it = index.find(ep + suf);
                if (it != index.end() && it->second.dtype == DType::BF16 && it->second.shape.size() == 3 &&
                    it->second.shape[0] == static_cast<int64_t>(E) &&
                    it->second.shape[1] == static_cast<int64_t>(D) &&
                    it->second.shape[2] == static_cast<int64_t>(I) &&
                    it->second.nbytes == static_cast<size_t>(E) * D * I * 2u) {
                    wd = &it->second;
                    break;
                }
            }
            if (!wd) continue;

            // Fused gate_up_proj: BF16 [E, 2*I, D] (rows [0..I) = gate, [I..2*I) = up)
            for (const char* suf : {".gate_up_proj", ".gate_up_proj.weight"}) {
                auto it = index.find(ep + suf);
                if (it != index.end() && it->second.dtype == DType::BF16 && it->second.shape.size() == 3 &&
                    it->second.shape[0] == static_cast<int64_t>(E) &&
                    it->second.shape[1] == static_cast<int64_t>(2u * I) &&
                    it->second.shape[2] == static_cast<int64_t>(D) &&
                    it->second.nbytes == static_cast<size_t>(E) * (2u * I) * D * 2u) {
                    out_wg = &it->second;
                    out_g_stride = static_cast<size_t>(2u * I) * D;
                    out_g_off    = 0u;
                    out_wu = &it->second;
                    out_u_stride = static_cast<size_t>(2u * I) * D;
                    out_u_off    = static_cast<size_t>(I) * D;
                    out_wd = wd;
                    return true;
                }
            }
            // Separate gate_proj + up_proj: BF16 [E, I, D]
            const RawTensorLoc* wg = nullptr;
            const RawTensorLoc* wu = nullptr;
            for (const char* suf : {".gate_proj", ".gate_proj.weight"}) {
                auto it = index.find(ep + suf);
                if (it != index.end() && it->second.dtype == DType::BF16 && it->second.shape.size() == 3 &&
                    it->second.shape[0] == static_cast<int64_t>(E) &&
                    it->second.shape[1] == static_cast<int64_t>(I) &&
                    it->second.shape[2] == static_cast<int64_t>(D) &&
                    it->second.nbytes == static_cast<size_t>(E) * I * D * 2u) {
                    wg = &it->second;
                    break;
                }
            }
            for (const char* suf : {".up_proj", ".up_proj.weight"}) {
                auto it = index.find(ep + suf);
                if (it != index.end() && it->second.dtype == DType::BF16 && it->second.shape.size() == 3 &&
                    it->second.shape[0] == static_cast<int64_t>(E) &&
                    it->second.shape[1] == static_cast<int64_t>(I) &&
                    it->second.shape[2] == static_cast<int64_t>(D) &&
                    it->second.nbytes == static_cast<size_t>(E) * I * D * 2u) {
                    wu = &it->second;
                    break;
                }
            }
            if (wg && wu) {
                out_wg = wg; out_g_stride = static_cast<size_t>(I) * D; out_g_off = 0u;
                out_wu = wu; out_u_stride = static_cast<size_t>(I) * D; out_u_off = 0u;
                out_wd = wd;
                return true;
            }
        }
        return false;
    };

    struct LayerSource {
        size_t spec_idx = 0;
        bool   is_bf16  = false;
        const RawTensorLoc* wg = nullptr; const RawTensorLoc* sg = nullptr; const RawTensorLoc* bg = nullptr;
        const RawTensorLoc* wu = nullptr; const RawTensorLoc* su = nullptr; const RawTensorLoc* bu = nullptr;
        const RawTensorLoc* wd = nullptr; const RawTensorLoc* sd = nullptr; const RawTensorLoc* bd = nullptr;
        size_t g_stride_elems = 0; size_t g_off_elems = 0;
        size_t u_stride_elems = 0; size_t u_off_elems = 0;
    };

    struct ChunkTask {
        size_t   src_idx = 0;
        uint32_t e0      = 0;
        uint32_t ec      = 0;
    };

    std::vector<LayerSource> sources;
    std::vector<ChunkTask> tasks;
    out_records.assign(specs.size(), QtipMoeLayerRecord{});

    const size_t layer_align = std::max(kSectionAlign, page_size);
    const size_t data_start  = align_up(sizeof(QtipMoeHeader) + specs.size() * sizeof(QtipMoeLayerRecord), layer_align);
    size_t cur_off = data_start;

    constexpr uint32_t kExpChunk = 4u;
    size_t qtip_layer_count = 0u;
    size_t bf16_layer_count = 0u;

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        const QtipRate rg = sp.eff_rate_gate();
        const QtipRate ru = sp.eff_rate_up();
        const QtipRate rd = sp.eff_rate_down();
        QtipMoeLayerRecord rec{};
        rec.layer_idx = sp.layer_idx;
        rec.E         = sp.E;
        rec.D         = sp.D;
        rec.I         = sp.I;
        rec.rate_u32  = static_cast<uint32_t>(rg);
        rec.seed_gu   = sp.seed_gu;
        rec.seed_dn   = sp.seed_dn;
        rec.reserved  = pack_record_subrates(rg, ru, rd);

        if (rg == QtipRate::NativeQ4) {
            out_records[i] = rec;
            continue;
        }
        if (sp.E == 0u || sp.D == 0u || (sp.D % 256u) != 0u || sp.I == 0u || (sp.I % 256u) != 0u) {
            return false;
        }

        LayerSource src;
        src.spec_idx = i;
        if (find_bf16_experts(sp.layer_idx, sp.E, sp.D, sp.I,
                              src.wg, src.g_stride_elems, src.g_off_elems,
                              src.wu, src.u_stride_elems, src.u_off_elems,
                              src.wd)) {
            src.is_bf16 = true;
            ++bf16_layer_count;
        } else if (!find_q4_3d(sp.src_prefix, "gate_proj", sp.E, sp.I, sp.D, src.wg, src.sg, src.bg) ||
                   !find_q4_3d(sp.src_prefix, "up_proj",   sp.E, sp.I, sp.D, src.wu, src.su, src.bu) ||
                   !find_q4_3d(sp.src_prefix, "down_proj", sp.E, sp.D, sp.I, src.wd, src.sd, src.bd)) {
            return false;
        }

        size_t g_pay_b = 0, g_tail_b = 0, g_sc_b = 0;
        size_t u_pay_b = 0, u_tail_b = 0, u_sc_b = 0;
        size_t dn_pay_b = 0, dn_tail_b = 0, dn_sc_b = 0;
        proj_byte_sizes(sp.E, sp.I, sp.D, rg, g_pay_b, g_tail_b, g_sc_b);
        proj_byte_sizes(sp.E, sp.I, sp.D, ru, u_pay_b, u_tail_b, u_sc_b);
        proj_byte_sizes(sp.E, sp.D, sp.I, rd, dn_pay_b, dn_tail_b, dn_sc_b);

        cur_off = align_up(cur_off, layer_align);
        rec.off_gate_pay  = cur_off; cur_off += align_up(g_pay_b,   kSectionAlign);
        rec.off_gate_tail = cur_off; cur_off += align_up(g_tail_b,  kSectionAlign);
        rec.off_gate_sc   = cur_off; cur_off += align_up(g_sc_b,    kSectionAlign);
        rec.off_up_pay    = cur_off; cur_off += align_up(u_pay_b,   kSectionAlign);
        rec.off_up_tail   = cur_off; cur_off += align_up(u_tail_b,  kSectionAlign);
        rec.off_up_sc     = cur_off; cur_off += align_up(u_sc_b,    kSectionAlign);
        rec.off_dn_pay    = cur_off; cur_off += align_up(dn_pay_b,  kSectionAlign);
        rec.off_dn_tail   = cur_off; cur_off += align_up(dn_tail_b, kSectionAlign);
        rec.off_dn_sc     = cur_off; cur_off = align_up(cur_off + dn_sc_b, layer_align);
        out_records[i] = rec;

        const size_t src_idx = sources.size();
        sources.push_back(src);
        for (uint32_t e0 = 0u; e0 < sp.E; e0 += kExpChunk) {
            tasks.push_back(ChunkTask{src_idx, e0, std::min(kExpChunk, sp.E - e0)});
        }
        ++qtip_layer_count;
    }

    const size_t total_bytes = cur_off;

    // 2. Check free disk space (+ headroom).
    {
        struct statvfs vfs{};
        const std::string parent = fs::path(cache_path).parent_path().string();
        if (statvfs(parent.c_str(), &vfs) != 0) return false;
        const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
        const uint64_t headroom = std::min<uint64_t>(2ull << 30u, std::max<uint64_t>(256ull << 20u, total_bytes / 4u));
        if (avail < total_bytes + headroom) {
            std::fprintf(stderr, "[qtip-moe] Skipping cache build (need %.2f GiB + headroom, %.2f GiB free)\n",
                         double(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         double(avail) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
    }

    // 3. Precompute codebooks for all rates present in specs (gate, up, down).
    std::unordered_map<uint8_t, CodebookSoaF32> codebooks;
    auto ensure_cb = [&](QtipRate r) {
        if (r == QtipRate::NativeQ4) return;
        const uint8_t rk = static_cast<uint8_t>(r);
        if (codebooks.find(rk) == codebooks.end()) {
            codebooks.emplace(rk, make_codebook_soa_f32(r));
        }
    };
    for (const auto& sp : specs) {
        ensure_cb(sp.eff_rate_gate());
        ensure_cb(sp.eff_rate_up());
        ensure_cb(sp.eff_rate_down());
    }

    CalibHessianStore hess;
    if (!hessian_path.empty()) {
        if (load_calib_hessians(hessian_path, hess)) {
            std::fprintf(stderr, "[qtip-moe] Loaded calibrated Hessians (%uL D=%u, %llu tok) from %s -> GPU Block-256 LDLQ + H-opt scale\n",
                         hess.num_layers, hess.D, static_cast<unsigned long long>(hess.total_tokens), hessian_path.c_str());
        } else {
            std::fprintf(stderr, "[qtip-moe] Warning: failed to load Hessians from %s; falling back to data-free Viterbi\n",
                         hessian_path.c_str());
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

    std::fprintf(stderr, "[qtip-moe] Building %.2f MiB QTIP-256st cache (%zu/%zu QTIP layers, src=%s, mode=%s, backend=%s) -> %s ...\n",
                 double(total_bytes) / (1024.0 * 1024.0),
                 qtip_layer_count, specs.size(),
                 (bf16_layer_count == qtip_layer_count && qtip_layer_count > 0) ? "bf16" : "q4",
                 qtip_moe_mode_name(mode),
                 ctx ? "metal-gpu" : "cpu-neon", cache_path.c_str());

    bool gpu_done = false;
    if (ctx != nullptr && ctx->device() != nil && ctx->queue() != nil && !sources.empty()) {
        @autoreleasepool {
            id<MTLDevice> dev = ctx->device();
            id<MTLCommandQueue> q = ctx->queue();
            auto rate_idx_for = [](QtipRate r) noexcept -> int {
                switch (r) {
                    case QtipRate::R20: return 0;
                    case QtipRate::R25: return 1;
                    case QtipRate::R30: return 2;
                    case QtipRate::R35: return 3;
                    default: return -1;
                }
            };
            id qtip_lib = MetalContext::load_embedded_library(dev, "qtip_moe_m30.metallib");
            auto load_enc_pso = [&](const std::string& name) -> id<MTLComputePipelineState> {
                try {
                    if (qtip_lib != nil) {
                        return MetalContext::pipeline_cached(dev, "qtip_moe", qtip_lib, name, PipelineHints{});
                    }
                    return ctx->pipeline("qtip_moe", name, PipelineHints{});
                } catch (...) {
                    return nil;
                }
            };

            id<MTLComputePipelineState> pso_prep = load_enc_pso("qtip_enc_prep_blk256");
            id<MTLComputePipelineState> pso_vit[4] = {
                load_enc_pso("qtip_enc_viterbi_r20"),
                load_enc_pso("qtip_enc_viterbi_r25"),
                load_enc_pso("qtip_enc_viterbi_r30"),
                load_enc_pso("qtip_enc_viterbi_r35"),
            };
            id<MTLComputePipelineState> pso_vit_ldlq[4] = {
                load_enc_pso("qtip_enc_viterbi_ldlq_r20"),
                load_enc_pso("qtip_enc_viterbi_ldlq_r25"),
                load_enc_pso("qtip_enc_viterbi_ldlq_r30"),
                load_enc_pso("qtip_enc_viterbi_ldlq_r35"),
            };
            id<MTLComputePipelineState> pso_gemm  = load_enc_pso("qtip_enc_gemm_f32");
            id<MTLComputePipelineState> pso_scale = load_enc_pso("qtip_enc_opt_scale_f32");

            const bool use_ldlq_gpu = hess.loaded && (pso_gemm != nil) && (pso_scale != nil);
            bool pso_ok = (pso_prep != nil);
            for (const auto& sp : specs) {
                if (sp.eff_rate_gate() == QtipRate::NativeQ4) continue;
                for (QtipRate rr : {sp.eff_rate_gate(), sp.eff_rate_up(), sp.eff_rate_down()}) {
                    const int ri = rate_idx_for(rr);
                    if (ri < 0 || ri >= 4 || pso_vit[ri] == nil || (use_ldlq_gpu && pso_vit_ldlq[ri] == nil)) {
                        pso_ok = false;
                        break;
                    }
                }
                if (!pso_ok) break;
            }

            if (pso_ok) {
                struct QtipEncPrepParamsHost {
                    uint32_t E_chunk, N, K, seed, sb_is_fp16, src_is_bf16, pad0, pad1;
                };
                struct QtipEncVitParamsHost {
                    uint32_t E_chunk, N, n_kblks, pad0;
                };
                struct QtipEncLdlqVitParamsHost {
                    uint32_t E_chunk, N, K, kb, write_err, pad0, pad1, pad2;
                };
                struct QtipEncGemmParamsHost {
                    uint32_t M, N, K, ldA, ldB, ldC;
                    float alpha, beta;
                };
                struct QtipEncScaleParamsHost {
                    uint32_t R, K, has_qh, pad0;
                };
                struct GpuCodebookBufs {
                    id<MTLBuffer> e0  = nil;
                    id<MTLBuffer> e1  = nil;
                    id<MTLBuffer> en2 = nil;
                };

                const MTLResourceOptions shared_opts = MTLResourceStorageModeShared;
                std::unordered_map<uint8_t, GpuCodebookBufs> gpu_cbs;
                bool alloc_ok = true;
                for (const auto& [rk, cb] : codebooks) {
                    const size_t nbytes = cb.e0_h.size() * sizeof(uint16_t);
                    GpuCodebookBufs gb;
                    gb.e0  = [dev newBufferWithBytes:cb.e0_h.data()  length:nbytes options:shared_opts];
                    gb.e1  = [dev newBufferWithBytes:cb.e1_h.data()  length:nbytes options:shared_opts];
                    gb.en2 = [dev newBufferWithBytes:cb.en2_h.data() length:nbytes options:shared_opts];
                    if (!gb.e0 || !gb.e1 || !gb.en2) { alloc_ok = false; break; }
                    gpu_cbs.emplace(rk, gb);
                }

                constexpr uint32_t kGpuExpChunk = 16u;
                size_t max_w_b = 4096u, max_sb_b = 4096u, max_rot_b = 0, max_norm_b = 0;
                size_t max_pay_b = 0, max_tail_b = 0, max_sc_b = 0, max_err_b = 4096u;
                for (const auto& src : sources) {
                    const auto& sp = specs[src.spec_idx];
                    const uint32_t ec = std::min(kGpuExpChunk, sp.E);
                    auto upd = [&](uint32_t N, uint32_t K, QtipRate r) {
                        const auto& cb = codebooks.at(static_cast<uint8_t>(r));
                        const size_t n_kblks = K / 256u;
                        const size_t w_need = src.is_bf16
                            ? (static_cast<size_t>(ec) * N * K * 2u)
                            : (static_cast<size_t>(ec) * N * (K / 8u) * 4u);
                        max_w_b    = std::max(max_w_b,    w_need);
                        if (!src.is_bf16) {
                            max_sb_b = std::max(max_sb_b, static_cast<size_t>(ec) * N * (K / 64u) * 2u);
                        }
                        max_rot_b  = std::max(max_rot_b,  static_cast<size_t>(ec) * N * K * sizeof(float));
                        max_norm_b = std::max(max_norm_b, static_cast<size_t>(ec) * N * K * sizeof(uint16_t));
                        max_pay_b  = std::max(max_pay_b,  static_cast<size_t>(ec) * N * n_kblks * cb.pay_u32 * sizeof(uint32_t));
                        max_tail_b = std::max(max_tail_b, static_cast<size_t>(ec) * N * n_kblks);
                        max_sc_b   = std::max(max_sc_b,   static_cast<size_t>(ec) * N * sizeof(uint16_t));
                        max_err_b  = std::max(max_err_b,  static_cast<size_t>(ec) * N * 256u * sizeof(float));
                    };
                    upd(sp.I, sp.D, sp.eff_rate_gate());
                    upd(sp.I, sp.D, sp.eff_rate_up());
                    upd(sp.D, sp.I, sp.eff_rate_down());
                }

                id<MTLBuffer> w_buf    = alloc_ok ? [dev newBufferWithLength:max_w_b    options:shared_opts] : nil;
                id<MTLBuffer> s_buf    = alloc_ok ? [dev newBufferWithLength:max_sb_b   options:shared_opts] : nil;
                id<MTLBuffer> b_buf    = alloc_ok ? [dev newBufferWithLength:max_sb_b   options:shared_opts] : nil;
                id<MTLBuffer> rot_buf  = alloc_ok ? [dev newBufferWithLength:max_rot_b  options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> norm_buf = alloc_ok ? [dev newBufferWithLength:max_norm_b options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> pay_buf  = alloc_ok ? [dev newBufferWithLength:max_pay_b  options:shared_opts] : nil;
                id<MTLBuffer> tail_buf = alloc_ok ? [dev newBufferWithLength:max_tail_b options:shared_opts] : nil;
                id<MTLBuffer> sc_buf   = alloc_ok ? [dev newBufferWithLength:max_sc_b   options:shared_opts] : nil;
                id<MTLBuffer> u_buf    = (alloc_ok && use_ldlq_gpu) ? [dev newBufferWithLength:max_rot_b options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> qu_buf   = (alloc_ok && use_ldlq_gpu) ? [dev newBufferWithLength:max_rot_b options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> qh_buf   = (alloc_ok && use_ldlq_gpu) ? [dev newBufferWithLength:max_rot_b options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> err_buf  = (alloc_ok && use_ldlq_gpu) ? [dev newBufferWithLength:max_err_b options:MTLResourceStorageModePrivate] : nil;

                const bool ldlq_bufs_ok = !use_ldlq_gpu || (u_buf && qu_buf && qh_buf && err_buf);
                if (alloc_ok && w_buf && s_buf && b_buf && rot_buf && norm_buf && pay_buf && tail_buf && sc_buf && ldlq_bufs_ok) {
                    bool gpu_ok = true;
                    for (size_t si = 0; si < sources.size() && gpu_ok; ++si) {
                        @autoreleasepool {
                            const LayerSource& src = sources[si];
                            const QtipMoeLayerSpec& sp = specs[src.spec_idx];
                            const QtipMoeLayerRecord& rec = out_records[src.spec_idx];

                            // Precompute Block-256 LDL for this layer's gate/up Hessian (once per layer, ~8 ms on CPU!).
                            id<MTLBuffer> h_reg_buf = nil;
                            std::vector<id<MTLBuffer>> l_row_bufs;
                            bool layer_has_gu_ldlq = false;
                            if (use_ldlq_gpu && sp.layer_idx < hess.num_layers && sp.D == hess.D && (sp.D % 256u) == 0u) {
                                std::vector<float> h_reg_f32;
                                std::vector<std::vector<float>> L_rows;
                                const float* h_ptr = hess.h_gu.data() + static_cast<size_t>(sp.layer_idx) * sp.D * sp.D;
                                constexpr double kLdlqDamp = 1.0; // Verified within 0.02 dB of oracle across all 40 layers
                                if (compute_block256_ldl(h_ptr, sp.D, sp.seed_gu, kLdlqDamp, h_reg_f32, L_rows)) {
                                    h_reg_buf = [dev newBufferWithBytes:h_reg_f32.data()
                                                                 length:h_reg_f32.size() * sizeof(float)
                                                                options:shared_opts];
                                    l_row_bufs.resize(L_rows.size(), nil);
                                    bool l_ok = (h_reg_buf != nil);
                                    for (size_t j = 1u; j < L_rows.size() && l_ok; ++j) {
                                        l_row_bufs[j] = [dev newBufferWithBytes:L_rows[j].data()
                                                                         length:L_rows[j].size() * sizeof(float)
                                                                        options:shared_opts];
                                        if (!l_row_bufs[j]) l_ok = false;
                                    }
                                    layer_has_gu_ldlq = l_ok;
                                }
                            }

                            auto run_proj = [&](QtipRate proj_rate, bool apply_gu_ldlq, bool apply_opt_scale,
                                                const RawTensorLoc* lw, const RawTensorLoc* ls, const RawTensorLoc* lb,
                                                size_t bf16_row_stride_elems, size_t bf16_row_off_elems,
                                                uint32_t N, uint32_t K, uint32_t seed,
                                                uint64_t off_pay, uint64_t off_tail, uint64_t off_sc) -> bool {
                                const auto& cb = codebooks.at(static_cast<uint8_t>(proj_rate));
                                const auto& gb = gpu_cbs.at(static_cast<uint8_t>(proj_rate));
                                const int ri = rate_idx_for(proj_rate);
                                id<MTLComputePipelineState> pso_v  = pso_vit[ri];
                                id<MTLComputePipelineState> pso_vl = pso_vit_ldlq[ri];

                                const uint8_t* wp   = reinterpret_cast<const uint8_t*>(maps[lw->shard_idx].ptr) + lw->byte_offset;
                                const uint8_t* sp_b = (!src.is_bf16 && ls) ? (reinterpret_cast<const uint8_t*>(maps[ls->shard_idx].ptr) + ls->byte_offset) : nullptr;
                                const uint8_t* bp_b = (!src.is_bf16 && lb) ? (reinterpret_cast<const uint8_t*>(maps[lb->shard_idx].ptr) + lb->byte_offset) : nullptr;

                                const uint32_t n_kblks     = K / 256u;
                                const size_t exp_w_bytes   = static_cast<size_t>(N) * (K / 8u) * 4u;
                                const size_t exp_sb_bytes  = static_cast<size_t>(N) * (K / 64u) * 2u;
                                const size_t exp_bf16_b    = static_cast<size_t>(N) * K * 2u;
                                const size_t exp_pay_bytes = static_cast<size_t>(N) * n_kblks * cb.pay_u32 * 4u;
                                const size_t exp_tail_b    = static_cast<size_t>(N) * n_kblks;
                                const size_t exp_sc_bytes  = static_cast<size_t>(N) * 2u;
                                const uint32_t sb_fp16     = (!src.is_bf16 && ls && ls->dtype == DType::F16) ? 1u : 0u;
                                const uint32_t is_bf16_u   = src.is_bf16 ? 1u : 0u;

                                for (uint32_t e0 = 0u; e0 < sp.E; e0 += kGpuExpChunk) {
                                    @autoreleasepool {
                                        const uint32_t ec = std::min(kGpuExpChunk, sp.E - e0);
                                        const uint32_t R  = ec * N;
                                        if (src.is_bf16) {
                                            uint8_t* wdst = reinterpret_cast<uint8_t*>([w_buf contents]);
                                            if (bf16_row_stride_elems == static_cast<size_t>(N) * K && bf16_row_off_elems == 0u) {
                                                std::memcpy(wdst, wp + static_cast<size_t>(e0) * exp_bf16_b, static_cast<size_t>(ec) * exp_bf16_b);
                                            } else {
                                                for (uint32_t ee = 0u; ee < ec; ++ee) {
                                                    const size_t src_off = (static_cast<size_t>(e0 + ee) * bf16_row_stride_elems + bf16_row_off_elems) * 2u;
                                                    std::memcpy(wdst + static_cast<size_t>(ee) * exp_bf16_b, wp + src_off, exp_bf16_b);
                                                }
                                            }
                                        } else {
                                            std::memcpy([w_buf contents], wp   + static_cast<size_t>(e0) * exp_w_bytes,  static_cast<size_t>(ec) * exp_w_bytes);
                                            std::memcpy([s_buf contents], sp_b + static_cast<size_t>(e0) * exp_sb_bytes, static_cast<size_t>(ec) * exp_sb_bytes);
                                            std::memcpy([b_buf contents], bp_b + static_cast<size_t>(e0) * exp_sb_bytes, static_cast<size_t>(ec) * exp_sb_bytes);
                                        }

                                        id<MTLCommandBuffer> cbuf = [q commandBuffer];
                                        if (!cbuf) return false;
                                        {
                                            id<MTLComputeCommandEncoder> enc = [cbuf computeCommandEncoder];
                                            if (!enc) return false;
                                            QtipEncPrepParamsHost pp{ec, N, K, seed, sb_fp16, is_bf16_u, 0u, 0u};
                                            [enc setComputePipelineState:pso_prep];
                                            [enc setBuffer:w_buf    offset:0 atIndex:0];
                                            [enc setBuffer:s_buf    offset:0 atIndex:1];
                                            [enc setBuffer:b_buf    offset:0 atIndex:2];
                                            [enc setBuffer:rot_buf  offset:0 atIndex:3];
                                            [enc setBuffer:norm_buf offset:0 atIndex:4];
                                            [enc setBuffer:sc_buf   offset:0 atIndex:5];
                                            [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                                            [enc dispatchThreadgroups:MTLSizeMake(N, ec, 1)
                                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                            if (!use_ldlq_gpu || (!apply_gu_ldlq && !apply_opt_scale)) {
                                                QtipEncVitParamsHost vp{ec, N, n_kblks, 0u};
                                                [enc setComputePipelineState:pso_v];
                                                [enc setBuffer:norm_buf offset:0 atIndex:0];
                                                [enc setBuffer:gb.e0    offset:0 atIndex:1];
                                                [enc setBuffer:gb.e1    offset:0 atIndex:2];
                                                [enc setBuffer:gb.en2   offset:0 atIndex:3];
                                                [enc setBuffer:pay_buf  offset:0 atIndex:4];
                                                [enc setBuffer:tail_buf offset:0 atIndex:5];
                                                [enc setBytes:&vp length:sizeof(vp) atIndex:6];
                                                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ec) * N * n_kblks, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                            }
                                            [enc endEncoding];
                                        }

                                        if (use_ldlq_gpu && (apply_gu_ldlq || apply_opt_scale)) {
                                            if (apply_gu_ldlq) {
                                                // Blit W_rot -> U (exact initial LDLQ target)
                                                id<MTLBlitCommandEncoder> blit = [cbuf blitCommandEncoder];
                                                if (!blit) return false;
                                                [blit copyFromBuffer:rot_buf sourceOffset:0 toBuffer:u_buf destinationOffset:0
                                                                size:static_cast<size_t>(R) * K * sizeof(float)];
                                                [blit endEncoding];
                                            }
                                            id<MTLComputeCommandEncoder> enc = [cbuf computeCommandEncoder];
                                            if (!enc) return false;
                                            id<MTLBuffer> u_src = apply_gu_ldlq ? u_buf : rot_buf;
                                            for (int kb = static_cast<int>(n_kblks) - 1; kb >= 0; --kb) {
                                                const uint32_t write_err = (apply_gu_ldlq && kb > 0) ? 1u : 0u;
                                                QtipEncLdlqVitParamsHost lvp{ec, N, K, static_cast<uint32_t>(kb), write_err, 0u, 0u, 0u};
                                                [enc setComputePipelineState:pso_vl];
                                                [enc setBuffer:u_src    offset:0 atIndex:0];
                                                [enc setBuffer:rot_buf  offset:0 atIndex:1];
                                                [enc setBuffer:sc_buf   offset:0 atIndex:2];
                                                [enc setBuffer:gb.e0    offset:0 atIndex:3];
                                                [enc setBuffer:gb.e1    offset:0 atIndex:4];
                                                [enc setBuffer:gb.en2   offset:0 atIndex:5];
                                                [enc setBuffer:pay_buf  offset:0 atIndex:6];
                                                [enc setBuffer:tail_buf offset:0 atIndex:7];
                                                [enc setBuffer:qu_buf   offset:0 atIndex:8];
                                                [enc setBuffer:err_buf  offset:0 atIndex:9];
                                                [enc setBytes:&lvp length:sizeof(lvp) atIndex:10];
                                                [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                                                if (write_err != 0u) {
                                                    // Exact Block-LDLQ feedback: U[:, 0:kb*256] -= ERR_BLK @ L_rows[kb]
                                                    const uint32_t prev_cols = static_cast<uint32_t>(kb) * 256u;
                                                    QtipEncGemmParamsHost gp{R, prev_cols, 256u, 256u, prev_cols, K, -1.0f, 1.0f};
                                                    [enc setComputePipelineState:pso_gemm];
                                                    [enc setBuffer:err_buf        offset:0 atIndex:0];
                                                    [enc setBuffer:l_row_bufs[kb] offset:0 atIndex:1];
                                                    [enc setBuffer:u_buf          offset:0 atIndex:2];
                                                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                                    [enc dispatchThreadgroups:MTLSizeMake((prev_cols + 31u) / 32u, (R + 31u) / 32u, 1)
                                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                                }
                                            }
                                            if (apply_gu_ldlq && h_reg_buf != nil) {
                                                // QH = Q_UNIT @ H_reg
                                                QtipEncGemmParamsHost gp{R, K, K, K, K, K, 1.0f, 0.0f};
                                                [enc setComputePipelineState:pso_gemm];
                                                [enc setBuffer:qu_buf    offset:0 atIndex:0];
                                                [enc setBuffer:h_reg_buf offset:0 atIndex:1];
                                                [enc setBuffer:qh_buf    offset:0 atIndex:2];
                                                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                                [enc dispatchThreadgroups:MTLSizeMake((K + 31u) / 32u, (R + 31u) / 32u, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                            }
                                            // Exact H-optimal (gate/up) or Euclidean-optimal (down) row scale s*
                                            QtipEncScaleParamsHost sp_h{R, K, (apply_gu_ldlq && h_reg_buf != nil) ? 1u : 0u, 0u};
                                            [enc setComputePipelineState:pso_scale];
                                            [enc setBuffer:qu_buf  offset:0 atIndex:0];
                                            [enc setBuffer:qh_buf  offset:0 atIndex:1];
                                            [enc setBuffer:rot_buf offset:0 atIndex:2];
                                            [enc setBuffer:sc_buf  offset:0 atIndex:3];
                                            [enc setBytes:&sp_h length:sizeof(sp_h) atIndex:4];
                                            [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                            [enc endEncoding];
                                        }

                                        [cbuf commit];
                                        [cbuf waitUntilCompleted];
                                        if ([cbuf status] != MTLCommandBufferStatusCompleted) {
                                            std::fprintf(stderr, "[qtip-moe] GPU encode CB failed: %s\n",
                                                         [[[cbuf error] localizedDescription] UTF8String] ?: "unknown");
                                            return false;
                                        }

                                        const off_t p_off = static_cast<off_t>(off_pay)  + static_cast<off_t>(static_cast<size_t>(e0) * exp_pay_bytes);
                                        const off_t t_off = static_cast<off_t>(off_tail) + static_cast<off_t>(static_cast<size_t>(e0) * exp_tail_b);
                                        const off_t s_off = static_cast<off_t>(off_sc)   + static_cast<off_t>(static_cast<size_t>(e0) * exp_sc_bytes);
                                        if (!pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>([pay_buf contents]),  static_cast<size_t>(ec) * exp_pay_bytes, p_off) ||
                                            !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>([tail_buf contents]), static_cast<size_t>(ec) * exp_tail_b,    t_off) ||
                                            !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>([sc_buf contents]),   static_cast<size_t>(ec) * exp_sc_bytes,  s_off)) {
                                            return false;
                                        }
                                    }
                                }
                                return true;
                            };

                            if (!run_proj(sp.eff_rate_gate(), layer_has_gu_ldlq, use_ldlq_gpu,
                                          src.wg, src.sg, src.bg, src.g_stride_elems, src.g_off_elems, sp.I, sp.D, sp.seed_gu,
                                          rec.off_gate_pay, rec.off_gate_tail, rec.off_gate_sc) ||
                                !run_proj(sp.eff_rate_up(), layer_has_gu_ldlq, use_ldlq_gpu,
                                          src.wu, src.su, src.bu, src.u_stride_elems, src.u_off_elems, sp.I, sp.D, sp.seed_gu,
                                          rec.off_up_pay,   rec.off_up_tail,   rec.off_up_sc)   ||
                                !run_proj(sp.eff_rate_down(), false, use_ldlq_gpu,
                                          src.wd, src.sd, src.bd, static_cast<size_t>(sp.D) * sp.I, 0u, sp.D, sp.I, sp.seed_dn,
                                          rec.off_dn_pay,   rec.off_dn_tail,   rec.off_dn_sc)) {
                                gpu_ok = false;
                                break;
                            }
                            // Release clean page-cache pages for finished BF16 tensors so 106 GiB checkpoints stay low-RSS.
                            if (src.is_bf16) {
                                madvise_dontneed_range(maps[src.wg->shard_idx], src.wg->byte_offset, src.wg->nbytes, page_size);
                                if (src.wu != src.wg) {
                                    madvise_dontneed_range(maps[src.wu->shard_idx], src.wu->byte_offset, src.wu->nbytes, page_size);
                                }
                                madvise_dontneed_range(maps[src.wd->shard_idx], src.wd->byte_offset, src.wd->nbytes, page_size);
                            }
                            if (((si + 1u) % 4u) == 0u || (si + 1u) == sources.size()) {
                                const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                                std::fprintf(stderr, "[qtip-moe] GPU encoded %zu/%zu layers (%.0f%%, %.1fs elapsed)\n",
                                             si + 1u, sources.size(), 100.0 * double(si + 1u) / double(sources.size()), el_s);
                                std::fflush(stderr);
                            }
                        }
                    }
                    gpu_done = gpu_ok;
                }
            }
        }
    }

    // 4. Fallback multi-threaded (layer, expert-chunk) NEON Viterbi encoding -> non-overlapping pwrite_all.
    std::atomic<bool> failed{false};
    if (!gpu_done) {
        std::atomic<size_t> next_task{0};
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned max_w = std::max<unsigned>(1u, hw > 2u ? hw - 2u : 1u);
        const unsigned n_threads = std::min<unsigned>(max_w, static_cast<unsigned>(std::max<size_t>(1u, tasks.size())));

        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (unsigned ti = 0u; ti < n_threads; ++ti) {
            workers.emplace_back([&]() {
                auto vsc = std::make_unique<ViterbiScratch>();
                std::vector<float> mat_f32;
                std::vector<float> row_buf;
                std::vector<uint32_t> pay_c;
                std::vector<uint8_t>  tail_c;
                std::vector<uint16_t> sc_c;

                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t tk_i = next_task.fetch_add(1u, std::memory_order_relaxed);
                    if (tk_i >= tasks.size()) break;
                    const ChunkTask& tk = tasks[tk_i];
                    const LayerSource& src = sources[tk.src_idx];
                    const QtipMoeLayerSpec& sp = specs[src.spec_idx];
                    const QtipMoeLayerRecord& rec = out_records[src.spec_idx];

                    auto process_proj = [&](QtipRate proj_rate,
                                            const RawTensorLoc* lw, const RawTensorLoc* ls, const RawTensorLoc* lb,
                                            size_t bf16_row_stride_elems, size_t bf16_row_off_elems,
                                            uint32_t N, uint32_t K, uint32_t seed,
                                            uint64_t off_pay, uint64_t off_tail, uint64_t off_sc) -> bool {
                        const CodebookSoaF32& cb = codebooks.at(static_cast<uint8_t>(proj_rate));
                        const uint8_t* wp = reinterpret_cast<const uint8_t*>(maps[lw->shard_idx].ptr) + lw->byte_offset;
                        const uint8_t* sp_b = (!src.is_bf16 && ls) ? (reinterpret_cast<const uint8_t*>(maps[ls->shard_idx].ptr) + ls->byte_offset) : nullptr;
                        const uint8_t* bp_b = (!src.is_bf16 && lb) ? (reinterpret_cast<const uint8_t*>(maps[lb->shard_idx].ptr) + lb->byte_offset) : nullptr;

                        const size_t n_kblks   = K / 256u;
                        const size_t exp_pay_u = static_cast<size_t>(N) * n_kblks * cb.pay_u32;
                        const size_t exp_tail  = static_cast<size_t>(N) * n_kblks;
                        const size_t exp_sc    = static_cast<size_t>(N);

                        mat_f32.resize(static_cast<size_t>(N) * K);
                        pay_c.assign(static_cast<size_t>(tk.ec) * exp_pay_u, 0u);
                        tail_c.assign(static_cast<size_t>(tk.ec) * exp_tail, 0u);
                        sc_c.assign(static_cast<size_t>(tk.ec) * exp_sc, 0u);

                        for (uint32_t ee = 0u; ee < tk.ec; ++ee) {
                            const uint32_t e = tk.e0 + ee;
                            if (src.is_bf16) {
                                dequant_bf16_expert(wp, e, N, K, bf16_row_stride_elems, bf16_row_off_elems, mat_f32.data());
                            } else {
                                dequant_q4_g64_expert(wp, sp_b, bp_b, ls->dtype, e, N, K, mat_f32.data());
                            }
                            encode_expert_matrix_into(
                                mat_f32.data(), N, K, cb, seed, /*apply_fwht=*/true, *vsc, row_buf,
                                pay_c.data()  + static_cast<size_t>(ee) * exp_pay_u,
                                tail_c.data() + static_cast<size_t>(ee) * exp_tail,
                                sc_c.data()   + static_cast<size_t>(ee) * exp_sc,
                                nullptr);
                        }

                        const off_t p_off = static_cast<off_t>(off_pay)  + static_cast<off_t>(static_cast<size_t>(tk.e0) * exp_pay_u * 4u);
                        const off_t t_off = static_cast<off_t>(off_tail) + static_cast<off_t>(static_cast<size_t>(tk.e0) * exp_tail);
                        const off_t s_off = static_cast<off_t>(off_sc)   + static_cast<off_t>(static_cast<size_t>(tk.e0) * exp_sc * 2u);
                        return pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(pay_c.data()),  pay_c.size() * 4u, p_off) &&
                               pwrite_all(out_fd.fd, tail_c.data(),                                    tail_c.size(),     t_off) &&
                               pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(sc_c.data()),   sc_c.size() * 2u,  s_off);
                    };

                    if (!process_proj(sp.eff_rate_gate(), src.wg, src.sg, src.bg, src.g_stride_elems, src.g_off_elems, sp.I, sp.D, sp.seed_gu, rec.off_gate_pay, rec.off_gate_tail, rec.off_gate_sc) ||
                        !process_proj(sp.eff_rate_up(),   src.wu, src.su, src.bu, src.u_stride_elems, src.u_off_elems, sp.I, sp.D, sp.seed_gu, rec.off_up_pay,   rec.off_up_tail,   rec.off_up_sc)   ||
                        !process_proj(sp.eff_rate_down(), src.wd, src.sd, src.bd, static_cast<size_t>(sp.D) * sp.I, 0u, sp.D, sp.I, sp.seed_dn, rec.off_dn_pay,   rec.off_dn_tail,   rec.off_dn_sc)) {
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    }
    maps.clear();

    if (failed.load(std::memory_order_acquire)) { cleanup_tmp(); return false; }

    std::vector<uint8_t> hdr_page(data_start, 0u);
    QtipMoeHeader hdr{};
    std::memcpy(hdr.magic, kQtipMoeMagic, sizeof(kQtipMoeMagic));
    hdr.version          = kQtipMoeVersion;
    hdr.fp_lo            = fp_lo;
    hdr.fp_hi            = fp_hi;
    hdr.num_layers       = static_cast<uint32_t>(specs.size());
    hdr.data_start_off   = static_cast<uint32_t>(data_start);
    hdr.total_file_bytes = total_bytes;
    hdr.mode_u32         = static_cast<uint32_t>(mode);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_page.data() + sizeof(hdr), out_records.data(), out_records.size() * sizeof(QtipMoeLayerRecord));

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
    std::fprintf(stderr, "[qtip-moe] Built %.2f MiB QTIP-256st cache in %.2fs (%.1f MB/s)\n",
                 double(total_bytes) / (1024.0 * 1024.0), secs,
                 (secs > 0.0) ? (double(total_bytes) / (secs * 1e6)) : 0.0);
    out_file_size = total_bytes;
    return true;
}

} // namespace

// ============================================================================
// QtipMoeCache
// ============================================================================
QtipMoeCache::~QtipMoeCache() { release(); }

void QtipMoeCache::release() {
    @autoreleasepool {
        ready_ = false;
        last_open_was_hit_ = false;
        mode_ = QtipMoeMode::Off;
        last_open_ms_ = 0.0;
        layers_.clear();
        for (auto& sr : sub_ranges_) sr.mtl_buffer = nil;
        sub_ranges_.clear();
        region_.reset();
        file_size_ = 0;
        mapped_bytes_ = 0;
        cache_path_.clear();
    }
}

std::vector<QtipMoeLayerSpec> QtipMoeCache::build_qwen4_specs(QtipMoeMode mode,
                                                              uint32_t num_layers,
                                                              uint32_t E,
                                                              uint32_t D,
                                                              uint32_t I,
                                                              bool use_q4_for_r35_tiers) {
    std::vector<QtipMoeLayerSpec> specs;
    specs.reserve(num_layers);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        QtipMoeLayerSpec sp;
        sp.layer_idx  = l;
        sp.src_prefix = "model.layers." + std::to_string(l) + ".mlp.switch_mlp";
        sp.E          = E;
        sp.D          = D;
        sp.I          = I;
        sp.seed_gu    = 200003u + l * 4099u + 1u;
        sp.seed_dn    = 200003u + l * 4099u + 2u;

        const bool is_endpoint = (l <= 1u) || (l + 1u >= num_layers);
        const bool is_near_end = !is_endpoint && ((l <= 3u) || (l + 3u >= num_layers));
        const QtipRate mid_tier = use_q4_for_r35_tiers ? QtipRate::NativeQ4 : QtipRate::R35;

        switch (mode) {
            case QtipMoeMode::FisherC:
                sp.rate = is_endpoint ? QtipRate::NativeQ4 : (is_near_end ? mid_tier : QtipRate::R30);
                break;
            case QtipMoeMode::FisherA:
                sp.rate = is_endpoint ? QtipRate::NativeQ4 : (is_near_end ? mid_tier : QtipRate::R25);
                break;
            case QtipMoeMode::FisherE:
                sp.rate = is_endpoint ? QtipRate::NativeQ4 : QtipRate::R30;
                break;
            case QtipMoeMode::Fisher2:
                sp.rate = is_endpoint ? QtipRate::NativeQ4 : (is_near_end ? QtipRate::R25 : QtipRate::R20);
                break;
            case QtipMoeMode::Fisher16G:
                if (is_endpoint) {
                    sp.rate = QtipRate::NativeQ4;
                } else if (is_near_end) {
                    sp.rate = QtipRate::R25; sp.rate_up = QtipRate::R25; sp.rate_down = QtipRate::R35;
                } else {
                    sp.rate = QtipRate::R20; sp.rate_up = QtipRate::R20; sp.rate_down = QtipRate::R30;
                }
                break;
            case QtipMoeMode::FisherW3:
                if (is_endpoint) {
                    sp.rate = QtipRate::NativeQ4;
                } else if (is_near_end) {
                    sp.rate = QtipRate::R25; sp.rate_up = QtipRate::R30; sp.rate_down = QtipRate::R35;
                } else {
                    sp.rate = QtipRate::R20; sp.rate_up = QtipRate::R25; sp.rate_down = QtipRate::R30;
                }
                break;
            case QtipMoeMode::FisherHQ:
                if (is_endpoint) {
                    sp.rate = QtipRate::NativeQ4;
                } else if (is_near_end) {
                    sp.rate = QtipRate::R30; sp.rate_up = QtipRate::R35; sp.rate_down = QtipRate::R35;
                } else {
                    sp.rate = QtipRate::R25; sp.rate_up = QtipRate::R30; sp.rate_down = QtipRate::R35;
                }
                break;
            case QtipMoeMode::Uniform20:
                sp.rate = QtipRate::R20;
                break;
            case QtipMoeMode::Uniform25:
                sp.rate = QtipRate::R25;
                break;
            case QtipMoeMode::Uniform30:
                sp.rate = QtipRate::R30;
                break;
            case QtipMoeMode::Uniform35:
                sp.rate = QtipRate::R35;
                break;
            default:
                sp.rate = QtipRate::NativeQ4;
                break;
        }
        specs.push_back(std::move(sp));
    }
    return specs;
}

float QtipMoeCache::fwht_sign(uint32_t seed, uint32_t col) noexcept {
    uint32_t h = (col ^ (seed * 2654435761u)) * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

void QtipMoeCache::fwht256_rows_f32(const float* in, float* out, uint32_t num_rows, uint32_t K, uint32_t seed) {
    if (K == 0u || (K % 256u) != 0u) {
        throw std::invalid_argument("fwht256_rows_f32: K must be positive multiple of 256");
    }
    std::vector<float> signs(K);
    for (uint32_t k = 0u; k < K; ++k) signs[k] = fwht_sign(seed, k);
    const uint32_t n_kblks = K >> 8u;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const float* sr = in + static_cast<size_t>(r) * K;
        float* dr = out + static_cast<size_t>(r) * K;
        for (uint32_t k = 0u; k < K; ++k) dr[k] = sr[k] * signs[k];
        for (uint32_t kb = 0u; kb < n_kblks; ++kb) fwht256_inplace(dr + kb * 256u);
    }
}

void QtipMoeCache::ifwht256_rows_f32(const float* in, float* out, uint32_t num_rows, uint32_t K, uint32_t seed) {
    if (K == 0u || (K % 256u) != 0u) {
        throw std::invalid_argument("ifwht256_rows_f32: K must be positive multiple of 256");
    }
    std::vector<float> signs(K);
    for (uint32_t k = 0u; k < K; ++k) signs[k] = fwht_sign(seed, k);
    const uint32_t n_kblks = K >> 8u;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const float* sr = in + static_cast<size_t>(r) * K;
        float* dr = out + static_cast<size_t>(r) * K;
        if (dr != sr) std::memcpy(dr, sr, static_cast<size_t>(K) * sizeof(float));
        for (uint32_t kb = 0u; kb < n_kblks; ++kb) fwht256_inplace(dr + kb * 256u);
        for (uint32_t k = 0u; k < K; ++k) dr[k] *= signs[k];
    }
}

void QtipMoeCache::build_codebook_f16(QtipRate rate, std::vector<uint16_t>& out_lut_f16) {
    uint32_t B = 0u, V = 0u, pay_u32 = 0u, n_edges = 0u;
    if (!qtip_rate_params(rate, B, V, pay_u32, n_edges)) {
        throw std::invalid_argument("build_codebook_f16: invalid QtipRate");
    }
    out_lut_f16.resize(static_cast<size_t>(n_edges) * 2u);
    for (uint32_t c = 0u; c < n_edges; ++c) {
        eval_poly7_bt_f16(c, out_lut_f16[2u * c], out_lut_f16[2u * c + 1u]);
    }
}

void QtipMoeCache::encode_matrix_f32(const float* W_raw,
                                     uint32_t N, uint32_t K,
                                     QtipRate rate,
                                     uint32_t fwht_seed,
                                     bool apply_fwht,
                                     std::vector<uint32_t>& out_pay,
                                     std::vector<uint8_t>&  out_tail,
                                     std::vector<uint16_t>& out_scales,
                                     std::vector<float>*    out_W_rot_hat) {
    if (N == 0u || (N % 32u) != 0u || K == 0u || (K % 256u) != 0u) {
        throw std::invalid_argument("encode_matrix_f32: N must be multiple of 32 and K multiple of 256");
    }
    const CodebookSoaF32 cb = make_codebook_soa_f32(rate);
    const uint32_t n_kblks = K >> 8u;
    out_pay.assign(static_cast<size_t>(N / 32u) * n_kblks * cb.pay_u32 * 32u, 0u);
    out_tail.assign(static_cast<size_t>(N / 32u) * n_kblks * 32u, 0u);
    out_scales.assign(N, 0u);
    if (out_W_rot_hat) out_W_rot_hat->assign(static_cast<size_t>(N) * K, 0.0f);

    auto vsc = std::make_unique<ViterbiScratch>();
    std::vector<float> row_buf;
    encode_expert_matrix_into(W_raw, N, K, cb, fwht_seed, apply_fwht, *vsc, row_buf,
                              out_pay.data(), out_tail.data(), out_scales.data(),
                              out_W_rot_hat ? out_W_rot_hat->data() : nullptr);
}

void QtipMoeCache::decode_matrix_f32(const uint32_t* pay,
                                     const uint8_t*  tail,
                                     const uint16_t* scales,
                                     uint32_t N, uint32_t K,
                                     QtipRate rate,
                                     float* out_W_rot_hat) {
    if (N == 0u || (N % 32u) != 0u || K == 0u || (K % 256u) != 0u) {
        throw std::invalid_argument("decode_matrix_f32: invalid shape");
    }
    const CodebookSoaF32 cb = make_codebook_soa_f32(rate);
    const uint32_t n_kblks   = K >> 8u;
    const uint32_t T         = 256u / cb.V;
    const uint32_t edge_mask = (1u << (kTrellisL + cb.B)) - 1u;
    const size_t   blk_pay   = static_cast<size_t>(cb.pay_u32) * 32u;

    uint32_t blk_words[32];
    for (uint32_t n = 0u; n < N; ++n) {
        const float sc = fp16_to_f32(scales[n]);
        const uint32_t rg = n >> 5u;
        const uint32_t ln = n & 31u;
        for (uint32_t kb = 0u; kb < n_kblks; ++kb) {
            const uint32_t* bp = pay + (static_cast<size_t>(rg) * n_kblks + kb) * blk_pay + ln;
            for (uint32_t w = 0u; w < cb.pay_u32; ++w) {
                blk_words[w] = bp[static_cast<size_t>(w) * 32u];
            }
            blk_words[cb.pay_u32] = static_cast<uint32_t>(tail[(static_cast<size_t>(rg) * n_kblks + kb) * 32u + ln]);
            blk_words[cb.pay_u32 + 1u] = 0u;

            float* dst = out_W_rot_hat + static_cast<size_t>(n) * K + kb * 256u;
            for (uint32_t r = 0u; r < T; ++r) {
                const uint32_t edge = read_bits_lsb(blk_words, static_cast<uint64_t>(r) * cb.B, edge_mask);
                dst[2u * r]      = cb.ev0[edge] * sc;
                dst[2u * r + 1u] = cb.ev1[edge] * sc;
            }
        }
    }
}

void QtipMoeCache::decode_matrix_unrotated_f32(const uint32_t* pay,
                                               const uint8_t*  tail,
                                               const uint16_t* scales,
                                               uint32_t N, uint32_t K,
                                               QtipRate rate,
                                               uint32_t fwht_seed,
                                               float* out_W_hat) {
    decode_matrix_f32(pay, tail, scales, N, K, rate, out_W_hat);
    ifwht256_rows_f32(out_W_hat, out_W_hat, N, K, fwht_seed);
}

bool QtipMoeCache::open_or_build(id device_id,
                                 const std::string& model_dir,
                                 const std::vector<QtipMoeLayerSpec>& specs,
                                 QtipMoeMode mode,
                                 const std::string& cache_dir_override,
                                 MetalContext* ctx,
                                 const std::string& bf16_src_dir,
                                 const std::string& hessian_path) {
    @autoreleasepool {
        const auto t_start = std::chrono::steady_clock::now();
        release();
        if (specs.empty() || !device_id) return false;
        id<MTLDevice> device = device_id;
        const size_t page_size = std::max<size_t>(kSectionAlign, static_cast<size_t>(sysconf(_SC_PAGESIZE)));

        const std::string src_dir = !bf16_src_dir.empty() ? bf16_src_dir : model_dir;
        const std::vector<std::string> shard_paths = list_model_shards(src_dir);
        if (shard_paths.empty()) return false;
        std::vector<ShardFingerprint> shards;
        shards.reserve(shard_paths.size());
        for (const auto& sp : shard_paths) {
            struct stat st{};
            if (stat(sp.c_str(), &st) != 0) return false;
            shards.push_back(ShardFingerprint{
                sp, fs::path(sp).filename().string(),
                static_cast<uint64_t>(st.st_size),
                static_cast<int64_t>(st.st_mtimespec.tv_sec),
                static_cast<int64_t>(st.st_mtimespec.tv_nsec)
            });
        }

        uint64_t fp_lo = 0, fp_hi = 0;
        std::string hex16;
        compute_fingerprint(shards, specs, mode, hessian_path, fp_lo, fp_hi, hex16);

        const std::string cdir = resolve_cache_dir(cache_dir_override);
        if (cdir.empty()) return false;
        std::error_code ec;
        fs::create_directories(cdir, ec);
        if (ec) return false;

        const std::string src_tag = (!bf16_src_dir.empty() ? "bf16_" : "") +
                                    (!hessian_path.empty() ? std::string("ldlq_") : std::string(""));
        cache_path_ = cdir + "/qtip_moe_" + src_tag + qtip_moe_mode_name(mode) + "_" + hex16 + ".bin";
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

        std::vector<QtipMoeLayerRecord> records;
        size_t fsz = 0;
        bool valid = validate_existing_cache(cache_path_, fp_lo, fp_hi, mode, specs, page_size, records, fsz);
        const bool was_hit = valid;
        if (!valid) {
            valid = build_cache_file(cache_path_, shards, specs, mode, fp_lo, fp_hi, page_size, records, fsz, ctx, hessian_path);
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
        region_->ptr  = ptr;
        region_->size = fsz;
        file_size_    = fsz;

        const size_t max_buf = std::max<size_t>(page_size, static_cast<size_t>([device maxBufferLength]) & ~(page_size - 1u));
        size_t pos = 0;
        while (pos < fsz) {
            size_t len = std::min(fsz - pos, max_buf);
            if (pos + len < fsz) {
                for (const auto& r : records) {
                    QtipRate rg = QtipRate::NativeQ4, ru = QtipRate::NativeQ4, rd = QtipRate::NativeQ4;
                    unpack_record_rates(r, rg, ru, rd);
                    if (rg == QtipRate::NativeQ4) continue;
                    size_t dn_pay_b = 0, dn_tail_b = 0, dn_sc_b = 0;
                    proj_byte_sizes(r.E, r.D, r.I, rd, dn_pay_b, dn_tail_b, dn_sc_b);
                    const size_t r_end = align_up(r.off_dn_sc + dn_sc_b, page_size);
                    if (r.off_gate_pay < pos + len && r_end > pos + len) {
                        len = static_cast<size_t>(r.off_gate_pay) - pos;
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
                    tv.buffer   = sr.mtl_buffer;
                    tv.offset   = static_cast<size_t>(off - sr.offset);
                    tv.nbytes   = nb;
                    tv.host_ptr = reinterpret_cast<const uint8_t*>(region_->ptr) + off;
                    tv.dtype    = dt;
                    return tv;
                }
            }
            return {};
        };

        layers_.resize(records.size());
        size_t active_qtip = 0u;
        for (size_t i = 0; i < records.size(); ++i) {
            const auto& r = records[i];
            QtipMoeLayerView lv;
            lv.layer_idx = r.layer_idx;
            lv.E         = r.E;
            lv.D         = r.D;
            lv.I         = r.I;
            QtipRate rg = QtipRate::NativeQ4, ru = QtipRate::NativeQ4, rd = QtipRate::NativeQ4;
            unpack_record_rates(r, rg, ru, rd);
            lv.rate      = rg;
            lv.rate_up   = ru;
            lv.rate_down = rd;
            lv.seed_gu   = r.seed_gu;
            lv.seed_dn   = r.seed_dn;

            if (lv.rate != QtipRate::NativeQ4) {
                size_t g_pay_b = 0, g_tail_b = 0, g_sc_b = 0;
                size_t u_pay_b = 0, u_tail_b = 0, u_sc_b = 0;
                size_t dn_pay_b = 0, dn_tail_b = 0, dn_sc_b = 0;
                proj_byte_sizes(r.E, r.I, r.D, rg, g_pay_b, g_tail_b, g_sc_b);
                proj_byte_sizes(r.E, r.I, r.D, ru, u_pay_b, u_tail_b, u_sc_b);
                proj_byte_sizes(r.E, r.D, r.I, rd, dn_pay_b, dn_tail_b, dn_sc_b);

                lv.gate.pay    = make_tv(r.off_gate_pay,  g_pay_b,  DType::U32);
                lv.gate.tail   = make_tv(r.off_gate_tail, g_tail_b, DType::U8);
                lv.gate.scales = make_tv(r.off_gate_sc,   g_sc_b,   DType::F16);
                lv.gate.N = r.I; lv.gate.K = r.D;

                lv.up.pay      = make_tv(r.off_up_pay,    u_pay_b,  DType::U32);
                lv.up.tail     = make_tv(r.off_up_tail,   u_tail_b, DType::U8);
                lv.up.scales   = make_tv(r.off_up_sc,     u_sc_b,   DType::F16);
                lv.up.N = r.I; lv.up.K = r.D;

                lv.down.pay    = make_tv(r.off_dn_pay,    dn_pay_b, DType::U32);
                lv.down.tail   = make_tv(r.off_dn_tail,   dn_tail_b,DType::U8);
                lv.down.scales = make_tv(r.off_dn_sc,     dn_sc_b,  DType::F16);
                lv.down.N = r.D; lv.down.K = r.I;

                if (!lv.valid()) { release(); return false; }
                ++active_qtip;
            }
            layers_[i] = std::move(lv);
        }

        mapped_bytes_      = fsz;
        mode_              = mode;
        last_open_was_hit_ = was_hit;
        last_open_ms_      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        ready_             = true;

        std::fprintf(stderr, "[qtip-moe] Opened MAP_SHARED QTIP-256st cache (%s, %.2f ms): %.2f MiB (%zu/%zu QTIP layers, %zu MTLBuffer%s)\n",
                     was_hit ? "warm hit" : "cold build", last_open_ms_,
                     double(fsz) / (1024.0 * 1024.0), active_qtip, layers_.size(),
                     sub_ranges_.size(), sub_ranges_.size() == 1 ? "" : "s");
        return true;
    }
}

bool QtipMoeCache::open_standalone(id device_id,
                                   const std::string& bin_path,
                                   uint32_t expected_layers,
                                   uint32_t expected_E,
                                   uint32_t expected_D,
                                   uint32_t expected_I) {
    @autoreleasepool {
        const auto t_start = std::chrono::steady_clock::now();
        release();
        if (bin_path.empty() || !device_id) return false;
        id<MTLDevice> device = device_id;
        const size_t page_size = std::max<size_t>(kSectionAlign, static_cast<size_t>(sysconf(_SC_PAGESIZE)));

        std::vector<QtipMoeLayerRecord> records;
        size_t fsz = 0;
        QtipMoeMode detected_mode = QtipMoeMode::Off;
        if (!validate_standalone_bin(bin_path, expected_layers, expected_E, expected_D, expected_I,
                                     page_size, records, fsz, detected_mode)) {
            return false;
        }

        ScopedFd fd(open(bin_path.c_str(), O_RDONLY | O_NOFOLLOW));
        if (fd.fd < 0) return false;
        void* ptr = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (ptr == MAP_FAILED) return false;
        fd.reset();

        cache_path_   = bin_path;
        region_       = std::make_shared<MmapRegion>();
        region_->ptr  = ptr;
        region_->size = fsz;
        file_size_    = fsz;

        const size_t max_buf = std::max<size_t>(page_size, static_cast<size_t>([device maxBufferLength]) & ~(page_size - 1u));
        size_t pos = 0;
        while (pos < fsz) {
            size_t len = std::min(fsz - pos, max_buf);
            if (pos + len < fsz) {
                for (const auto& r : records) {
                    QtipRate rg = QtipRate::NativeQ4, ru = QtipRate::NativeQ4, rd = QtipRate::NativeQ4;
                    unpack_record_rates(r, rg, ru, rd);
                    if (rg == QtipRate::NativeQ4) continue;
                    size_t dn_pay_b = 0, dn_tail_b = 0, dn_sc_b = 0;
                    proj_byte_sizes(r.E, r.D, r.I, rd, dn_pay_b, dn_tail_b, dn_sc_b);
                    const size_t r_end = align_up(r.off_dn_sc + dn_sc_b, page_size);
                    if (r.off_gate_pay < pos + len && r_end > pos + len) {
                        len = static_cast<size_t>(r.off_gate_pay) - pos;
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
                    tv.buffer   = sr.mtl_buffer;
                    tv.offset   = static_cast<size_t>(off - sr.offset);
                    tv.nbytes   = nb;
                    tv.host_ptr = reinterpret_cast<const uint8_t*>(region_->ptr) + off;
                    tv.dtype    = dt;
                    return tv;
                }
            }
            return {};
        };

        layers_.resize(records.size());
        size_t active_qtip = 0u;
        for (size_t i = 0; i < records.size(); ++i) {
            const auto& r = records[i];
            QtipMoeLayerView lv;
            lv.layer_idx = r.layer_idx;
            lv.E         = r.E;
            lv.D         = r.D;
            lv.I         = r.I;
            QtipRate rg = QtipRate::NativeQ4, ru = QtipRate::NativeQ4, rd = QtipRate::NativeQ4;
            unpack_record_rates(r, rg, ru, rd);
            lv.rate      = rg;
            lv.rate_up   = ru;
            lv.rate_down = rd;
            lv.seed_gu   = r.seed_gu;
            lv.seed_dn   = r.seed_dn;

            if (lv.rate != QtipRate::NativeQ4) {
                size_t g_pay_b = 0, g_tail_b = 0, g_sc_b = 0;
                size_t u_pay_b = 0, u_tail_b = 0, u_sc_b = 0;
                size_t dn_pay_b = 0, dn_tail_b = 0, dn_sc_b = 0;
                proj_byte_sizes(r.E, r.I, r.D, rg, g_pay_b, g_tail_b, g_sc_b);
                proj_byte_sizes(r.E, r.I, r.D, ru, u_pay_b, u_tail_b, u_sc_b);
                proj_byte_sizes(r.E, r.D, r.I, rd, dn_pay_b, dn_tail_b, dn_sc_b);

                lv.gate.pay    = make_tv(r.off_gate_pay,  g_pay_b,  DType::U32);
                lv.gate.tail   = make_tv(r.off_gate_tail, g_tail_b, DType::U8);
                lv.gate.scales = make_tv(r.off_gate_sc,   g_sc_b,   DType::F16);
                lv.gate.N = r.I; lv.gate.K = r.D;

                lv.up.pay      = make_tv(r.off_up_pay,    u_pay_b,  DType::U32);
                lv.up.tail     = make_tv(r.off_up_tail,   u_tail_b, DType::U8);
                lv.up.scales   = make_tv(r.off_up_sc,     u_sc_b,   DType::F16);
                lv.up.N = r.I; lv.up.K = r.D;

                lv.down.pay    = make_tv(r.off_dn_pay,    dn_pay_b, DType::U32);
                lv.down.tail   = make_tv(r.off_dn_tail,   dn_tail_b,DType::U8);
                lv.down.scales = make_tv(r.off_dn_sc,     dn_sc_b,  DType::F16);
                lv.down.N = r.D; lv.down.K = r.I;

                if (!lv.valid()) { release(); return false; }
                ++active_qtip;
            }
            layers_[i] = std::move(lv);
        }

        mapped_bytes_      = fsz;
        mode_              = detected_mode;
        last_open_was_hit_ = true;
        last_open_ms_      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        ready_             = true;

        std::fprintf(stderr, "[qtip-moe] Opened standalone QTIP-256st weights (%s, %.2f ms): %.2f MiB (%zu/%zu QTIP layers, %zu MTLBuffer%s)\n",
                     qtip_moe_mode_name(mode_), last_open_ms_,
                     double(fsz) / (1024.0 * 1024.0), active_qtip, layers_.size(),
                     sub_ranges_.size(), sub_ranges_.size() == 1 ? "" : "s");
        return true;
    }
}

bool QtipMoeCache::export_standalone_bin(const std::string& src_dir,
                                         const std::vector<QtipMoeLayerSpec>& specs,
                                         QtipMoeMode mode,
                                         const std::string& out_bin_path,
                                         MetalContext* ctx,
                                         const std::string& hessian_path) {
    if (src_dir.empty() || specs.empty() || out_bin_path.empty()) return false;
    const size_t page_size = std::max<size_t>(kSectionAlign, static_cast<size_t>(sysconf(_SC_PAGESIZE)));
    const std::vector<std::string> shard_paths = list_model_shards(src_dir);
    if (shard_paths.empty()) return false;
    std::vector<ShardFingerprint> shards;
    shards.reserve(shard_paths.size());
    for (const auto& sp : shard_paths) {
        struct stat st{};
        if (stat(sp.c_str(), &st) != 0) return false;
        shards.push_back(ShardFingerprint{
            sp, fs::path(sp).filename().string(),
            static_cast<uint64_t>(st.st_size),
            static_cast<int64_t>(st.st_mtimespec.tv_sec),
            static_cast<int64_t>(st.st_mtimespec.tv_nsec)
        });
    }
    std::error_code ec;
    const fs::path parent = fs::path(out_bin_path).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);
    if (ec) return false;
    std::vector<QtipMoeLayerRecord> records;
    size_t fsz = 0;
    return build_cache_file(out_bin_path, shards, specs, mode, /*fp_lo=*/0ull, /*fp_hi=*/0ull,
                            page_size, records, fsz, ctx, hessian_path);
}

const QtipMoeLayerView& QtipMoeCache::layer(size_t idx) const {
    if (idx >= layers_.size()) throw std::out_of_range("QtipMoeCache::layer index out of range");
    return layers_[idx];
}

std::vector<id> QtipMoeCache::mtl_buffers() const {
    std::vector<id> out;
    out.reserve(sub_ranges_.size());
    for (const auto& sr : sub_ranges_) {
        if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
    }
    return out;
}

// ============================================================================
// QtipMoeEncoder
// ============================================================================
QtipMoeEncoder::~QtipMoeEncoder() { release(); }

int QtipMoeEncoder::rate_slot(QtipRate rate) noexcept {
    switch (rate) {
        case QtipRate::R20: return 0;
        case QtipRate::R25: return 1;
        case QtipRate::R30: return 2;
        case QtipRate::R35: return 3;
        default:            return -1;
    }
}

void QtipMoeEncoder::release() {
    @autoreleasepool {
        ready_ = false;
        pso_fwht256_ = pso_bucket_sort_ = pso_reduce_weighted_ = pso_reduce_inject_ = pso_reduce_sh_buf_ = pso_add_shared_ = nil;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                pso_m1_gu_[i][j] = nil;
                pso_moe_gu_sparse_[i][j] = pso_moe_gu_dense_[i][j] = pso_moe_gu_dense16_[i][j] = nil;
            }
            pso_m1_dn_[i] = pso_m1_dn_inject_[i] = nil;
            pso_moe_dn_sparse_[i] = pso_moe_dn_dense_[i] = pso_moe_dn_dense16_[i] = nil;
            pso_dequant_[i] = nil;
        }
        x_rot_ = mid_ = mid_rot_ = slots_out_ = nil;
        sorted_slots_ = items_sparse_ = items_dense_ = items_dense16_ = dispatch_args_ = bucket_counts_ = nil;
    }
}

bool QtipMoeEncoder::init(MetalContext& ctx,
                          const std::string& shader_dir,
                          uint32_t E,
                          uint32_t D,
                          uint32_t I,
                          uint32_t top_k,
                          uint32_t HC,
                          uint32_t max_m) {
    @autoreleasepool {
        release();
        if (E == 0u || E > 1024u || D == 0u || (D % 256u) != 0u ||
            I == 0u || (I % 256u) != 0u || top_k == 0u || max_m == 0u ||
            static_cast<uint64_t>(max_m) * top_k > 4096ull) {
            return false;
        }
        E_ = E; D_ = D; I_ = I; top_k_ = top_k; HC_ = HC; max_m_ = max_m;

        const PipelineHints h32 = PipelineHints::immutable_buffers(0u, /*tg_mult32=*/true);
        id qtip_lib = MetalContext::load_embedded_library(ctx.device(), "qtip_moe_m30.metallib");
        auto load_pso = [&](const std::string& name) -> id {
            if (qtip_lib) {
                return MetalContext::pipeline_cached(ctx.device(), "qtip_moe", qtip_lib, name, h32);
            }
            return ctx.pipeline("qtip_moe", name, h32);
        };
        if (!qtip_lib) {
            ctx.load_shader_file("qtip_moe", shader_dir + "/qtip_moe.metal");
        }

        pso_fwht256_         = load_pso("qtip_fwht256_f16");
        pso_bucket_sort_     = load_pso("qtip_moe_bucket_sort");
        pso_reduce_weighted_ = load_pso("qtip_moe_reduce_weighted");
        pso_reduce_inject_   = load_pso("qtip_moe_reduce_inject");
        pso_reduce_sh_buf_   = load_pso("qtip_moe_reduce_sh_buf");
        pso_add_shared_      = load_pso("qtip_moe_add_shared");

        if (!pso_fwht256_ || !pso_bucket_sort_ || !pso_reduce_weighted_ ||
            !pso_reduce_inject_ || !pso_reduce_sh_buf_ || !pso_add_shared_) {
            release();
            return false;
        }

        constexpr const char* kTags[4] = {"r20", "r25", "r30", "r35"};

        for (int i = 0; i < 4; ++i) {
            const std::string tag = kTags[i];
            pso_m1_gu_[i][i]          = load_pso("qtip_m1_gu_" + tag);
            pso_m1_dn_[i]             = load_pso("qtip_m1_dn_" + tag);
            pso_m1_dn_inject_[i]      = load_pso("qtip_m1_dn_inject_" + tag);
            pso_moe_gu_sparse_[i][i]  = load_pso("qtip_moe_gu_sparse_" + tag);
            pso_moe_gu_dense_[i][i]   = load_pso("qtip_moe_gu_dense_" + tag);
            pso_moe_gu_dense16_[i][i] = load_pso("qtip_moe_gu_dense16_" + tag);
            pso_moe_dn_sparse_[i]     = load_pso("qtip_moe_dn_sparse_" + tag);
            pso_moe_dn_dense_[i]      = load_pso("qtip_moe_dn_dense_" + tag);
            pso_moe_dn_dense16_[i]    = load_pso("qtip_moe_dn_dense16_" + tag);
            pso_dequant_[i]           = load_pso("qtip_dequant_" + tag);

            if (!pso_m1_gu_[i][i] || !pso_m1_dn_[i] || !pso_m1_dn_inject_[i] ||
                !pso_moe_gu_sparse_[i][i] || !pso_moe_gu_dense_[i][i] || !pso_moe_gu_dense16_[i][i] ||
                !pso_moe_dn_sparse_[i] || !pso_moe_dn_dense_[i] || !pso_moe_dn_dense16_[i] || !pso_dequant_[i]) {
                release();
                return false;
            }
        }
        // Load Wave-3 asymmetric Fisher-Rao Gate<Up pairs.
        constexpr struct { int g; int u; const char* tag; } kAsymPairs[4] = {
            {0, 1, "r20_r25"},
            {1, 2, "r25_r30"},
            {2, 3, "r30_r35"},
            {0, 2, "r20_r30"},
        };
        for (const auto& ap : kAsymPairs) {
            const std::string tag = ap.tag;
            pso_m1_gu_[ap.g][ap.u]          = load_pso("qtip_m1_gu_" + tag);
            pso_moe_gu_sparse_[ap.g][ap.u]  = load_pso("qtip_moe_gu_sparse_" + tag);
            pso_moe_gu_dense_[ap.g][ap.u]   = load_pso("qtip_moe_gu_dense_" + tag);
            pso_moe_gu_dense16_[ap.g][ap.u] = load_pso("qtip_moe_gu_dense16_" + tag);
        }

        const size_t max_slots = static_cast<size_t>(max_m_) * top_k_;
        const size_t max_items = max_slots;
        x_rot_         = ctx.alloc_shared(static_cast<size_t>(max_m_) * D_ * sizeof(uint16_t));
        mid_           = ctx.alloc_shared(max_slots * I_ * sizeof(uint16_t));
        mid_rot_       = ctx.alloc_shared(max_slots * I_ * sizeof(uint16_t));
        slots_out_     = ctx.alloc_shared(max_slots * D_ * sizeof(float));
        sorted_slots_  = ctx.alloc_shared(max_slots * sizeof(uint32_t));
        items_sparse_  = ctx.alloc_shared(max_items * sizeof(QtipMoeItem));
        items_dense_   = ctx.alloc_shared(max_items * sizeof(QtipMoeItem));
        items_dense16_ = ctx.alloc_shared(max_items * sizeof(QtipMoeItem));
        dispatch_args_ = ctx.alloc_shared(6u * 16u);
        bucket_counts_ = ctx.alloc_shared(4u * sizeof(uint32_t));

        ready_ = (x_rot_ && mid_ && mid_rot_ && slots_out_ &&
                  sorted_slots_ && items_sparse_ && items_dense_ && items_dense16_ &&
                  dispatch_args_ && bucket_counts_);
        if (!ready_) release();
        return ready_;
    }
}

std::vector<id> QtipMoeEncoder::scratch_buffers() const {
    std::vector<id> out;
    out.reserve(10);
    auto push = [&](id b) { if (b != nil) out.push_back(b); };
    push(x_rot_);
    push(mid_);
    push(mid_rot_);
    push(slots_out_);
    push(sorted_slots_);
    push(items_sparse_);
    push(items_dense_);
    push(items_dense16_);
    push(dispatch_args_);
    push(bucket_counts_);
    return out;
}

std::vector<id> QtipMoeEncoder::mtl_buffers() const {
    return scratch_buffers();
}

void QtipMoeEncoder::encode_fwht256(id enc_id,
                                    id x_in_f16,
                                    id x_out_f16,
                                    uint32_t num_rows,
                                    uint32_t K,
                                    uint32_t seed,
                                    size_t x_in_offset) const {
    if (!ready_ || num_rows == 0u || K == 0u || (K % 256u) != 0u) {
        throw std::runtime_error("QtipMoeEncoder::encode_fwht256: invalid state or shape");
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const QtipFwhtParams fp{num_rows, K, seed, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fwht256_];
    [enc setBuffer:(id<MTLBuffer>)x_in_f16  offset:x_in_offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_out_f16 offset:0           atIndex:1];
    [enc setBytes:&fp length:sizeof(fp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(K >> 8u, num_rows, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

void QtipMoeEncoder::encode_dequant_verify(id enc_id,
                                           const QtipProjView& pv,
                                           QtipRate rate,
                                           uint32_t expert_idx,
                                           id out_f32) const {
    const int rs = rate_slot(rate);
    if (!ready_ || rs < 0 || !pv.valid()) {
        throw std::runtime_error("QtipMoeEncoder::encode_dequant_verify: invalid state or rate");
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const QtipDequantParams dp{pv.N, pv.K, expert_idx, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dequant_[rs]];
    [enc setBuffer:(id<MTLBuffer>)pv.pay.buffer    offset:pv.pay.offset    atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)pv.tail.buffer   offset:pv.tail.offset   atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)pv.scales.buffer offset:pv.scales.offset atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)out_f32          offset:0                atIndex:3];
    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(pv.N >> 5u, pv.K >> 8u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

void QtipMoeEncoder::encode_moe(id enc_id,
                                const QtipMoeLayerView& lv,
                                id x_buf,
                                id expert_ids,
                                id expert_weights,
                                uint32_t M,
                                id out_buf,
                                size_t x_offset,
                                size_t ids_offset,
                                size_t wts_offset,
                                size_t out_offset) const {
    const int rs_g = rate_slot(lv.eff_rate_gate());
    const int rs_u = rate_slot(lv.eff_rate_up());
    const int rs_d = rate_slot(lv.eff_rate_down());
    if (!ready_ || !lv.valid() || rs_g < 0 || rs_u < 0 || rs_d < 0 ||
        pso_m1_gu_[rs_g][rs_u] == nil || M == 0u || M > max_m_) {
        throw std::runtime_error("QtipMoeEncoder::encode_moe: invalid state, layer, or M");
    }
    if (lv.E != E_ || lv.D != D_ || lv.I != I_) {
        throw std::runtime_error("QtipMoeEncoder::encode_moe: layer dimension mismatch");
    }

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto barrier = [&]() {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    };
    auto set_tv = [&](const TensorView& tv, NSUInteger idx) {
        [enc setBuffer:(id<MTLBuffer>)tv.buffer offset:tv.offset atIndex:idx];
    };

    const QtipMoeParams mp{E_, D_, I_, M, top_k_, 0u, lv.seed_gu, lv.seed_dn};

    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m1_gu_[rs_g][rs_u]];
        set_tv(lv.gate.pay,    0);
        set_tv(lv.gate.tail,   1);
        set_tv(lv.gate.scales, 2);
        set_tv(lv.up.pay,      3);
        set_tv(lv.up.tail,     4);
        set_tv(lv.up.scales,   5);
        [enc setBuffer:(id<MTLBuffer>)x_buf      offset:x_offset   atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)expert_ids offset:ids_offset atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)mid_       offset:0          atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(I_ >> 5u, top_k_, 1u)
            threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m1_dn_[rs_d]];
        set_tv(lv.down.pay,    0);
        set_tv(lv.down.tail,   1);
        set_tv(lv.down.scales, 2);
        [enc setBuffer:(id<MTLBuffer>)mid_           offset:0          atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)expert_ids     offset:ids_offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)expert_weights offset:wts_offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)out_buf        offset:out_offset atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(D_ >> 5u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
        return;
    }

    // M in 2..max_m: GPU bucket sort + 3-way Hybrid Indirect Dispatch (cnt<=2 SOA, 3..8 MMA8, 9..16 MMA16)
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bucket_sort_];
    [enc setBuffer:(id<MTLBuffer>)expert_ids     offset:ids_offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)sorted_slots_  offset:0          atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)items_sparse_  offset:0          atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)items_dense_   offset:0          atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)dispatch_args_ offset:0          atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)bucket_counts_ offset:0          atIndex:5];
    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)items_dense16_ offset:0          atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    encode_fwht256(enc_id, x_buf, x_rot_, M, D_, lv.seed_gu, x_offset);
    barrier();

    if (M >= 9u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_gu_dense16_[rs_g][rs_u]];
        set_tv(lv.gate.pay,    0);
        set_tv(lv.gate.tail,   1);
        set_tv(lv.gate.scales, 2);
        set_tv(lv.up.pay,      3);
        set_tv(lv.up.tail,     4);
        set_tv(lv.up.scales,   5);
        [enc setBuffer:(id<MTLBuffer>)x_rot_         offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)items_dense16_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_  offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)mid_           offset:0 atIndex:9];
        [enc setBytes:&mp length:sizeof(mp) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:64u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (M >= 3u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_gu_dense_[rs_g][rs_u]];
        set_tv(lv.gate.pay,    0);
        set_tv(lv.gate.tail,   1);
        set_tv(lv.gate.scales, 2);
        set_tv(lv.up.pay,      3);
        set_tv(lv.up.tail,     4);
        set_tv(lv.up.scales,   5);
        [enc setBuffer:(id<MTLBuffer>)x_rot_        offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)items_dense_  offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)mid_          offset:0 atIndex:9];
        [enc setBytes:&mp length:sizeof(mp) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:16u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_gu_sparse_[rs_g][rs_u]];
    set_tv(lv.gate.pay,    0);
    set_tv(lv.gate.tail,   1);
    set_tv(lv.gate.scales, 2);
    set_tv(lv.up.pay,      3);
    set_tv(lv.up.tail,     4);
    set_tv(lv.up.scales,   5);
    [enc setBuffer:(id<MTLBuffer>)x_rot_        offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)items_sparse_ offset:0 atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)mid_          offset:0 atIndex:9];
    [enc setBytes:&mp length:sizeof(mp) atIndex:10];
    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    barrier();

    encode_fwht256(enc_id, mid_, mid_rot_, M * top_k_, I_, lv.seed_dn);
    barrier();

    if (M >= 9u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_dn_dense16_[rs_d]];
        set_tv(lv.down.pay,    0);
        set_tv(lv.down.tail,   1);
        set_tv(lv.down.scales, 2);
        [enc setBuffer:(id<MTLBuffer>)mid_rot_       offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)items_dense16_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_  offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)slots_out_     offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:80u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (M >= 3u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_dn_dense_[rs_d]];
        set_tv(lv.down.pay,    0);
        set_tv(lv.down.tail,   1);
        set_tv(lv.down.scales, 2);
        [enc setBuffer:(id<MTLBuffer>)mid_rot_      offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)items_dense_  offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)slots_out_    offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:48u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_dn_sparse_[rs_d]];
    set_tv(lv.down.pay,    0);
    set_tv(lv.down.tail,   1);
    set_tv(lv.down.scales, 2);
    [enc setBuffer:(id<MTLBuffer>)mid_rot_      offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)items_sparse_ offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)slots_out_    offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                           indirectBufferOffset:32u
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    barrier();

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_reduce_weighted_];
    [enc setBuffer:(id<MTLBuffer>)slots_out_     offset:0          atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)expert_weights offset:wts_offset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)out_buf        offset:out_offset atIndex:2];
    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(D_ >> 5u, M, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

void QtipMoeEncoder::encode_gu_dn_inject(id enc_id,
                                         const QtipMoeLayerView& lv,
                                         const TensorView& sh_dn_w,
                                         const TensorView& sh_dn_s,
                                         const TensorView& sh_dn_b,
                                         id x_buf,
                                         id expert_ids,
                                         id expert_weights,
                                         id sg_buf,
                                         id mid_buf,
                                         id out_buf,
                                         id h_buf,
                                         id inject_buf,
                                         uint32_t M,
                                         bool inject_hc,
                                         id sh_out_h,
                                         size_t sh_out_offset,
                                         size_t x_offset,
                                         size_t ids_offset,
                                         size_t wts_offset,
                                         size_t sg_offset,
                                         size_t out_offset) const {
    const int rs_g = rate_slot(lv.eff_rate_gate());
    const int rs_u = rate_slot(lv.eff_rate_up());
    const int rs_d = rate_slot(lv.eff_rate_down());
    if (!ready_ || !lv.valid() || rs_g < 0 || rs_u < 0 || rs_d < 0 ||
        pso_m1_gu_[rs_g][rs_u] == nil || M == 0u || M > max_m_) {
        throw std::runtime_error("QtipMoeEncoder::encode_gu_dn_inject: invalid state, layer, or M");
    }
    if (lv.E != E_ || lv.D != D_ || lv.I != I_) {
        throw std::runtime_error("QtipMoeEncoder::encode_gu_dn_inject: layer dimension mismatch");
    }

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto barrier = [&]() {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    };
    auto set_tv = [&](const TensorView& tv, NSUInteger idx) {
        [enc setBuffer:(id<MTLBuffer>)tv.buffer offset:tv.offset atIndex:idx];
    };

    const QtipMoeParams mp{E_, D_, I_, M, top_k_, inject_hc ? HC_ : 0u, lv.seed_gu, lv.seed_dn};

    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m1_gu_[rs_g][rs_u]];
        set_tv(lv.gate.pay,    0);
        set_tv(lv.gate.tail,   1);
        set_tv(lv.gate.scales, 2);
        set_tv(lv.up.pay,      3);
        set_tv(lv.up.tail,     4);
        set_tv(lv.up.scales,   5);
        [enc setBuffer:(id<MTLBuffer>)x_buf      offset:x_offset   atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)expert_ids offset:ids_offset atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)mid_buf    offset:0          atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(I_ >> 5u, top_k_, 1u)
            threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m1_dn_inject_[rs_d]];
        set_tv(lv.down.pay,    0);
        set_tv(lv.down.tail,   1);
        set_tv(lv.down.scales, 2);
        [enc setBuffer:(id<MTLBuffer>)mid_buf                             offset:0          atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)expert_ids                          offset:ids_offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)expert_weights                      offset:wts_offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)out_buf                             offset:out_offset atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        set_tv(sh_dn_w, 8);
        set_tv(sh_dn_s, 9);
        set_tv(sh_dn_b, 10);
        [enc setBuffer:(id<MTLBuffer>)sg_buf                              offset:sg_offset  atIndex:11];
        [enc setBuffer:(id<MTLBuffer>)(h_buf ? h_buf : out_buf)           offset:0          atIndex:12];
        [enc setBuffer:(id<MTLBuffer>)(inject_buf ? inject_buf : out_buf) offset:0          atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(D_ >> 5u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
        return;
    }

    // M in 2..max_m: use internal `mid_` when sh_out_h is precomputed (so caller's mid_buf is untouched!).
    id routed_mid = (sh_out_h != nil) ? mid_ : mid_buf;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bucket_sort_];
    [enc setBuffer:(id<MTLBuffer>)expert_ids     offset:ids_offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)sorted_slots_  offset:0          atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)items_sparse_  offset:0          atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)items_dense_   offset:0          atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)dispatch_args_ offset:0          atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)bucket_counts_ offset:0          atIndex:5];
    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)items_dense16_ offset:0          atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    encode_fwht256(enc_id, x_buf, x_rot_, M, D_, lv.seed_gu, x_offset);
    barrier();

    if (M >= 9u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_gu_dense16_[rs_g][rs_u]];
        set_tv(lv.gate.pay,    0);
        set_tv(lv.gate.tail,   1);
        set_tv(lv.gate.scales, 2);
        set_tv(lv.up.pay,      3);
        set_tv(lv.up.tail,     4);
        set_tv(lv.up.scales,   5);
        [enc setBuffer:(id<MTLBuffer>)x_rot_         offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)items_dense16_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_  offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)routed_mid     offset:0 atIndex:9];
        [enc setBytes:&mp length:sizeof(mp) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:64u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (M >= 3u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_gu_dense_[rs_g][rs_u]];
        set_tv(lv.gate.pay,    0);
        set_tv(lv.gate.tail,   1);
        set_tv(lv.gate.scales, 2);
        set_tv(lv.up.pay,      3);
        set_tv(lv.up.tail,     4);
        set_tv(lv.up.scales,   5);
        [enc setBuffer:(id<MTLBuffer>)x_rot_        offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)items_dense_  offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)routed_mid    offset:0 atIndex:9];
        [enc setBytes:&mp length:sizeof(mp) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:16u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_gu_sparse_[rs_g][rs_u]];
    set_tv(lv.gate.pay,    0);
    set_tv(lv.gate.tail,   1);
    set_tv(lv.gate.scales, 2);
    set_tv(lv.up.pay,      3);
    set_tv(lv.up.tail,     4);
    set_tv(lv.up.scales,   5);
    [enc setBuffer:(id<MTLBuffer>)x_rot_        offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)items_sparse_ offset:0 atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)routed_mid    offset:0 atIndex:9];
    [enc setBytes:&mp length:sizeof(mp) atIndex:10];
    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    barrier();

    encode_fwht256(enc_id, routed_mid, mid_rot_, M * top_k_, I_, lv.seed_dn);
    barrier();

    if (M >= 9u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_dn_dense16_[rs_d]];
        set_tv(lv.down.pay,    0);
        set_tv(lv.down.tail,   1);
        set_tv(lv.down.scales, 2);
        [enc setBuffer:(id<MTLBuffer>)mid_rot_       offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)items_dense16_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_  offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)slots_out_     offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:80u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (M >= 3u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_dn_dense_[rs_d]];
        set_tv(lv.down.pay,    0);
        set_tv(lv.down.tail,   1);
        set_tv(lv.down.scales, 2);
        [enc setBuffer:(id<MTLBuffer>)mid_rot_      offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)items_dense_  offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)slots_out_    offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                               indirectBufferOffset:48u
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_dn_sparse_[rs_d]];
    set_tv(lv.down.pay,    0);
    set_tv(lv.down.tail,   1);
    set_tv(lv.down.scales, 2);
    [enc setBuffer:(id<MTLBuffer>)mid_rot_      offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)items_sparse_ offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)sorted_slots_ offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)slots_out_    offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dispatch_args_
                           indirectBufferOffset:32u
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    barrier();

    if (sh_out_h != nil) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_reduce_sh_buf_];
        [enc setBuffer:(id<MTLBuffer>)slots_out_                          offset:0             atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)expert_weights                      offset:wts_offset    atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)sh_out_h                            offset:sh_out_offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)sg_buf                              offset:sg_offset     atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)out_buf                             offset:out_offset    atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)(h_buf ? h_buf : out_buf)           offset:0             atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)(inject_buf ? inject_buf : out_buf) offset:0             atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(D_ >> 5u, M, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        return;
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_reduce_inject_];
    [enc setBuffer:(id<MTLBuffer>)slots_out_                          offset:0          atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)expert_weights                      offset:wts_offset atIndex:1];
    set_tv(sh_dn_w, 2);
    set_tv(sh_dn_s, 3);
    set_tv(sh_dn_b, 4);
    [enc setBuffer:(id<MTLBuffer>)mid_buf                             offset:0          atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)sg_buf                              offset:sg_offset  atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)out_buf                             offset:out_offset atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)(h_buf ? h_buf : out_buf)           offset:0          atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)(inject_buf ? inject_buf : out_buf) offset:0          atIndex:9];
    [enc setBytes:&mp length:sizeof(mp) atIndex:10];
    if (M <= 8u) {
        [enc dispatchThreadgroups:MTLSizeMake(D_ >> 5u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(D_ >> 5u, M, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
}

void QtipMoeEncoder::encode_add_shared(id enc_id,
                                       id out_buf,
                                       id sh_out_h,
                                       size_t sh_out_offset,
                                       id sg_buf,
                                       uint32_t M) const {
    if (!ready_ || M == 0u) {
        throw std::runtime_error("QtipMoeEncoder::encode_add_shared: invalid state or M");
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const QtipMoeParams mp{E_, D_, I_, M, top_k_, 0u, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_add_shared_];
    [enc setBuffer:(id<MTLBuffer>)out_buf  offset:0             atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)sh_out_h offset:sh_out_offset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)sg_buf   offset:0             atIndex:2];
    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(D_ >> 5u, M, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

} // namespace mi
