#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dflash.hpp"
#include "../core/options.hpp"
#include "attn_exec.hpp"
#include "metal_bind.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "json.hpp"
#include "tile_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <mutex>
#include <pthread.h>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace fs = std::filesystem;

namespace mi {

struct DFlashMmapOwner {
    void* ptr = nullptr;
    size_t mapped_size = 0;
    size_t file_size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;
    std::string path;

    DFlashMmapOwner() = default;
    ~DFlashMmapOwner() {
        if (ptr && ptr != MAP_FAILED && mapped_size > 0) {
            ::munmap(ptr, mapped_size);
        }
    }
    DFlashMmapOwner(const DFlashMmapOwner&) = delete;
    DFlashMmapOwner& operator=(const DFlashMmapOwner&) = delete;
};

namespace {

// No-copy Metal buffer over part of an mmap. Its deallocator block holds the DFlashMmapOwner, so ::munmap
// cannot run while the buffer or an in-flight command buffer still uses the pages.
id<MTLBuffer> make_nocopy_buffer(id<MTLDevice> dev,
                                 const std::shared_ptr<DFlashMmapOwner>& owner,
                                 size_t offset,
                                 size_t length) {
    if (!dev || !owner || !owner->ptr || owner->ptr == MAP_FAILED ||
        offset > owner->mapped_size || length == 0 || length > owner->mapped_size - offset) {
        return nil;
    }
    void* r_ptr = reinterpret_cast<uint8_t*>(owner->ptr) + offset;
    std::shared_ptr<DFlashMmapOwner> keep = owner;
    return [dev newBufferWithBytesNoCopy:r_ptr
                                  length:length
                                 options:MTLResourceStorageModeShared
                             deallocator:^(void*, NSUInteger) {
                                 (void)keep;
                             }];
}

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    ~ThreadJoinGuard() {
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

inline uint16_t load_u16_unaligned(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float load_f32_unaligned(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

#if defined(__aarch64__) || defined(__ARM_NEON)
inline uint16x4_t load_u16x4_unaligned(const uint8_t* p) {
    uint16_t tmp[4];
    std::memcpy(tmp, p, sizeof(tmp));
    return vld1_u16(tmp);
}

inline uint16x8_t load_u16x8_unaligned(const uint8_t* p) {
    uint16_t tmp[8];
    std::memcpy(tmp, p, sizeof(tmp));
    return vld1q_u16(tmp);
}

inline float32x4_t load_f32x4_unaligned(const uint8_t* p) {
    float tmp[4];
    std::memcpy(tmp, p, sizeof(tmp));
    return vld1q_f32(tmp);
}
#endif

// Physical performance-core count, or hardware_concurrency if the sysctl fails. The load-time worker
// pools use it so that they are not sized for efficiency cores.
unsigned detect_pcore_threads() {
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (::sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        return static_cast<unsigned>(pcores);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return std::max<unsigned>(1u, hw ? hw : 8u);
}

struct RawTensorMeta {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t shard_idx = 0;   // index into DFlashEngine::shard_mmaps_
    size_t byte_offset = 0; // offset from shard_mmaps_[shard_idx]->ptr
    size_t nbytes = 0;
};

constexpr float kDFlashMinQ4Scale = 1e-30f;

// Quantizes one BF16 row [K] (K a multiple of 64, src may be unaligned) to MLX Q4_AFFINE_G64:
// w [K/8] u32, s [K/64] bf16, b [K/64] bf16. Scale and bias are rounded to BF16 first and the weights are
// quantized against the rounded values, which are the ones the kernels dequantize with. Non-finite inputs
// become 0. A group whose scale is non-finite or below kDFlashMinQ4Scale gets scale 0 and zero weights.
void quantize_bf16_row_q4_g64(const uint8_t* src_bf16_bytes, uint32_t K,
                              uint32_t* dst_w, uint16_t* dst_s, uint16_t* dst_b) {
    if ((K & 63u) != 0u) return;
    const uint32_t num_groups = K >> 6;
#if defined(__aarch64__)
    const float32x4_t vzero     = vdupq_n_f32(0.0f);
    const float32x4_t vf15      = vdupq_n_f32(15.0f);
    const uint32x4_t  vexp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t  vuzero    = vdupq_n_u32(0u);

    auto pack32_and_store = [](uint32_t* dst4,
                               uint32x4_t u0, uint32x4_t u1, uint32x4_t u2, uint32x4_t u3,
                               uint32x4_t u4, uint32x4_t u5, uint32x4_t u6, uint32x4_t u7) {
        const uint16x8_t h01 = vcombine_u16(vmovn_u32(u0), vmovn_u32(u1));
        const uint16x8_t h23 = vcombine_u16(vmovn_u32(u2), vmovn_u32(u3));
        const uint16x8_t h45 = vcombine_u16(vmovn_u32(u4), vmovn_u32(u5));
        const uint16x8_t h67 = vcombine_u16(vmovn_u32(u6), vmovn_u32(u7));
        const uint8x16_t b0  = vcombine_u8(vmovn_u16(h01), vmovn_u16(h23));
        const uint8x16_t b1  = vcombine_u8(vmovn_u16(h45), vmovn_u16(h67));
        const uint8x16_t ev  = vuzp1q_u8(b0, b1);
        const uint8x16_t od  = vuzp2q_u8(b0, b1);
        vst1q_u8(reinterpret_cast<uint8_t*>(dst4), vsliq_n_u8(ev, od, 4));
    };

    for (uint32_t g = 0; g < num_groups; ++g) {
        const uint8_t* gs = src_bf16_bytes + (static_cast<size_t>(g) << 7);
        float32x4_t v[16];
        {
            const uint16x8_t raw0 = load_u16x8_unaligned(gs);
            v[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw0), 16));
            v[1] = vreinterpretq_f32_u32(vshll_high_n_u16(raw0, 16));
        }
        float32x4_t vmin0 = v[0], vmin1 = v[1];
        float32x4_t vmax0 = v[0], vmax1 = v[1];
        for (int i = 1; i < 8; ++i) {
            const uint16x8_t raw = load_u16x8_unaligned(gs + static_cast<size_t>(i) * 16u);
            v[i * 2 + 0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
            v[i * 2 + 1] = vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16));
            vmin0 = vminq_f32(vmin0, v[i * 2 + 0]);
            vmin1 = vminq_f32(vmin1, v[i * 2 + 1]);
            vmax0 = vmaxq_f32(vmax0, v[i * 2 + 0]);
            vmax1 = vmaxq_f32(vmax1, v[i * 2 + 1]);
        }
        float w_min = vminvq_f32(vminq_f32(vmin0, vmin1));
        float w_max = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if (!std::isfinite(w_min) || !std::isfinite(w_max)) {
            // Rare path: zero the non-finite lanes (NaN, +-Inf), then recompute min and max.
            for (int i = 0; i < 16; ++i) {
                uint32x4_t bits = vreinterpretq_u32_f32(v[i]);
                uint32x4_t is_nonfin = vceqq_u32(vandq_u32(bits, vexp_mask), vexp_mask);
                v[i] = vbslq_f32(is_nonfin, vzero, v[i]);
            }
            vmin0 = v[0]; vmin1 = v[1];
            vmax0 = v[0]; vmax1 = v[1];
            for (int i = 1; i < 8; ++i) {
                vmin0 = vminq_f32(vmin0, v[i * 2 + 0]);
                vmin1 = vminq_f32(vmin1, v[i * 2 + 1]);
                vmax0 = vmaxq_f32(vmax0, v[i * 2 + 0]);
                vmax1 = vmaxq_f32(vmax1, v[i * 2 + 1]);
            }
            w_min = vminvq_f32(vminq_f32(vmin0, vmin1));
            w_max = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            if (!std::isfinite(w_min) || !std::isfinite(w_max)) {
                w_min = 0.0f;
                w_max = 0.0f;
            }
        }
        const float span = w_max - w_min;
        const float raw_scale = std::isfinite(span)
            ? (span * (1.0f / 15.0f))
            : (w_max * (1.0f / 15.0f) - w_min * (1.0f / 15.0f));

        const uint16_t s_bf16 = f32_to_bf16_rne(raw_scale);
        const uint16_t b_bf16 = f32_to_bf16_rne(w_min);
        const float sc = bf16_bits_to_f32(s_bf16);
        const float bi = bf16_bits_to_f32(b_bf16);
        uint32_t* gw = dst_w + (static_cast<size_t>(g) << 3);

        if (!std::isfinite(sc) || sc < kDFlashMinQ4Scale) {
            dst_s[g] = 0u;
            dst_b[g] = std::isfinite(bi) ? b_bf16 : 0u;
            vst1q_u32(gw,     vuzero);
            vst1q_u32(gw + 4, vuzero);
            continue;
        }
        dst_s[g] = s_bf16;
        dst_b[g] = b_bf16;
        const float inv_sc = 1.0f / sc;
        const float32x4_t vbi  = vdupq_n_f32(bi);
        const float32x4_t vinv = vdupq_n_f32(inv_sc);

        if (std::isfinite(span)) {
            for (int half = 0; half < 2; ++half) {
                const int b = half * 8;
                uint32x4_t u0 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 0], vbi), vinv))));
                uint32x4_t u1 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 1], vbi), vinv))));
                uint32x4_t u2 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 2], vbi), vinv))));
                uint32x4_t u3 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 3], vbi), vinv))));
                uint32x4_t u4 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 4], vbi), vinv))));
                uint32x4_t u5 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 5], vbi), vinv))));
                uint32x4_t u6 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 6], vbi), vinv))));
                uint32x4_t u7 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vmulq_f32(vsubq_f32(v[b + 7], vbi), vinv))));
                pack32_and_store(gw + half * 4, u0, u1, u2, u3, u4, u5, u6, u7);
            }
        } else {
            // The span overflowed FP32, so (v - bi) could too: compute v * inv_sc + (-bi * inv_sc) instead.
            const float32x4_t vneg_bi_inv = vdupq_n_f32(-bi * inv_sc);
            for (int half = 0; half < 2; ++half) {
                const int b = half * 8;
                uint32x4_t u0 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 0], vinv))));
                uint32x4_t u1 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 1], vinv))));
                uint32x4_t u2 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 2], vinv))));
                uint32x4_t u3 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 3], vinv))));
                uint32x4_t u4 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 4], vinv))));
                uint32x4_t u5 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 5], vinv))));
                uint32x4_t u6 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 6], vinv))));
                uint32x4_t u7 = vcvtnq_u32_f32(vmaxq_f32(vzero, vminq_f32(vf15, vfmaq_f32(vneg_bi_inv, v[b + 7], vinv))));
                pack32_and_store(gw + half * 4, u0, u1, u2, u3, u4, u5, u6, u7);
            }
        }
    }
#else
    for (uint32_t g = 0; g < num_groups; ++g) {
        const uint8_t* gs = src_bf16_bytes + (static_cast<size_t>(g) << 7);
        float vals[64];
        float w_min = std::numeric_limits<float>::infinity();
        float w_max = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 64; ++i) {
            float x = bf16_bits_to_f32(load_u16_unaligned(gs + static_cast<size_t>(i) * 2u));
            if (!std::isfinite(x)) x = 0.0f;
            vals[i] = x;
            if (x < w_min) w_min = x;
            if (x > w_max) w_max = x;
        }
        const float span = w_max - w_min;
        const float raw_scale = std::isfinite(span)
            ? (span * (1.0f / 15.0f))
            : (w_max * (1.0f / 15.0f) - w_min * (1.0f / 15.0f));
        const uint16_t s_bf16 = f32_to_bf16_rne(raw_scale);
        const uint16_t b_bf16 = f32_to_bf16_rne(w_min);
        const float sc = bf16_bits_to_f32(s_bf16);
        const float bi = bf16_bits_to_f32(b_bf16);
        uint32_t* gw = dst_w + (static_cast<size_t>(g) << 3);
        if (!std::isfinite(sc) || sc < kDFlashMinQ4Scale) {
            dst_s[g] = 0u;
            dst_b[g] = std::isfinite(bi) ? b_bf16 : 0u;
            for (int wi = 0; wi < 8; ++wi) gw[wi] = 0u;
            continue;
        }
        dst_s[g] = s_bf16;
        dst_b[g] = b_bf16;
        const float inv_sc = 1.0f / sc;
        const bool fin_span = std::isfinite(span);
        const float neg_bi_inv = -bi * inv_sc;
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t word = 0u;
            for (int ni = 0; ni < 8; ++ni) {
                const float x = vals[wi * 8 + ni];
                float qf = fin_span ? ((x - bi) * inv_sc) : (x * inv_sc + neg_bi_inv);
                if (!std::isfinite(qf)) qf = 0.0f;
                qf = std::clamp(qf, 0.0f, 15.0f);
                uint32_t q = static_cast<uint32_t>(std::nearbyint(qf));
                word |= (q & 0xFu) << (ni * 4);
            }
            gw[wi] = word;
        }
    }
#endif
}

// Row quantization for any source dtype: BF16 goes to quantize_bf16_row_q4_g64, F16 and F32 take a scalar path.
void quantize_generic_row_q4_g64(const uint8_t* src_row, DType dtype, uint32_t K,
                                 uint32_t* dst_w, uint16_t* dst_s, uint16_t* dst_b) {
    if (dtype == DType::BF16) {
        quantize_bf16_row_q4_g64(src_row, K, dst_w, dst_s, dst_b);
        return;
    }
    if ((K & 63u) != 0u) return;
    const uint32_t num_groups = K >> 6;
    float vals[64];
    for (uint32_t g = 0; g < num_groups; ++g) {
        const size_t base = static_cast<size_t>(g) << 6;
        float w_min = std::numeric_limits<float>::infinity();
        float w_max = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 64; ++i) {
            float x = 0.0f;
            if (dtype == DType::F16) {
                x = f16_bits_to_f32(load_u16_unaligned(src_row + (base + i) * 2u));
            } else {
                x = load_f32_unaligned(src_row + (base + i) * 4u);
            }
            if (!std::isfinite(x)) x = 0.0f;
            vals[i] = x;
            if (x < w_min) w_min = x;
            if (x > w_max) w_max = x;
        }
        const float span = w_max - w_min;
        const float raw_scale = std::isfinite(span)
            ? (span * (1.0f / 15.0f))
            : (w_max * (1.0f / 15.0f) - w_min * (1.0f / 15.0f));
        const uint16_t s_bf16 = f32_to_bf16_rne(raw_scale);
        const uint16_t b_bf16 = f32_to_bf16_rne(w_min);
        const float sc = bf16_bits_to_f32(s_bf16);
        const float bi = bf16_bits_to_f32(b_bf16);
        uint32_t* gw = dst_w + (static_cast<size_t>(g) << 3);
        if (!std::isfinite(sc) || sc < kDFlashMinQ4Scale) {
            dst_s[g] = 0u;
            dst_b[g] = std::isfinite(bi) ? b_bf16 : 0u;
            for (int wi = 0; wi < 8; ++wi) gw[wi] = 0u;
            continue;
        }
        dst_s[g] = s_bf16;
        dst_b[g] = b_bf16;
        const float inv_sc = 1.0f / sc;
        const bool fin_span = std::isfinite(span);
        const float neg_bi_inv = -bi * inv_sc;
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t word = 0u;
            for (int ni = 0; ni < 8; ++ni) {
                const float x = vals[wi * 8 + ni];
                float qf = fin_span ? ((x - bi) * inv_sc) : (x * inv_sc + neg_bi_inv);
                if (!std::isfinite(qf)) qf = 0.0f;
                qf = std::clamp(qf, 0.0f, 15.0f);
                uint32_t q = static_cast<uint32_t>(std::nearbyint(qf));
                word |= (q & 0xFu) << (ni * 4);
            }
            gw[wi] = word;
        }
    }
}

void convert_tensor_to_f16(const uint8_t* src, DType dtype, size_t numel, uint16_t* dst_f16) {
    if (dtype == DType::F16) {
        std::memcpy(dst_f16, src, numel * sizeof(uint16_t));
        return;
    }
    if (dtype == DType::BF16) {
        size_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
        __fp16* d = reinterpret_cast<__fp16*>(dst_f16);
        for (; i + 4 <= numel; i += 4) {
            float32x4_t fv = vreinterpretq_f32_u32(vshll_n_u16(load_u16x4_unaligned(src + i * 2u), 16));
            vst1_f16(d + i, vcvt_f16_f32(fv));
        }
#endif
        for (; i < numel; ++i) {
            dst_f16[i] = f32_to_f16_bits(bf16_bits_to_f32(load_u16_unaligned(src + i * 2u)));
        }
        return;
    }
    if (dtype == DType::F32) {
        size_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
        __fp16* d = reinterpret_cast<__fp16*>(dst_f16);
        for (; i + 4 <= numel; i += 4) {
            vst1_f16(d + i, vcvt_f16_f32(load_f32x4_unaligned(src + i * 4u)));
        }
#endif
        for (; i < numel; ++i) {
            dst_f16[i] = f32_to_f16_bits(load_f32_unaligned(src + i * 4u));
        }
        return;
    }
    throw std::runtime_error("DFlash: unsupported source dtype for FP16 conversion");
}

inline float splitmix64_next_f32(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * 0x1.0p-24f;
}

// Computes v_buf[0..R-1] = pred_cb[pred_u, r] * sel_h[pos, r] and scores each valid candidate k in row_cands[0..K-1].
// Writes scores[k] = unary + dot(v_buf, succ_cb[cand_id]) (or -inf for invalid ids / non-finite logits).
static void score_bigram_candidates(
    const uint8_t* pred_cb_bytes,
    const uint8_t* succ_cb_bytes,
    uint32_t pred_u,
    int pos,
    int K,
    int R,
    uint32_t V,
    const LogitCand* row_cands,
    const uint16_t* sel_h_f16,
    float* v_buf,
    float* scores
) {
    const size_t row_bytes = static_cast<size_t>(R) * sizeof(uint16_t);
    const uint8_t* pred_row = pred_cb_bytes + static_cast<size_t>(pred_u) * row_bytes;

    // 1. v[r] = pred_cb[pred, r] * sel_h[pos, r]
    int r = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const __fp16* sh = reinterpret_cast<const __fp16*>(sel_h_f16 + static_cast<size_t>(pos) * static_cast<size_t>(R));
    for (; r + 8 <= R; r += 8) {
        float32x4_t p0 = vreinterpretq_f32_u32(vshll_n_u16(load_u16x4_unaligned(pred_row + static_cast<size_t>(r + 0) * 2u), 16));
        float32x4_t p1 = vreinterpretq_f32_u32(vshll_n_u16(load_u16x4_unaligned(pred_row + static_cast<size_t>(r + 4) * 2u), 16));
        float32x4_t h0 = vcvt_f32_f16(vld1_f16(sh + r + 0));
        float32x4_t h1 = vcvt_f32_f16(vld1_f16(sh + r + 4));
        vst1q_f32(v_buf + r + 0, vmulq_f32(p0, h0));
        vst1q_f32(v_buf + r + 4, vmulq_f32(p1, h1));
    }
#endif
    for (; r < R; ++r) {
        const float sh_val = f16_bits_to_f32(sel_h_f16[static_cast<size_t>(pos) * static_cast<size_t>(R) + r]);
        v_buf[r] = bf16_bits_to_f32(load_u16_unaligned(pred_row + static_cast<size_t>(r) * 2u)) * sh_val;
    }

    // 2. score[k] = unary[pos][k] + dot(v, succ_cb[cand[pos][k]])
    //    A candidate with id >= V (such as the 0xFFFFFFFFu sentinel) or a non-finite logit scores -inf.
    for (int k = 0; k < K; ++k) {
        const uint32_t raw_id = row_cands[k].id;
        if (raw_id >= V || !std::isfinite(row_cands[k].val)) {
            scores[k] = -std::numeric_limits<float>::infinity();
            continue;
        }
        const uint8_t* succ_row = succ_cb_bytes + static_cast<size_t>(raw_id) * row_bytes;
        if (k + 1 < K && row_cands[k + 1].id < V) {
            const uint32_t next_cid = row_cands[k + 1].id;
            const char* pf = reinterpret_cast<const char*>(succ_cb_bytes + static_cast<size_t>(next_cid) * row_bytes);
            for (size_t off = 0; off < row_bytes; off += 128u) {
                __builtin_prefetch(pf + off, 0, 1);
            }
        }
        float dot = 0.0f;
        int j = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        for (; j + 16 <= R; j += 16) {
            float32x4_t s0 = vreinterpretq_f32_u32(vshll_n_u16(load_u16x4_unaligned(succ_row + static_cast<size_t>(j + 0) * 2u), 16));
            float32x4_t s1 = vreinterpretq_f32_u32(vshll_n_u16(load_u16x4_unaligned(succ_row + static_cast<size_t>(j + 4) * 2u), 16));
            float32x4_t s2 = vreinterpretq_f32_u32(vshll_n_u16(load_u16x4_unaligned(succ_row + static_cast<size_t>(j + 8) * 2u), 16));
            float32x4_t s3 = vreinterpretq_f32_u32(vshll_n_u16(load_u16x4_unaligned(succ_row + static_cast<size_t>(j + 12) * 2u), 16));
            acc0 = vfmaq_f32(acc0, vld1q_f32(v_buf + j + 0),  s0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(v_buf + j + 4),  s1);
            acc2 = vfmaq_f32(acc2, vld1q_f32(v_buf + j + 8),  s2);
            acc3 = vfmaq_f32(acc3, vld1q_f32(v_buf + j + 12), s3);
        }
        dot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
        for (; j < R; ++j) {
            dot += v_buf[j] * bf16_bits_to_f32(load_u16_unaligned(succ_row + static_cast<size_t>(j) * 2u));
        }
        scores[k] = row_cands[k].val + dot;
    }
}

// CandidateSelector on the CPU, greedy or sampled.
void run_candidate_selector(
    const DFlashConfig& cfg,
    const uint8_t* pred_cb_bytes,
    const uint8_t* succ_cb_bytes,
    int anchor_token,
    const LogitCand* topk_cands,
    const uint16_t* sel_h_f16,
    bool sampled,
    float temperature,
    uint64_t seed,
    int* out_draft_ids,
    DraftDist* out_draft_dists,
    int top_k = 0,
    float top_p = 1.0f,
    float repeat_penalty = 1.0f,
    float presence_penalty = 0.0f,
    const uint32_t* seen_bitset = nullptr,
    size_t seen_bitset_bits = 0,
    int cand_k = 0,
    int max_pos = 0
) {
    const int full_pos = cfg.block_size - 1;
    const int n_pos = (max_pos > 0) ? std::min(max_pos, full_pos) : full_pos;
    const int K = (cand_k > 0) ? cand_k : cfg.selector_top_k;
    const int R = cfg.selector_rank;
    const uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
    if (n_pos <= 0 || K <= 0 || R <= 0 || !pred_cb_bytes || !succ_cb_bytes ||
        !topk_cands || !out_draft_ids || !sel_h_f16) return;

    alignas(16) float v_stack[512];
    std::vector<float> v_heap;
    float* v_buf = v_stack;
    if (R > 512) {
        v_heap.resize(static_cast<size_t>(R));
        v_buf = v_heap.data();
    }

    float scores[256];
    float probs[256];
    int order[256];
    const int K_clamped = std::min(K, 256);

    const float rp = (std::isfinite(repeat_penalty) && repeat_penalty > 0.0f) ? repeat_penalty : 1.0f;
    const float pp = std::isfinite(presence_penalty) ? presence_penalty : 0.0f;
    const bool has_pen = (pp != 0.0f || rp != 1.0f);
    uint64_t rng_state = seed;

    int pred = anchor_token;
    for (int p = 0; p < n_pos; ++p) {
        const uint32_t pred_u = (pred >= 0 && static_cast<uint32_t>(pred) < V)
            ? static_cast<uint32_t>(pred) : 0u;
        const LogitCand* row_cands = topk_cands + static_cast<size_t>(p) * static_cast<size_t>(K);
        score_bigram_candidates(pred_cb_bytes, succ_cb_bytes, pred_u, p, K_clamped, R, V,
                                row_cands, sel_h_f16, v_buf, scores);
        if (has_pen) {
            for (int k = 0; k < K_clamped; ++k) {
                const uint32_t raw_id = row_cands[k].id;
                if (raw_id >= V || !std::isfinite(scores[k])) continue;
                bool is_seen = (seen_bitset != nullptr && raw_id < seen_bitset_bits &&
                                ((seen_bitset[raw_id >> 5u] >> (raw_id & 31u)) & 1u) != 0u) ||
                               (anchor_token >= 0 && raw_id == static_cast<uint32_t>(anchor_token));
                for (int prev = 0; !is_seen && prev < p; ++prev) {
                    if (out_draft_ids[prev] >= 0 && raw_id == static_cast<uint32_t>(out_draft_ids[prev])) {
                        is_seen = true;
                    }
                }
                if (is_seen) {
                    float sc = scores[k];
                    if (pp != 0.0f) sc -= pp;
                    if (rp != 1.0f) sc = (sc > 0.0f) ? (sc / rp) : (sc * rp);
                    scores[k] = sc;
                }
            }
        }

        // 3. Pick the best candidate or sample one, skipping invalid ids and non-finite scores, and fill DraftDist.
        int n_valid = 0;
        int best = -1;
        float max_s = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < K_clamped; ++k) {
            if (row_cands[k].id >= V) continue;
            float sc = scores[k];
            if (!std::isfinite(sc)) continue;
            order[n_valid++] = k;
            if (best < 0 || sc > max_s || (sc == max_s && row_cands[k].id < row_cands[best].id)) {
                max_s = sc;
                best = k;
            }
        }

        if (n_valid == 0) {
            // No valid candidate in this row: emit token 0 rather than -1.
            pred = 0;
            out_draft_ids[p] = 0;
            if (out_draft_dists != nullptr) {
                DraftDist& dd = out_draft_dists[p];
                dd.count = 1u;
                dd.sampled_id = 0u;
                dd.sampled_q = 1.0f;
                dd.q_top1 = 1.0f;
                dd.alt_id[0] = 0u;
                dd.alt_id[1] = 0u;
                dd.alt_id[2] = 0u;
                dd.alt_count = 0u;
                dd.cands[0] = LogitCand{1.0f, 0u};
            }
            continue;
        }

        if (!sampled || !std::isfinite(temperature) || temperature <= 0.0f) {
            const uint32_t chosen_id = row_cands[best].id;
            pred = static_cast<int>(chosen_id);
            out_draft_ids[p] = pred;
            if (out_draft_dists != nullptr) {
                float sum_ex = 0.0f;
                for (int i = 0; i < n_valid; ++i) {
                    float ex = std::exp(scores[order[i]] - max_s);
                    if (!std::isfinite(ex)) ex = 0.0f;
                    sum_ex += ex;
                }
                const float q1 = (sum_ex > 0.0f && std::isfinite(sum_ex)) ? (1.0f / sum_ex) : 1.0f;
                DraftDist& dd = out_draft_dists[p];
                dd.count = 1u;
                dd.sampled_id = chosen_id;
                dd.sampled_q = 1.0f;
                dd.q_top1 = q1;
                dd.alt_id[0] = 0u;
                dd.alt_id[1] = 0u;
                dd.alt_id[2] = 0u;
                dd.alt_count = 0u;
                dd.cands[0] = LogitCand{1.0f, chosen_id};
            }
        } else {
            // Sort the valid candidates by score, descending. Ties go to the smaller token ID.
            std::sort(order, order + n_valid, [&](int a, int b) {
                if (scores[a] != scores[b]) return scores[a] > scores[b];
                return row_cands[a].id < row_cands[b].id;
            });

            // Truncate the proposal q(x) to top_k. Speculative rejection sampling is correct for any q it is given.
            int keep = (top_k > 0 && top_k < n_valid) ? top_k : n_valid;

            // The proposal is sharpened to 0.85 x temperature, which puts less probability on the tail.
            const float eff_temp = std::max(temperature * 0.85f, 1e-4f);
            const float inv_t = 1.0f / eff_temp;
            const float top_s = scores[order[0]];
            float sum_q = 0.0f;
            for (int i = 0; i < keep; ++i) {
                float w = std::exp((scores[order[i]] - top_s) * inv_t);
                if (!std::isfinite(w)) w = 0.0f;
                probs[i] = w;
                sum_q += w;
            }
            if (!(sum_q > 0.0f) || !std::isfinite(sum_q)) {
                probs[0] = 1.0f;
                keep = 1;
            } else {
                const float inv_sum = 1.0f / sum_q;
                for (int i = 0; i < keep; ++i) probs[i] *= inv_sum;

                // top_p nucleus truncation, then renormalize. top_p == 0 keeps only the top candidate.
                if (top_p >= 0.0f && top_p < 1.0f && keep > 1) {
                    float cum = 0.0f;
                    int keep_p = keep;
                    for (int i = 0; i < keep; ++i) {
                        cum += probs[i];
                        if (cum >= top_p) {
                            keep_p = i + 1;
                            break;
                        }
                    }
                    keep = std::max(1, keep_p);
                    float renorm = 0.0f;
                    for (int i = 0; i < keep; ++i) renorm += probs[i];
                    if (!(renorm > 0.0f) || !std::isfinite(renorm)) {
                        probs[0] = 1.0f;
                        keep = 1;
                    } else {
                        const float inv_r = 1.0f / renorm;
                        for (int i = 0; i < keep; ++i) probs[i] *= inv_r;
                    }
                }
            }

            const float u = splitmix64_next_f32(rng_state);
            float acc = 0.0f;
            int last_pos = 0;
            int chosen_i = -1;
            for (int i = 0; i < keep; ++i) {
                if (probs[i] > 0.0f) last_pos = i;
                acc += probs[i];
                if (u <= acc && probs[i] > 0.0f) {
                    chosen_i = i;
                    break;
                }
            }
            if (chosen_i < 0) chosen_i = last_pos;
            const uint32_t chosen_id = row_cands[order[chosen_i]].id;
            pred = static_cast<int>(chosen_id);
            out_draft_ids[p] = pred;

            if (out_draft_dists != nullptr) {
                DraftDist& dd = out_draft_dists[p];
                dd.count = static_cast<uint32_t>(keep);
                dd.sampled_id = chosen_id;
                dd.sampled_q = probs[chosen_i];
                dd.q_top1 = probs[0];
                dd.alt_id[0] = 0u;
                dd.alt_id[1] = 0u;
                dd.alt_id[2] = 0u;
                dd.alt_count = 0u;
                for (int i = 0; i < keep; ++i) {
                    dd.cands[i].val = probs[i];
                    dd.cands[i].id = row_cands[order[i]].id;
                }
            }
        }
    }
}

uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

// 64-bit mixing hash of one chunk, taken 8 bytes at a time.
inline uint64_t hash_chunk_u64(const uint8_t* data, size_t nbytes, uint64_t seed) {
    uint64_t h = seed ^ 0x9E3779B97F4A7C15ull;
    const size_t n8 = nbytes >> 3;
    for (size_t i = 0; i < n8; ++i) {
        uint64_t w = 0;
        std::memcpy(&w, data + (i << 3), sizeof(w));
        h ^= w;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= (h >> 31);
    }
    const size_t rem = nbytes & 7u;
    if (rem > 0) {
        uint64_t tail = 0;
        std::memcpy(&tail, data + (n8 << 3), rem);
        h ^= tail;
        h *= 0x94D049BB133111EBull;
    }
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= (h >> 27);
    h *= 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

// 64-bit integrity checksum of the Q4 arena, computed in parallel.
uint64_t compute_arena_payload_hash(const uint8_t* data, size_t nbytes, unsigned n_thr) {
    if (!data || nbytes == 0) return 14695981039346656037ull;
    constexpr size_t CHUNK_BYTES = 1ull << 20; // fixed 1 MiB chunks, so the result does not depend on n_thr
    const size_t n_chunks = (nbytes + CHUNK_BYTES - 1u) / CHUNK_BYTES;
    std::vector<uint64_t> chunk_hashes(n_chunks, 0ull);
    const unsigned use_thr = static_cast<unsigned>(std::min<size_t>(std::max<unsigned>(1u, n_thr), n_chunks));
    if (use_thr <= 1u) {
        for (size_t ci = 0; ci < n_chunks; ++ci) {
            const size_t off = ci * CHUNK_BYTES;
            const size_t len = std::min(CHUNK_BYTES, nbytes - off);
            chunk_hashes[ci] = hash_chunk_u64(data + off, len, static_cast<uint64_t>(ci));
        }
    } else {
        std::atomic<size_t> next_chunk{0};
        std::vector<std::thread> workers;
        workers.reserve(use_thr);
        ThreadJoinGuard join_guard{workers};
        for (unsigned ti = 0; ti < use_thr; ++ti) {
            workers.emplace_back([&]() {
                while (true) {
                    const size_t ci = next_chunk.fetch_add(1u, std::memory_order_relaxed);
                    if (ci >= n_chunks) break;
                    const size_t off = ci * CHUNK_BYTES;
                    const size_t len = std::min(CHUNK_BYTES, nbytes - off);
                    chunk_hashes[ci] = hash_chunk_u64(data + off, len, static_cast<uint64_t>(ci));
                }
            });
        }
    }
    uint64_t combined = 14695981039346656037ull;
    combined = fnv1a_update(combined, &nbytes, sizeof(nbytes));
    combined = fnv1a_update(combined, chunk_hashes.data(), chunk_hashes.size() * sizeof(uint64_t));
    return combined;
}

constexpr size_t kDFlashQ4CacheHeaderBytes = 256u;
constexpr uint32_t kDFlashQ4CacheVersion = 2u;

struct DFlashQ4CacheHeader {
    char     magic[8];          // "MIDFQ4\0\1"
    uint32_t version;           // kDFlashQ4CacheVersion (2)
    uint32_t header_bytes;      // kDFlashQ4CacheHeaderBytes (256)
    uint64_t fingerprint;       // DFlashEngine::fingerprint_
    uint64_t source_file_size;  // sum of source safetensors shard st.st_size
    int64_t  source_mtime_sec;  // first shard st.st_mtimespec.tv_sec
    int64_t  source_mtime_nsec; // first shard st.st_mtimespec.tv_nsec
    uint64_t arena_bytes;       // q4_cursor: payload bytes after the header
    uint32_t num_q4_jobs;       // number of Q4 weight tensors
    uint32_t flags;             // must be 0
    uint64_t layout_hash;       // FNV-1a over all Q4Job descriptors (dims, offsets, sizes, shard/src offset/dtype)
    uint64_t payload_hash;      // compute_arena_payload_hash over [256 .. 256 + arena_bytes)
    uint64_t source_meta_hash;  // FNV-1a over all source shards' (idx, size, mtime_sec, mtime_nsec)
    uint8_t  reserved[kDFlashQ4CacheHeaderBytes - 88u];
};
static_assert(sizeof(DFlashQ4CacheHeader) == kDFlashQ4CacheHeaderBytes,
              "DFlashQ4CacheHeader must be 256 bytes");

std::string dflash_q4_cache_dir() {
    if (auto env_dir = options::get_string(options::OptionId::DflashCacheDir)) return *env_dir;
    if (auto home = options::get_string(options::OptionId::Home)) return *home + "/.cache/mometal/dflash";
    if (auto tmpdir = options::get_string(options::OptionId::TmpDir)) {
        std::string t = *tmpdir;
        while (t.size() > 1 && t.back() == '/') t.pop_back();
        return t + "/mometal-dflash";
    }
    const uid_t my_uid = ::geteuid();
    std::string fallback = "/tmp/mometal-" + std::to_string(static_cast<unsigned long>(my_uid)) + "-dflash";
    ::mkdir(fallback.c_str(), 0700);
    struct stat dst{};
    if (::lstat(fallback.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != my_uid) {
        return "";
    }
    return fallback;
}

std::string dflash_q4_cache_path(const std::string& cache_dir, uint64_t fp) {
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx.q4bin", static_cast<unsigned long long>(fp));
    return cache_dir + "/" + hex;
}

bool validate_q4_cache_header(const DFlashQ4CacheHeader& h,
                              uint64_t exp_fp, uint64_t exp_src_sz,
                              int64_t exp_mt_sec, int64_t exp_mt_nsec,
                              uint64_t exp_arena_bytes, uint32_t exp_n_jobs,
                              uint64_t exp_layout_hash, uint64_t exp_source_meta_hash) {
    static constexpr char kMagic[8] = {'M', 'I', 'D', 'F', 'Q', '4', '\0', '\1'};
    return std::memcmp(h.magic, kMagic, 8) == 0 &&
           h.version == kDFlashQ4CacheVersion &&
           h.header_bytes == static_cast<uint32_t>(kDFlashQ4CacheHeaderBytes) &&
           h.fingerprint == exp_fp &&
           h.source_file_size == exp_src_sz &&
           h.source_mtime_sec == exp_mt_sec &&
           h.source_mtime_nsec == exp_mt_nsec &&
           h.arena_bytes == exp_arena_bytes &&
           h.num_q4_jobs == exp_n_jobs &&
           h.flags == 0u &&
           h.layout_hash == exp_layout_hash &&
           h.source_meta_hash == exp_source_meta_hash;
}

std::mutex& pso_topk_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<const void*, uint32_t>& pso_topk_registry() {
    static std::unordered_map<const void*, uint32_t> reg;
    return reg;
}

void register_pso_topk(id pso, uint32_t top_k) {
    if (!pso) return;
    std::lock_guard<std::mutex> lk(pso_topk_mutex());
    pso_topk_registry()[(__bridge const void*)pso] = top_k;
}

uint32_t lookup_pso_topk(id pso) {
    if (!pso) return 0u;
    std::lock_guard<std::mutex> lk(pso_topk_mutex());
    auto it = pso_topk_registry().find((__bridge const void*)pso);
    return (it != pso_topk_registry().end()) ? it->second : 0u;
}

} // namespace

DFlashEngine::DFlashEngine(MetalContext& ctx, const std::string& dflash_dir) {
    auto t0 = std::chrono::steady_clock::now();

    try {
        // 1. Parse and validate config.json. Model fields may sit under text_config; dflash_config is optional.
        std::string cfg_path = dflash_dir + "/config.json";
        if (!fs::is_regular_file(cfg_path)) {
            throw std::runtime_error("DFlash config.json not found in: " + dflash_dir);
        }
        Json cfg = parse_json(read_file_to_string(cfg_path));
        if (!cfg.is_object()) {
            throw std::runtime_error("Invalid DFlash config.json (expected JSON object): " + cfg_path);
        }
        const Json& mc = (cfg.contains("text_config") && cfg["text_config"].is_object())
            ? cfg["text_config"] : cfg;
        const Json* dc_ptr = (cfg.contains("dflash_config") && cfg["dflash_config"].is_object())
            ? &cfg["dflash_config"]
            : ((mc.contains("dflash_config") && mc["dflash_config"].is_object()) ? &mc["dflash_config"] : nullptr);

        auto checked_int = [&](const Json& v, const char* key) -> int {
            const int64_t val = v.as_int();
            if (val < static_cast<int64_t>(INT_MIN) || val > static_cast<int64_t>(INT_MAX)) {
                throw std::runtime_error(std::string("DFlash config integer out of range for '") + key + "' in: " + cfg_path);
            }
            return static_cast<int>(val);
        };
        auto read_model_int = [&](const char* key, int def) -> int {
            if (mc.contains(key) && mc[key].is_number()) return checked_int(mc[key], key);
            if (cfg.contains(key) && cfg[key].is_number()) return checked_int(cfg[key], key);
            return def;
        };
        auto read_dflash_int = [&](const char* key, int def) -> int {
            if (dc_ptr && dc_ptr->contains(key) && (*dc_ptr)[key].is_number()) return checked_int((*dc_ptr)[key], key);
            if (mc.contains(key) && mc[key].is_number()) return checked_int(mc[key], key);
            if (cfg.contains(key) && cfg[key].is_number()) return checked_int(cfg[key], key);
            return def;
        };
        auto read_model_double = [&](const char* key, double def) -> double {
            if (mc.contains(key) && mc[key].is_number()) return mc[key].as_double(def);
            if (cfg.contains(key) && cfg[key].is_number()) return cfg[key].as_double(def);
            return def;
        };

        cfg_.num_layers        = read_model_int("num_hidden_layers", 5);
        cfg_.hidden_size       = read_model_int("hidden_size", 5120);
        cfg_.intermediate_size = read_model_int("intermediate_size", 17408);
        cfg_.num_heads         = read_model_int("num_attention_heads", 32);
        cfg_.num_kv_heads      = read_model_int("num_key_value_heads", 8);
        cfg_.head_dim          = read_model_int("head_dim", 128);
        cfg_.vocab_size        = read_model_int("vocab_size", 248320);
        cfg_.sliding_window    = read_dflash_int("sliding_window", 2048);
        cfg_.rms_eps           = static_cast<float>(read_model_double("rms_norm_eps", 1e-6));
        if (mc.contains("rope_parameters") && mc["rope_parameters"].is_object() &&
            mc["rope_parameters"].contains("rope_theta") && mc["rope_parameters"]["rope_theta"].is_number()) {
            cfg_.rope_theta = static_cast<float>(mc["rope_parameters"]["rope_theta"].as_double(10000000.0));
        } else if (cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object() &&
                   cfg["rope_parameters"].contains("rope_theta") && cfg["rope_parameters"]["rope_theta"].is_number()) {
            cfg_.rope_theta = static_cast<float>(cfg["rope_parameters"]["rope_theta"].as_double(10000000.0));
        } else {
            cfg_.rope_theta = static_cast<float>(read_model_double("rope_theta", 10000000.0));
        }

        cfg_.block_size       = read_dflash_int("block_size", 8);
        cfg_.mask_token_id    = read_dflash_int("mask_token_id", 248070);
        cfg_.conv_group_size  = read_dflash_int("conv_group_size", 16);
        cfg_.conv_kernel_size = read_dflash_int("conv_kernel_size", 2);
        cfg_.selector_rank    = read_dflash_int("selector_rank", 256);
        cfg_.selector_top_k   = read_dflash_int("selector_top_k", 16);
        if (dc_ptr && dc_ptr->contains("is_causal") && (*dc_ptr)["is_causal"].is_bool())
            cfg_.is_causal = (*dc_ptr)["is_causal"].as_bool(false);
        else if (mc.contains("is_causal") && mc["is_causal"].is_bool())
            cfg_.is_causal = mc["is_causal"].as_bool(false);
        else if (cfg.contains("is_causal") && cfg["is_causal"].is_bool())
            cfg_.is_causal = cfg["is_causal"].as_bool(false);
        else
            cfg_.is_causal = false;
        cfg_.target_layer_ids.clear();
        const Json* tids_arr = nullptr;
        if (dc_ptr && dc_ptr->contains("target_layer_ids") && (*dc_ptr)["target_layer_ids"].is_array()) {
            tids_arr = &(*dc_ptr)["target_layer_ids"];
        } else if (mc.contains("target_layer_ids") && mc["target_layer_ids"].is_array()) {
            tids_arr = &mc["target_layer_ids"];
        } else if (cfg.contains("target_layer_ids") && cfg["target_layer_ids"].is_array()) {
            tids_arr = &cfg["target_layer_ids"];
        }
        if (tids_arr) {
            for (const auto& v : tids_arr->as_array()) {
                if (!v.is_int()) {
                    throw std::runtime_error("Non-integer DFlash target_layer_id in: " + cfg_path);
                }
                const int64_t tid64 = v.as_int();
                if (tid64 < 0 || tid64 > 4096) {
                    throw std::runtime_error("Invalid DFlash target_layer_id in: " + cfg_path);
                }
                cfg_.target_layer_ids.push_back(static_cast<int>(tid64));
            }
        }
        if (cfg_.target_layer_ids.empty()) {
            cfg_.target_layer_ids = {5, 19, 33, 47, 61};
        }

        constexpr int kMaxDFlashSlidingWindow = 32768;
        if (cfg_.num_layers <= 0 || cfg_.num_layers > 256 ||
            cfg_.hidden_size <= 0 || (cfg_.hidden_size % 64) != 0 ||
            cfg_.intermediate_size <= 0 || (cfg_.intermediate_size % 64) != 0 ||
            cfg_.num_heads <= 0 || cfg_.num_kv_heads <= 0 || (cfg_.num_heads % cfg_.num_kv_heads) != 0 ||
            cfg_.head_dim <= 0 || (cfg_.head_dim % 2) != 0 ||
            cfg_.vocab_size <= 0 ||
            cfg_.mask_token_id < 0 || cfg_.mask_token_id >= cfg_.vocab_size ||
            cfg_.sliding_window <= 0 || cfg_.sliding_window > kMaxDFlashSlidingWindow ||
            !std::isfinite(cfg_.rope_theta) || cfg_.rope_theta <= 0.0f ||
            !std::isfinite(cfg_.rms_eps) || cfg_.rms_eps < 0.0f ||
            cfg_.block_size < 2 || cfg_.block_size > 8 ||
            cfg_.conv_group_size <= 0 || cfg_.conv_kernel_size <= 0 ||
            cfg_.selector_rank <= 0 || cfg_.selector_rank > 4096 ||
            cfg_.selector_top_k <= 0 || cfg_.selector_top_k > 256 ||
            (cfg_.hidden_size % cfg_.conv_group_size) != 0) {
            throw std::runtime_error("Invalid DFlash config dimensions/parameters in: " + cfg_path);
        }

        const uint64_t exp_h       = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t exp_inter   = static_cast<uint64_t>(cfg_.intermediate_size);
        const uint64_t exp_q_dim   = static_cast<uint64_t>(cfg_.num_heads) * static_cast<uint64_t>(cfg_.head_dim);
        const uint64_t exp_kv_dim  = static_cast<uint64_t>(cfg_.num_kv_heads) * static_cast<uint64_t>(cfg_.head_dim);
        const uint64_t exp_g_dyn   = 2ull * static_cast<uint64_t>(cfg_.conv_kernel_size) *
                                     static_cast<uint64_t>(cfg_.hidden_size / cfg_.conv_group_size);
        const uint64_t exp_fc_in   = static_cast<uint64_t>(cfg_.target_layer_ids.size()) * exp_h;
        if (exp_q_dim == 0 || exp_q_dim > UINT32_MAX || (exp_q_dim % 64ull) != 0ull ||
            exp_kv_dim == 0 || exp_kv_dim > UINT32_MAX ||
            exp_g_dyn == 0 || exp_g_dyn > UINT32_MAX ||
            exp_fc_in == 0 || exp_fc_in > UINT32_MAX || (exp_fc_in % 64ull) != 0ull) {
            throw std::runtime_error("DFlash derived projection dimensions invalid/overflow in: " + cfg_path);
        }

        int max_tid = 0;
        for (int tid : cfg_.target_layer_ids) {
            if (tid < 0 || tid > 4096) {
                throw std::runtime_error("Invalid DFlash target_layer_id in: " + cfg_path);
            }
            if (tid > max_tid) max_tid = tid;
        }
        target_slot_lut_.assign(static_cast<size_t>(max_tid + 1), -1);
        for (size_t s = 0; s < cfg_.target_layer_ids.size(); ++s) {
            int tid = cfg_.target_layer_ids[s];
            if (target_slot_lut_[static_cast<size_t>(tid)] >= 0) {
                throw std::runtime_error("Duplicate DFlash target_layer_id=" + std::to_string(tid) + " in: " + cfg_path);
            }
            target_slot_lut_[static_cast<size_t>(tid)] = static_cast<int>(s);
        }

        // 2. Find the safetensors shards (index.json, model.safetensors, or any *.safetensors) and mmap them.
        std::vector<std::string> shard_paths;
        const std::string idx_path = dflash_dir + "/model.safetensors.index.json";
        const std::string single_st_path = dflash_dir + "/model.safetensors";
        if (fs::is_regular_file(idx_path)) {
            Json idx_j = parse_json(read_file_to_string(idx_path));
            if (!idx_j.is_object() || !idx_j.contains("weight_map") || !idx_j["weight_map"].is_object()) {
                throw std::runtime_error("Corrupt DFlash model.safetensors.index.json in: " + dflash_dir);
            }
            std::unordered_set<std::string> seen_shards;
            for (const auto& [tname, sfile] : idx_j["weight_map"].as_object()) {
                if (!sfile.is_string()) {
                    throw std::runtime_error("Corrupt weight_map entry in DFlash index.json: " + tname);
                }
                const std::string& rel = sfile.as_string();
                if (rel.empty() || rel.find('/') != std::string::npos ||
                    rel.find('\\') != std::string::npos || rel.find("..") != std::string::npos) {
                    throw std::runtime_error("Unsafe shard filename in DFlash index.json: " + rel);
                }
                if (seen_shards.insert(rel).second) {
                    shard_paths.push_back(dflash_dir + "/" + rel);
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        } else if (fs::is_regular_file(single_st_path)) {
            shard_paths.push_back(single_st_path);
        } else {
            std::error_code ec_dir;
            for (const auto& entry : fs::directory_iterator(dflash_dir, ec_dir)) {
                if (ec_dir) break;
                if (entry.path().extension() == ".safetensors") {
                    std::error_code ec_f;
                    if (fs::is_regular_file(entry.path(), ec_f) && !ec_f) {
                        shard_paths.push_back(entry.path().string());
                    }
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
        if (shard_paths.empty()) {
            throw std::runtime_error("DFlash safetensors weights not found in: " + dflash_dir);
        }

        const size_t ps = static_cast<size_t>(getpagesize());
        auto align_down_ps = [ps](size_t x) -> size_t { return x & ~(ps - 1u); };
        auto align_up_ps   = [ps](size_t x) -> size_t { return (x + ps - 1u) & ~(ps - 1u); };

        struct ShardHeaderInfo {
            size_t shard_idx = 0;
            uint64_t header_len = 0;
            size_t data_base = 0;
        };
        std::vector<ShardHeaderInfo> shard_hdrs;
        shard_hdrs.reserve(shard_paths.size());
        shard_mmaps_.reserve(shard_paths.size());

        std::unordered_map<std::string, RawTensorMeta> meta;
        uint64_t total_source_bytes = 0;
        uint64_t source_meta_hash = 14695981039346656037ull;

        for (size_t si = 0; si < shard_paths.size(); ++si) {
            const std::string& st_path = shard_paths[si];
            int fd = ::open(st_path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open DFlash weights: " + st_path);
            struct stat st{};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) {
                ::close(fd);
                throw std::runtime_error("Invalid DFlash safetensors file: " + st_path);
            }
            const size_t fsize = static_cast<size_t>(st.st_size);
            const size_t msize = align_up_ps(fsize);
            void* mptr = ::mmap(nullptr, msize, PROT_READ, MAP_SHARED, fd, 0);
            if (mptr == MAP_FAILED) {
                mptr = ::mmap(nullptr, msize, PROT_READ, MAP_PRIVATE, fd, 0);
            }
            ::close(fd);
            if (mptr == MAP_FAILED) {
                throw std::runtime_error("mmap failed for DFlash weights: " + st_path);
            }
            auto owner = std::make_shared<DFlashMmapOwner>();
            owner->ptr = mptr;
            owner->mapped_size = msize;
            owner->file_size = fsize;
            owner->mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
            owner->mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
            owner->path = st_path;
            shard_mmaps_.push_back(owner);

            total_source_bytes += static_cast<uint64_t>(fsize);
            source_meta_hash = fnv1a_update(source_meta_hash, &si, sizeof(si));
            source_meta_hash = fnv1a_update(source_meta_hash, &owner->file_size, sizeof(owner->file_size));
            source_meta_hash = fnv1a_update(source_meta_hash, &owner->mtime_sec, sizeof(owner->mtime_sec));
            source_meta_hash = fnv1a_update(source_meta_hash, &owner->mtime_nsec, sizeof(owner->mtime_nsec));

            const uint8_t* sbase = reinterpret_cast<const uint8_t*>(owner->ptr);
            uint64_t header_len = 0;
            std::memcpy(&header_len, sbase, sizeof(uint64_t));
            if (fsize < 8u || header_len > fsize - 8u || header_len > (128ull << 20)) {
                throw std::runtime_error("Corrupt DFlash safetensors header: " + st_path);
            }
            const size_t data_base = 8u + static_cast<size_t>(header_len);
            const size_t data_avail = fsize - data_base;
            Json hdr = parse_json(std::string_view(reinterpret_cast<const char*>(sbase + 8), static_cast<size_t>(header_len)));
            if (!hdr.is_object()) {
                throw std::runtime_error("Corrupt DFlash safetensors header JSON (not an object): " + st_path);
            }
            shard_hdrs.push_back(ShardHeaderInfo{si, header_len, data_base});

            meta.reserve(meta.size() + hdr.as_object().size());
            for (const auto& [k, info] : hdr.as_object()) {
                if (k == "__metadata__") continue;
                if (!info.is_object() || !info.contains("dtype") || !info.contains("shape") || !info.contains("data_offsets") ||
                    !info["dtype"].is_string() || !info["shape"].is_array() || !info["data_offsets"].is_array()) {
                    throw std::runtime_error("Corrupt DFlash safetensors tensor entry: " + k);
                }
                RawTensorMeta rm;
                rm.dtype = parse_dtype(info["dtype"].as_string());
                for (const auto& d : info["shape"].as_array()) {
                    if (!d.is_int()) throw std::runtime_error("Non-integer shape dimension in DFlash tensor: " + k);
                    int64_t dv = d.as_int();
                    if (dv < 0) throw std::runtime_error("Negative shape dimension in DFlash tensor: " + k);
                    rm.shape.push_back(dv);
                }
                const auto& offs = info["data_offsets"].as_array();
                if (offs.size() != 2 || !offs[0].is_int() || !offs[1].is_int()) {
                    throw std::runtime_error("Invalid data_offsets in DFlash tensor: " + k);
                }
                int64_t s_i64 = offs[0].as_int();
                int64_t e_i64 = offs[1].as_int();
                if (s_i64 < 0 || e_i64 < s_i64) {
                    throw std::runtime_error("Invalid data_offsets range in DFlash tensor: " + k);
                }
                size_t s = static_cast<size_t>(s_i64);
                size_t e = static_cast<size_t>(e_i64);
                if (s > data_avail || e > data_avail) {
                    throw std::runtime_error("DFlash safetensors data_offsets out of bounds for tensor: " + k);
                }
                rm.shard_idx = si;
                rm.byte_offset = data_base + s;
                rm.nbytes = e - s;
                meta.emplace(k, std::move(rm));
            }
        }

        auto shard_base = [&](size_t si) -> const uint8_t* {
            return reinterpret_cast<const uint8_t*>(shard_mmaps_[si]->ptr);
        };
        const int64_t src_mtime_sec  = shard_mmaps_[0]->mtime_sec;
        const int64_t src_mtime_nsec = shard_mmaps_[0]->mtime_nsec;

        auto has_meta = [&](const std::string& key) -> bool {
            return meta.count(key) > 0 || meta.count("model." + key) > 0;
        };
        auto has_cb_meta = [&](const std::string& key) -> bool {
            return has_meta(key) || has_meta(key + ".weight");
        };
        if (!has_cb_meta("candidate_selector.predecessor_codebook") ||
            !has_cb_meta("candidate_selector.successor_codebook") ||
            !has_meta("candidate_selector.hidden_projection.weight") ||
            !has_meta("layers.0.attention_conv.base_kernel") ||
            !has_meta("layers.0.attention_conv.kernel_projection.weight")) {
            throw std::runtime_error(
                "Unsupported DFlash checkpoint in " + dflash_dir +
                ": missing DFlash 2 candidate_selector / attention_conv tensors "
                "(z-lab/dflash v1 checkpoints are not supported; expected a DFlash 2 checkpoint)");
        }

        auto find_meta = [&](const std::string& key) -> const RawTensorMeta& {
            auto it = meta.find(key);
            if (it != meta.end()) return it->second;
            auto it2 = meta.find("model." + key);
            if (it2 != meta.end()) return it2->second;
            throw std::runtime_error("Missing DFlash tensor: " + key);
        };
        auto find_cb_meta = [&](const std::string& key) -> const RawTensorMeta& {
            if (has_meta(key)) return find_meta(key);
            return find_meta(key + ".weight");
        };

        // 3. Point the CPU CandidateSelector at the BF16 codebooks inside the mmap.
        const RawTensorMeta& m_pred = find_cb_meta("candidate_selector.predecessor_codebook");
        const RawTensorMeta& m_succ = find_cb_meta("candidate_selector.successor_codebook");
        if (m_pred.dtype != DType::BF16 || m_succ.dtype != DType::BF16) {
            throw std::runtime_error("DFlash codebooks expected BF16 dtype");
        }
        const size_t cb_v = static_cast<size_t>(cfg_.vocab_size);
        const size_t cb_r = static_cast<size_t>(cfg_.selector_rank);
        if (cb_r > 0 && cb_v > (std::numeric_limits<size_t>::max() / 2u) / cb_r) {
            throw std::runtime_error("DFlash codebook dimensions overflow size_t");
        }
        const size_t expected_cb_bytes = cb_v * cb_r * sizeof(uint16_t);
        auto check_cb = [&](const RawTensorMeta& m, const char* name) {
            if (m.shape.size() != 2 ||
                m.shape[0] != static_cast<int64_t>(cfg_.vocab_size) ||
                m.shape[1] != static_cast<int64_t>(cfg_.selector_rank) ||
                m.nbytes != expected_cb_bytes) {
                throw std::runtime_error(std::string("DFlash ") + name + " shape/nbytes mismatch with [vocab_size, selector_rank]");
            }
        };
        check_cb(m_pred, "predecessor_codebook");
        check_cb(m_succ, "successor_codebook");
        pred_cb_bytes_ = shard_base(m_pred.shard_idx) + m_pred.byte_offset;
        succ_cb_bytes_ = shard_base(m_succ.shard_idx) + m_succ.byte_offset;

        // 64-bit fingerprint of the checkpoint content. It names the .q4bin cache file and is exposed by
        // fingerprint(). The directory path is left out, so a moved checkpoint keeps its cache. The safetensors
        // headers, payload samples and every DFlashConfig field are hashed, so most in-place changes alter it.
        {
            uint64_t fp = 14695981039346656037ull;
            const size_t n_shards = shard_mmaps_.size();
            fp = fnv1a_update(fp, &n_shards, sizeof(n_shards));
            fp = fnv1a_update(fp, &total_source_bytes, sizeof(total_source_bytes));
            for (const auto& sh : shard_hdrs) {
                const auto& own = shard_mmaps_[sh.shard_idx];
                const uint8_t* sbase = reinterpret_cast<const uint8_t*>(own->ptr);
                fp = fnv1a_update(fp, &own->file_size, sizeof(own->file_size));
                fp = fnv1a_update(fp, &sh.header_len, sizeof(sh.header_len));
                fp = fnv1a_update(fp, sbase + 8u, static_cast<size_t>(sh.header_len));
                // Five 4 KiB samples of the data payload: start, 25%, 50%, 75%, end.
                const size_t data_sz = own->file_size - sh.data_base;
                if (data_sz > 0) {
                    constexpr size_t SAMPLE_SZ = 4096u;
                    const size_t max_off = (data_sz > SAMPLE_SZ) ? (data_sz - SAMPLE_SZ) : 0u;
                    const size_t sample_offs[5] = {
                        0u, max_off / 4u, max_off / 2u, (max_off * 3u) / 4u, max_off
                    };
                    for (size_t so : sample_offs) {
                        const size_t len = std::min(SAMPLE_SZ, data_sz - so);
                        fp = fnv1a_update(fp, sbase + sh.data_base + so, len);
                    }
                }
            }
            fp = fnv1a_update(fp, &cfg_.num_layers, sizeof(cfg_.num_layers));
            fp = fnv1a_update(fp, &cfg_.hidden_size, sizeof(cfg_.hidden_size));
            fp = fnv1a_update(fp, &cfg_.intermediate_size, sizeof(cfg_.intermediate_size));
            fp = fnv1a_update(fp, &cfg_.num_heads, sizeof(cfg_.num_heads));
            fp = fnv1a_update(fp, &cfg_.num_kv_heads, sizeof(cfg_.num_kv_heads));
            fp = fnv1a_update(fp, &cfg_.head_dim, sizeof(cfg_.head_dim));
            fp = fnv1a_update(fp, &cfg_.vocab_size, sizeof(cfg_.vocab_size));
            fp = fnv1a_update(fp, &cfg_.sliding_window, sizeof(cfg_.sliding_window));
            fp = fnv1a_update(fp, &cfg_.rope_theta, sizeof(cfg_.rope_theta));
            fp = fnv1a_update(fp, &cfg_.rms_eps, sizeof(cfg_.rms_eps));
            fp = fnv1a_update(fp, &cfg_.block_size, sizeof(cfg_.block_size));
            fp = fnv1a_update(fp, &cfg_.mask_token_id, sizeof(cfg_.mask_token_id));
            fp = fnv1a_update(fp, &cfg_.conv_group_size, sizeof(cfg_.conv_group_size));
            fp = fnv1a_update(fp, &cfg_.conv_kernel_size, sizeof(cfg_.conv_kernel_size));
            fp = fnv1a_update(fp, &cfg_.selector_rank, sizeof(cfg_.selector_rank));
            fp = fnv1a_update(fp, &cfg_.selector_top_k, sizeof(cfg_.selector_top_k));
            if (!cfg_.target_layer_ids.empty()) {
                fp = fnv1a_update(fp, cfg_.target_layer_ids.data(), cfg_.target_layer_ids.size() * sizeof(int));
            }
            if (cfg_.is_causal) {
                const uint8_t c = 1u;
                fp = fnv1a_update(fp, &c, 1);
            }
            fingerprint_ = fp;
        }

        // Ask the kernel to read both codebooks ahead (MADV_WILLNEED), then wrap their page-aligned ranges in
        // no-copy Metal buffers, so dflash_candidate_select and the CPU selector read the same file pages.
        struct ShardRange {
            size_t shard_idx = 0;
            size_t lo = 0;
            size_t hi = 0;
        };
        const ShardRange pred_pg{
            m_pred.shard_idx,
            align_down_ps(m_pred.byte_offset),
            std::min(shard_mmaps_[m_pred.shard_idx]->mapped_size, align_up_ps(m_pred.byte_offset + m_pred.nbytes))
        };
        const ShardRange succ_pg{
            m_succ.shard_idx,
            align_down_ps(m_succ.byte_offset),
            std::min(shard_mmaps_[m_succ.shard_idx]->mapped_size, align_up_ps(m_succ.byte_offset + m_succ.nbytes))
        };
        if (pred_pg.hi > pred_pg.lo) {
            ::madvise(const_cast<uint8_t*>(shard_base(pred_pg.shard_idx) + pred_pg.lo),
                      pred_pg.hi - pred_pg.lo, MADV_WILLNEED);
        }
        if (succ_pg.hi > succ_pg.lo) {
            ::madvise(const_cast<uint8_t*>(shard_base(succ_pg.shard_idx) + succ_pg.lo),
                      succ_pg.hi - succ_pg.lo, MADV_WILLNEED);
        }
        {
            std::vector<ShardRange> cb_ranges_v;
            if (pred_pg.hi > pred_pg.lo) cb_ranges_v.push_back(pred_pg);
            if (succ_pg.hi > succ_pg.lo) cb_ranges_v.push_back(succ_pg);
            std::sort(cb_ranges_v.begin(), cb_ranges_v.end(), [](const ShardRange& a, const ShardRange& b) {
                if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
                return a.lo < b.lo;
            });
            std::vector<ShardRange> cb_merged;
            for (const auto& r : cb_ranges_v) {
                if (cb_merged.empty() || r.shard_idx != cb_merged.back().shard_idx || r.lo > cb_merged.back().hi) {
                    cb_merged.push_back(r);
                } else if (r.hi > cb_merged.back().hi) {
                    cb_merged.back().hi = r.hi;
                }
            }
            id<MTLDevice> cb_dev = (id<MTLDevice>)ctx.device();
            bool cb_ok = (cb_dev != nil) && !cb_merged.empty();
            cb_sub_bufs_.reserve(cb_merged.size());
            for (const auto& r : cb_merged) {
                if (!cb_ok) break;
                id<MTLBuffer> sub_buf = make_nocopy_buffer(cb_dev, shard_mmaps_[r.shard_idx], r.lo, r.hi - r.lo);
                if (!sub_buf) {
                    cb_ok = false;
                    break;
                }
                cb_sub_bufs_.push_back(sub_buf);
            }
            if (cb_ok) {
                auto bind_cb_tv = [&](const RawTensorMeta& rm, TensorView& tv) {
                    size_t idx = cb_merged.size();
                    for (size_t i = 0; i < cb_merged.size(); ++i) {
                        if (rm.shard_idx == cb_merged[i].shard_idx &&
                            rm.byte_offset >= cb_merged[i].lo &&
                            rm.byte_offset + rm.nbytes <= cb_merged[i].hi) {
                            idx = i;
                            break;
                        }
                    }
                    if (idx >= cb_merged.size()) {
                        throw std::runtime_error("DFlash codebook sub-range lookup failed");
                    }
                    tv.buffer   = cb_sub_bufs_[idx];
                    tv.offset   = rm.byte_offset - cb_merged[idx].lo;
                    tv.nbytes   = rm.nbytes;
                    tv.host_ptr = shard_base(rm.shard_idx) + rm.byte_offset;
                    tv.dtype    = rm.dtype;
                    tv.shape    = rm.shape;
                };
                bind_cb_tv(m_pred, pred_cb_tv_);
                bind_cb_tv(m_succ, succ_cb_tv_);
            } else {
                cb_sub_bufs_.clear();
                pred_cb_tv_ = TensorView{};
                succ_cb_tv_ = TensorView{};
            }
        }

        // 4. Lay out the FP16 arena. Every tensor shape is checked against DFlashConfig.
        struct F16Job {
            const RawTensorMeta* src;
            TensorView* dst;
            size_t numel;
            size_t dst_off;
        };
        std::vector<F16Job> f16_jobs;
        std::vector<ShardRange> evict_ranges;
        size_t f16_cursor = 0;

        auto add_f16 = [&](const std::string& key, TensorView& dst, const std::vector<int64_t>& exp_shape) {
            const RawTensorMeta& rm = find_meta(key);
            if (rm.dtype != DType::BF16 && rm.dtype != DType::F16 && rm.dtype != DType::F32) {
                throw std::runtime_error("DFlash F16 tensor unsupported source dtype: " + key);
            }
            if (rm.shape != exp_shape) {
                throw std::runtime_error("DFlash F16 tensor shape mismatch against DFlashConfig: " + key);
            }
            const size_t elem_sz = dtype_size(rm.dtype);
            size_t numel = 1;
            for (int64_t d : rm.shape) {
                if (d <= 0) throw std::runtime_error("DFlash F16 tensor has non-positive dim: " + key);
                size_t du = static_cast<size_t>(d);
                if (du > (std::numeric_limits<size_t>::max() / std::max<size_t>(elem_sz, 2u)) / numel) {
                    throw std::runtime_error("DFlash F16 tensor shape overflows size_t: " + key);
                }
                numel *= du;
            }
            if (rm.nbytes != numel * elem_sz) {
                throw std::runtime_error("DFlash F16 tensor nbytes mismatch with shape: " + key);
            }
            size_t bytes = numel * sizeof(uint16_t);
            F16Job j{};
            j.src = &rm;
            j.dst = &dst;
            j.numel = numel;
            j.dst_off = f16_cursor;
            f16_cursor += align256(bytes);
            f16_jobs.push_back(j);
            evict_ranges.push_back(ShardRange{rm.shard_idx, rm.byte_offset, rm.byte_offset + rm.nbytes});
        };

        const std::vector<int64_t> shp_h        = {static_cast<int64_t>(cfg_.hidden_size)};
        const std::vector<int64_t> shp_d        = {static_cast<int64_t>(cfg_.head_dim)};
        const std::vector<int64_t> shp_sel_proj = {static_cast<int64_t>(cfg_.selector_rank), static_cast<int64_t>(cfg_.hidden_size)};
        const std::vector<int64_t> shp_base_k   = {2, static_cast<int64_t>(cfg_.conv_kernel_size), static_cast<int64_t>(cfg_.hidden_size)};

        layers_.resize(static_cast<size_t>(cfg_.num_layers));
        add_f16("hidden_norm.weight", hidden_norm_, shp_h);
        add_f16("norm.weight", norm_, shp_h);
        add_f16("candidate_selector.hidden_projection.weight", sel_hidden_proj_, shp_sel_proj);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            std::string lp = "layers." + std::to_string(l) + ".";
            DFlashLayerWeights& lw = layers_[static_cast<size_t>(l)];
            add_f16(lp + "input_layernorm.weight", lw.input_layernorm, shp_h);
            add_f16(lp + "post_attention_layernorm.weight", lw.post_attention_layernorm, shp_h);
            add_f16(lp + "self_attn.q_norm.weight", lw.q_norm, shp_d);
            add_f16(lp + "self_attn.k_norm.weight", lw.k_norm, shp_d);
            add_f16(lp + "attention_conv.base_kernel", lw.attn_base_kernel, shp_base_k);
            add_f16(lp + "mlp_conv.base_kernel", lw.mlp_base_kernel, shp_base_k);
        }

        buf_f16_arena_ = ctx.alloc_shared(std::max<size_t>(f16_cursor, 256u));
        buf_dummy_ = ctx.alloc_private(sizeof(DraftDist));
        uint8_t* f16_base = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)buf_f16_arena_ contents]);
        for (const auto& j : f16_jobs) {
            uint16_t* dst_ptr = reinterpret_cast<uint16_t*>(f16_base + j.dst_off);
            convert_tensor_to_f16(shard_base(j.src->shard_idx) + j.src->byte_offset, j.src->dtype, j.numel, dst_ptr);
            TensorView& tv = *j.dst;
            tv.buffer   = buf_f16_arena_;
            tv.offset   = j.dst_off;
            tv.nbytes   = j.numel * sizeof(uint16_t);
            tv.host_ptr = reinterpret_cast<const uint8_t*>(dst_ptr);
            tv.dtype    = DType::F16;
            tv.shape    = j.src->shape;
        }

        const unsigned n_thr = detect_pcore_threads();
        const RawTensorMeta& m_fc_probe = find_meta("fc.weight");
        const bool is_native_q4 = (m_fc_probe.dtype == DType::U32 && has_meta("fc.scales") && has_meta("fc.biases"));

        size_t q4_total_bytes = 0;
        const char* q4_mode_label = "in-memory";

        if (is_native_q4) {
            // A quantization config, if present, must say MLX 4-bit, group size 64, affine.
            const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                             : (cfg.contains("quantization_config") ? &cfg["quantization_config"] : nullptr);
            if (qcfg && qcfg->is_object()) {
                if (qcfg->contains("bits") && qcfg->operator[]("bits").as_int(4) != 4) {
                    throw std::runtime_error("DFlash native quantized checkpoint requires bits=4");
                }
                if (qcfg->contains("group_size") && qcfg->operator[]("group_size").as_int(64) != 64) {
                    throw std::runtime_error("DFlash native quantized checkpoint requires group_size=64");
                }
                if (qcfg->contains("mode") && qcfg->operator[]("mode").is_string() &&
                    qcfg->operator[]("mode").as_string() != "affine") {
                    throw std::runtime_error("DFlash native quantized checkpoint requires affine mode");
                }
            }

            struct NativeQ4Job {
                const RawTensorMeta* w;
                const RawTensorMeta* s;
                const RawTensorMeta* b;
                DFlashQ4Weight* dst;
                uint32_t out_dim;
                uint32_t in_dim;
            };
            std::vector<NativeQ4Job> native_jobs;
            native_jobs.reserve(1u + static_cast<size_t>(cfg_.num_layers) * 9u);
            std::vector<ShardRange> q4_pg_ranges;
            q4_pg_ranges.reserve(native_jobs.capacity() * 3u);

            auto add_native_q4 = [&](const std::string& pfx, DFlashQ4Weight& dst,
                                     uint64_t exp_out, uint64_t exp_in) {
                const RawTensorMeta& mw = find_meta(pfx + ".weight");
                const RawTensorMeta& ms = find_meta(pfx + ".scales");
                const RawTensorMeta& mb = find_meta(pfx + ".biases");
                if (mw.dtype != DType::U32 || ms.dtype != DType::BF16 || mb.dtype != DType::BF16) {
                    throw std::runtime_error("DFlash native Q4 tensor dtype mismatch (expected U32/BF16/BF16): " + pfx);
                }
                if (mw.shape.size() != 2 || ms.shape.size() != 2 || mb.shape.size() != 2 ||
                    mw.shape[0] <= 0 || mw.shape[1] <= 0 ||
                    ms.shape != mb.shape || ms.shape[0] != mw.shape[0] || ms.shape[1] <= 0) {
                    throw std::runtime_error("DFlash native Q4 tensor shape mismatch: " + pfx);
                }
                const uint64_t N64  = static_cast<uint64_t>(mw.shape[0]);
                const uint64_t Kw64 = static_cast<uint64_t>(mw.shape[1]);
                if (N64 > UINT32_MAX || Kw64 > (UINT32_MAX / 8ull)) {
                    throw std::runtime_error("DFlash native Q4 tensor dims overflow uint32: " + pfx);
                }
                const uint64_t K64 = Kw64 * 8ull;
                if ((K64 % 64ull) != 0ull || static_cast<uint64_t>(ms.shape[1]) != (K64 / 64ull)) {
                    throw std::runtime_error("DFlash native Q4 tensor dims incompatible with group_size=64: " + pfx);
                }
                if (N64 != exp_out || K64 != exp_in) {
                    throw std::runtime_error("DFlash native Q4 tensor shape mismatch against DFlashConfig: " + pfx);
                }
                const uint64_t G64 = K64 / 64ull;
                if (static_cast<size_t>(N64) > (std::numeric_limits<size_t>::max() / sizeof(uint32_t)) / static_cast<size_t>(Kw64) ||
                    static_cast<size_t>(N64) > (std::numeric_limits<size_t>::max() / sizeof(uint16_t)) / static_cast<size_t>(G64)) {
                    throw std::runtime_error("DFlash native Q4 tensor byte size overflows size_t: " + pfx);
                }
                const size_t exp_w_bytes  = static_cast<size_t>(N64) * static_cast<size_t>(Kw64) * sizeof(uint32_t);
                const size_t exp_sb_bytes = static_cast<size_t>(N64) * static_cast<size_t>(G64) * sizeof(uint16_t);
                if (mw.nbytes != exp_w_bytes || ms.nbytes != exp_sb_bytes || mb.nbytes != exp_sb_bytes) {
                    throw std::runtime_error("DFlash native Q4 tensor nbytes mismatch: " + pfx);
                }
                native_jobs.push_back(NativeQ4Job{
                    &mw, &ms, &mb, &dst, static_cast<uint32_t>(N64), static_cast<uint32_t>(K64)
                });
                q4_total_bytes += exp_w_bytes + 2u * exp_sb_bytes;
                for (const RawTensorMeta* rm : {&mw, &ms, &mb}) {
                    const size_t smap_sz = shard_mmaps_[rm->shard_idx]->mapped_size;
                    size_t p0 = align_down_ps(rm->byte_offset);
                    size_t p1 = std::min(smap_sz, align_up_ps(rm->byte_offset + rm->nbytes));
                    if (p1 > p0) q4_pg_ranges.push_back(ShardRange{rm->shard_idx, p0, p1});
                }
            };

            add_native_q4("fc", fc_, exp_h, exp_fc_in);
            for (int l = 0; l < cfg_.num_layers; ++l) {
                std::string lp = "layers." + std::to_string(l) + ".";
                DFlashLayerWeights& lw = layers_[static_cast<size_t>(l)];
                add_native_q4(lp + "attention_conv.kernel_projection", lw.attn_kernel_proj, exp_g_dyn, exp_h);
                add_native_q4(lp + "mlp_conv.kernel_projection", lw.mlp_kernel_proj, exp_g_dyn, exp_h);
                add_native_q4(lp + "self_attn.q_proj", lw.q_proj, exp_q_dim, exp_h);
                add_native_q4(lp + "self_attn.k_proj", lw.k_proj, exp_kv_dim, exp_h);
                add_native_q4(lp + "self_attn.v_proj", lw.v_proj, exp_kv_dim, exp_h);
                add_native_q4(lp + "self_attn.o_proj", lw.o_proj, exp_h, exp_q_dim);
                add_native_q4(lp + "mlp.gate_proj", lw.gate_proj, exp_inter, exp_h);
                add_native_q4(lp + "mlp.up_proj", lw.up_proj, exp_inter, exp_h);
                add_native_q4(lp + "mlp.down_proj", lw.down_proj, exp_h, exp_inter);
            }

            // Merge page-aligned Q4 sub-ranges per shard
            std::sort(q4_pg_ranges.begin(), q4_pg_ranges.end(), [](const ShardRange& a, const ShardRange& b) {
                if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
                return a.lo < b.lo;
            });
            std::vector<ShardRange> merged;
            for (const auto& r : q4_pg_ranges) {
                if (merged.empty() || r.shard_idx != merged.back().shard_idx || r.lo > merged.back().hi) {
                    merged.push_back(r);
                } else if (r.hi > merged.back().hi) {
                    merged.back().hi = r.hi;
                }
            }

            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
            q4_sub_bufs_.reserve(merged.size());
            for (const auto& r : merged) {
                const size_t r_len = r.hi - r.lo;
                void* r_ptr = const_cast<uint8_t*>(shard_base(r.shard_idx) + r.lo);
                ::madvise(r_ptr, r_len, MADV_WILLNEED);
                id<MTLBuffer> sub_buf = make_nocopy_buffer(dev, shard_mmaps_[r.shard_idx], r.lo, r_len);
                if (!sub_buf) {
                    throw std::runtime_error("DFlash native Q4 newBufferWithBytesNoCopy failed");
                }
                q4_sub_bufs_.push_back(sub_buf);
            }

            auto bind_sub_tv = [&](const RawTensorMeta& rm, TensorView& tv) {
                size_t lo = 0, hi = merged.size();
                while (lo + 1u < hi) {
                    size_t mid = (lo + hi) >> 1;
                    if (merged[mid].shard_idx < rm.shard_idx ||
                        (merged[mid].shard_idx == rm.shard_idx && merged[mid].lo <= rm.byte_offset)) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                if (lo >= merged.size() || merged[lo].shard_idx != rm.shard_idx ||
                    rm.byte_offset < merged[lo].lo || rm.byte_offset + rm.nbytes > merged[lo].hi) {
                    throw std::runtime_error("DFlash native Q4 sub-range lookup failed");
                }
                tv.buffer   = q4_sub_bufs_[lo];
                tv.offset   = rm.byte_offset - merged[lo].lo;
                tv.nbytes   = rm.nbytes;
                tv.host_ptr = shard_base(rm.shard_idx) + rm.byte_offset;
                tv.dtype    = rm.dtype;
                tv.shape    = rm.shape;
            };

            for (const auto& j : native_jobs) {
                DFlashQ4Weight& d = *j.dst;
                d.out_dim = j.out_dim;
                d.in_dim  = j.in_dim;
                bind_sub_tv(*j.w, d.w);
                bind_sub_tv(*j.s, d.s);
                bind_sub_tv(*j.b, d.b);
            }
            q4_mode_label = "native-Q4 MAP_SHARED";
        } else {
            // BF16 / F16 / F32 checkpoint: quantize into a Q4_AFFINE_G64 arena with 256-byte aligned tensors, so
            // the kernels take their aligned load path. The arena is cached as <cache dir>/<fingerprint>.q4bin.
            struct Q4Job {
                const RawTensorMeta* src;
                DFlashQ4Weight* dst;
                uint32_t out_dim;
                uint32_t in_dim;
                size_t w_off;
                size_t s_off;
                size_t b_off;
                size_t w_bytes;
                size_t sb_bytes;
            };
            struct TileJob {
                const RawTensorMeta* src0 = nullptr;
                const RawTensorMeta* src1 = nullptr;   // non-null for TILE576 (gate+up)
                DFlashQ4Weight* dst0 = nullptr;
                DFlashQ4Weight* dst1 = nullptr;        // up_proj (receives shape metadata only)
                uint32_t out_dim = 0;
                uint32_t in_dim = 0;
                TileKind kind = TileKind::TILE288;
                bool gmajor = false;                   // true: [G, 4] row permutation for fused kernel_proj+conv
                size_t t_off = 0;
                size_t t_bytes = 0;
            };
            std::vector<Q4Job> q4_jobs;
            std::vector<TileJob> tile_jobs;
            q4_jobs.reserve(1u + static_cast<size_t>(cfg_.num_layers) * 9u);
            tile_jobs.reserve(1u + static_cast<size_t>(cfg_.num_layers) * 10u);
            size_t q4_cursor = 0;

            const bool tile_mlp =
                !options::get_bool(options::OptionId::NoTileCache, false) &&
                (exp_inter % 32u) == 0u && (exp_inter % 64u) == 0u &&
                (exp_h % 64u) == 0u && (exp_fc_in % 64u) == 0u;
            const bool tile_attn =
                tile_mlp &&
                (exp_q_dim % 64u) == 0u && (exp_kv_dim % 64u) == 0u &&
                (exp_g_dyn % 64u) == 0u && cfg_.conv_kernel_size == 2;

            auto validate_src = [&](const std::string& key, uint64_t exp_out, uint64_t exp_in) -> const RawTensorMeta& {
                const RawTensorMeta& rm = find_meta(key);
                if (rm.shape.size() != 2 || rm.shape[0] <= 0 || rm.shape[1] <= 0) {
                    throw std::runtime_error("DFlash Q4 tensor must be non-empty 2D: " + key);
                }
                if (rm.dtype != DType::BF16 && rm.dtype != DType::F16 && rm.dtype != DType::F32) {
                    throw std::runtime_error("DFlash Q4 tensor unsupported source dtype: " + key);
                }
                if (rm.shape[0] > UINT32_MAX || rm.shape[1] > UINT32_MAX) {
                    throw std::runtime_error("DFlash Q4 tensor dimensions overflow uint32: " + key);
                }
                uint32_t N = static_cast<uint32_t>(rm.shape[0]);
                uint32_t K = static_cast<uint32_t>(rm.shape[1]);
                if ((K % 64u) != 0u) {
                    throw std::runtime_error("DFlash Q4 tensor K not divisible by 64: " + key);
                }
                if (static_cast<uint64_t>(N) != exp_out || static_cast<uint64_t>(K) != exp_in) {
                    throw std::runtime_error("DFlash Q4 tensor shape mismatch against DFlashConfig: " + key);
                }
                const size_t elem_sz = dtype_size(rm.dtype);
                if (static_cast<size_t>(N) > (std::numeric_limits<size_t>::max() / elem_sz) / static_cast<size_t>(K) ||
                    rm.nbytes != static_cast<size_t>(N) * static_cast<size_t>(K) * elem_sz) {
                    throw std::runtime_error("DFlash Q4 tensor nbytes mismatch with shape: " + key);
                }
                return rm;
            };

            auto add_q4 = [&](const std::string& key, DFlashQ4Weight& dst,
                              uint64_t exp_out, uint64_t exp_in) {
                const RawTensorMeta& rm = validate_src(key, exp_out, exp_in);
                const uint32_t N = static_cast<uint32_t>(rm.shape[0]);
                const uint32_t K = static_cast<uint32_t>(rm.shape[1]);
                size_t w_bytes  = static_cast<size_t>(N) * (K / 8u) * sizeof(uint32_t);
                size_t sb_bytes = static_cast<size_t>(N) * (K / 64u) * sizeof(uint16_t);
                Q4Job j{};
                j.src = &rm;
                j.dst = &dst;
                j.out_dim = N;
                j.in_dim = K;
                j.w_off = q4_cursor;  q4_cursor += align256(w_bytes);
                j.s_off = q4_cursor;  q4_cursor += align256(sb_bytes);
                j.b_off = q4_cursor;  q4_cursor += align256(sb_bytes);
                j.w_bytes = w_bytes;
                j.sb_bytes = sb_bytes;
                q4_jobs.push_back(j);
                evict_ranges.push_back(ShardRange{rm.shard_idx, rm.byte_offset, rm.byte_offset + rm.nbytes});
            };

            auto add_tile288 = [&](const RawTensorMeta& rm, DFlashQ4Weight& dst,
                                   uint64_t exp_out, uint64_t exp_in, bool gmajor = false) {
                TileJob tj{};
                tj.src0 = &rm;
                tj.dst0 = &dst;
                tj.out_dim = static_cast<uint32_t>(exp_out);
                tj.in_dim  = static_cast<uint32_t>(exp_in);
                tj.kind    = TileKind::TILE288;
                tj.gmajor  = gmajor;
                tj.t_bytes = TileQ4Cache::tile_nbytes(tj.out_dim, tj.in_dim, TileKind::TILE288);
                tj.t_off   = q4_cursor;
                q4_cursor += align256(tj.t_bytes);
                tile_jobs.push_back(tj);
            };

            if (tile_mlp) {
                const RawTensorMeta& rfc = validate_src("fc.weight", exp_h, exp_fc_in);
                evict_ranges.push_back(ShardRange{rfc.shard_idx, rfc.byte_offset, rfc.byte_offset + rfc.nbytes});
                add_tile288(rfc, fc_, exp_h, exp_fc_in);
            } else {
                add_q4("fc.weight", fc_, exp_h, exp_fc_in);
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                std::string lp = "layers." + std::to_string(l) + ".";
                DFlashLayerWeights& lw = layers_[static_cast<size_t>(l)];
                if (tile_attn) {
                    const RawTensorMeta& rak = validate_src(lp + "attention_conv.kernel_projection.weight", exp_g_dyn, exp_h);
                    const RawTensorMeta& rmk = validate_src(lp + "mlp_conv.kernel_projection.weight", exp_g_dyn, exp_h);
                    const RawTensorMeta& rq  = validate_src(lp + "self_attn.q_proj.weight", exp_q_dim, exp_h);
                    const RawTensorMeta& rk  = validate_src(lp + "self_attn.k_proj.weight", exp_kv_dim, exp_h);
                    const RawTensorMeta& rv  = validate_src(lp + "self_attn.v_proj.weight", exp_kv_dim, exp_h);
                    const RawTensorMeta& ro  = validate_src(lp + "self_attn.o_proj.weight", exp_h, exp_q_dim);
                    for (const RawTensorMeta* r : {&rak, &rmk, &rq, &rk, &rv, &ro}) {
                        evict_ranges.push_back(ShardRange{r->shard_idx, r->byte_offset, r->byte_offset + r->nbytes});
                    }
                    // Pack both standard [4, G] Tile288 (for batched LinearExec) and G-major [G, 4] Tile288 (for fused single-stream conv).
                    add_tile288(rak, lw.attn_kernel_proj, exp_g_dyn, exp_h, /*gmajor=*/false);
                    add_tile288(rak, lw.attn_kernel_proj, exp_g_dyn, exp_h, /*gmajor=*/true);
                    add_tile288(rmk, lw.mlp_kernel_proj,  exp_g_dyn, exp_h, /*gmajor=*/false);
                    add_tile288(rmk, lw.mlp_kernel_proj,  exp_g_dyn, exp_h, /*gmajor=*/true);
                    add_tile288(rq,  lw.q_proj, exp_q_dim,  exp_h);
                    add_tile288(rk,  lw.k_proj, exp_kv_dim, exp_h);
                    add_tile288(rv,  lw.v_proj, exp_kv_dim, exp_h);
                    add_tile288(ro,  lw.o_proj, exp_h,      exp_q_dim);
                } else {
                    add_q4(lp + "attention_conv.kernel_projection.weight", lw.attn_kernel_proj, exp_g_dyn, exp_h);
                    add_q4(lp + "mlp_conv.kernel_projection.weight", lw.mlp_kernel_proj, exp_g_dyn, exp_h);
                    add_q4(lp + "self_attn.q_proj.weight", lw.q_proj, exp_q_dim, exp_h);
                    add_q4(lp + "self_attn.k_proj.weight", lw.k_proj, exp_kv_dim, exp_h);
                    add_q4(lp + "self_attn.v_proj.weight", lw.v_proj, exp_kv_dim, exp_h);
                    add_q4(lp + "self_attn.o_proj.weight", lw.o_proj, exp_h, exp_q_dim);
                }
                if (tile_mlp) {
                    const RawTensorMeta& rg = validate_src(lp + "mlp.gate_proj.weight", exp_inter, exp_h);
                    const RawTensorMeta& ru = validate_src(lp + "mlp.up_proj.weight",   exp_inter, exp_h);
                    const RawTensorMeta& rd = validate_src(lp + "mlp.down_proj.weight", exp_h, exp_inter);
                    evict_ranges.push_back(ShardRange{rg.shard_idx, rg.byte_offset, rg.byte_offset + rg.nbytes});
                    evict_ranges.push_back(ShardRange{ru.shard_idx, ru.byte_offset, ru.byte_offset + ru.nbytes});
                    evict_ranges.push_back(ShardRange{rd.shard_idx, rd.byte_offset, rd.byte_offset + rd.nbytes});
                    TileJob tg{};
                    tg.src0 = &rg; tg.src1 = &ru;
                    tg.dst0 = &lw.gate_proj; tg.dst1 = &lw.up_proj;
                    tg.out_dim = static_cast<uint32_t>(exp_inter);
                    tg.in_dim  = static_cast<uint32_t>(exp_h);
                    tg.kind    = TileKind::TILE576;
                    tg.t_bytes = TileQ4Cache::tile_nbytes(tg.out_dim, tg.in_dim, TileKind::TILE576);
                    tg.t_off   = q4_cursor;
                    q4_cursor += align256(tg.t_bytes);
                    tile_jobs.push_back(tg);

                    add_tile288(rd, lw.down_proj, exp_h, exp_inter);
                } else {
                    add_q4(lp + "mlp.gate_proj.weight", lw.gate_proj, exp_inter, exp_h);
                    add_q4(lp + "mlp.up_proj.weight", lw.up_proj, exp_inter, exp_h);
                    add_q4(lp + "mlp.down_proj.weight", lw.down_proj, exp_h, exp_inter);
                }
            }
            q4_total_bytes = q4_cursor;

            // Layout hash over every Q4Job and TileJob descriptor, including source shard, offset and dtype.
            uint64_t layout_hash = 14695981039346656037ull;
            for (const auto& j : q4_jobs) {
                layout_hash = fnv1a_update(layout_hash, &j.out_dim, sizeof(j.out_dim));
                layout_hash = fnv1a_update(layout_hash, &j.in_dim, sizeof(j.in_dim));
                layout_hash = fnv1a_update(layout_hash, &j.w_off, sizeof(j.w_off));
                layout_hash = fnv1a_update(layout_hash, &j.s_off, sizeof(j.s_off));
                layout_hash = fnv1a_update(layout_hash, &j.b_off, sizeof(j.b_off));
                layout_hash = fnv1a_update(layout_hash, &j.w_bytes, sizeof(j.w_bytes));
                layout_hash = fnv1a_update(layout_hash, &j.sb_bytes, sizeof(j.sb_bytes));
                layout_hash = fnv1a_update(layout_hash, &j.src->shard_idx, sizeof(j.src->shard_idx));
                layout_hash = fnv1a_update(layout_hash, &j.src->byte_offset, sizeof(j.src->byte_offset));
                const int dt_i = static_cast<int>(j.src->dtype);
                layout_hash = fnv1a_update(layout_hash, &dt_i, sizeof(dt_i));
            }
            for (const auto& tj : tile_jobs) {
                const uint32_t kd = static_cast<uint32_t>(tj.kind);
                const uint32_t gm = tj.gmajor ? 1u : 0u;
                layout_hash = fnv1a_update(layout_hash, &tj.out_dim, sizeof(tj.out_dim));
                layout_hash = fnv1a_update(layout_hash, &tj.in_dim, sizeof(tj.in_dim));
                layout_hash = fnv1a_update(layout_hash, &kd, sizeof(kd));
                layout_hash = fnv1a_update(layout_hash, &gm, sizeof(gm));
                layout_hash = fnv1a_update(layout_hash, &tj.t_off, sizeof(tj.t_off));
                layout_hash = fnv1a_update(layout_hash, &tj.t_bytes, sizeof(tj.t_bytes));
                if (tj.src0) {
                    layout_hash = fnv1a_update(layout_hash, &tj.src0->shard_idx, sizeof(tj.src0->shard_idx));
                    layout_hash = fnv1a_update(layout_hash, &tj.src0->byte_offset, sizeof(tj.src0->byte_offset));
                }
                if (tj.src1) {
                    layout_hash = fnv1a_update(layout_hash, &tj.src1->shard_idx, sizeof(tj.src1->shard_idx));
                    layout_hash = fnv1a_update(layout_hash, &tj.src1->byte_offset, sizeof(tj.src1->byte_offset));
                }
            }

            const uint32_t total_job_count = static_cast<uint32_t>(q4_jobs.size() + tile_jobs.size());
            const size_t cache_file_bytes = kDFlashQ4CacheHeaderBytes + q4_cursor;
            const std::string cache_dir  = dflash_q4_cache_dir();
            const uint64_t cache_fp = tile_mlp ? (fingerprint_ ^ 0x54494C4551343238ull) : fingerprint_;
            const std::string cache_path = cache_dir.empty() ? std::string() : dflash_q4_cache_path(cache_dir, cache_fp);
            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();

            auto try_map_q4_cache_fd = [&](int cfd, const std::string& cpath, bool verify_payload) -> bool {
                struct stat cst{};
                if (::fstat(cfd, &cst) != 0 || !S_ISREG(cst.st_mode) || cst.st_size < 0 ||
                    static_cast<size_t>(cst.st_size) != cache_file_bytes) {
                    return false;
                }
                DFlashQ4CacheHeader ch{};
                ssize_t nr = ::pread(cfd, &ch, sizeof(ch), 0);
                if (nr != static_cast<ssize_t>(sizeof(ch)) ||
                    !validate_q4_cache_header(ch, fingerprint_, total_source_bytes,
                                              src_mtime_sec, src_mtime_nsec,
                                              static_cast<uint64_t>(q4_cursor),
                                              total_job_count,
                                              layout_hash, source_meta_hash)) {
                    return false;
                }
                const size_t map_len = align_up_ps(cache_file_bytes);
                void* ptr = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, cfd, 0);
                if (ptr == MAP_FAILED) return false;
                auto owner = std::make_shared<DFlashMmapOwner>();
                owner->ptr = ptr;
                owner->mapped_size = map_len;
                owner->file_size = cache_file_bytes;
                owner->path = cpath;
                ::madvise(ptr, cache_file_bytes, MADV_WILLNEED);
                if (verify_payload) {
                    const uint8_t* payload = reinterpret_cast<const uint8_t*>(ptr) + kDFlashQ4CacheHeaderBytes;
                    const uint64_t actual_hash = compute_arena_payload_hash(payload, q4_cursor, n_thr);
                    if (actual_hash != ch.payload_hash) {
                        return false; // corrupt payload: the owner unmaps it and the caller rebuilds
                    }
                }
                id<MTLBuffer> mbuf = make_nocopy_buffer(dev, owner, 0u, map_len);
                if (!mbuf) return false;
                q4_mmap_      = std::move(owner);
                buf_q4_arena_ = mbuf;
                return true;
            };

            auto try_map_q4_cache = [&](const std::string& cpath, bool verify_payload) -> bool {
                if (cpath.empty()) return false;
                int cfd = ::open(cpath.c_str(), O_RDONLY | O_NOFOLLOW);
                if (cfd < 0) return false;
                const bool ok = try_map_q4_cache_fd(cfd, cpath, verify_payload);
                ::close(cfd);
                return ok;
            };

            auto run_parallel_quantize = [&](uint8_t* dst_arena_base) {
                // Hint sequential read-ahead on the source tensors before quantizing.
                auto hint_seq = [&](const RawTensorMeta* rm) {
                    if (!rm) return;
                    const size_t smap_sz = shard_mmaps_[rm->shard_idx]->mapped_size;
                    const size_t p0 = align_down_ps(rm->byte_offset);
                    const size_t p1 = std::min(smap_sz, align_up_ps(rm->byte_offset + rm->nbytes));
                    if (p1 > p0) {
                        ::madvise(const_cast<uint8_t*>(shard_base(rm->shard_idx) + p0), p1 - p0, MADV_SEQUENTIAL);
                    }
                };
                for (const auto& j : q4_jobs) hint_seq(j.src);
                for (const auto& tj : tile_jobs) { hint_seq(tj.src0); hint_seq(tj.src1); }
                if (!q4_jobs.empty()) {
                    struct RowSlice {
                        size_t   job_idx;
                        uint32_t row0;
                        uint32_t row1;
                        size_t   work_bytes;
                    };
                    constexpr size_t TARGET_SLICE_BYTES = 512u * 1024u;
                    std::vector<RowSlice> slices;
                    slices.reserve(8192);
                    for (size_t ji = 0; ji < q4_jobs.size(); ++ji) {
                        const Q4Job& j = q4_jobs[ji];
                        const size_t src_row_bytes = static_cast<size_t>(j.in_dim) * dtype_size(j.src->dtype);
                        const uint32_t row_tile = static_cast<uint32_t>(
                            std::clamp<size_t>(TARGET_SLICE_BYTES / std::max<size_t>(src_row_bytes, 1u), 16u, 128u));
                        const uint32_t N = j.out_dim;
                        for (uint32_t r0 = 0; r0 < N; r0 += row_tile) {
                            const uint32_t r1 = std::min(N, r0 + row_tile);
                            slices.push_back(RowSlice{ji, r0, r1, static_cast<size_t>(r1 - r0) * src_row_bytes});
                        }
                    }
                    // Longest processing time first: large slices start first, so the last to finish are small.
                    std::stable_sort(slices.begin(), slices.end(), [](const RowSlice& a, const RowSlice& b) {
                        return a.work_bytes > b.work_bytes;
                    });
                    std::atomic<size_t> next_slice{0};
                    std::vector<std::thread> workers;
                    workers.reserve(n_thr);
                    ThreadJoinGuard join_guard{workers};
                    for (unsigned ti = 0; ti < n_thr; ++ti) {
                        workers.emplace_back([&]() {
                            while (true) {
                                size_t si = next_slice.fetch_add(1, std::memory_order_relaxed);
                                if (si >= slices.size()) break;
                                const RowSlice& sl = slices[si];
                                const Q4Job& j = q4_jobs[sl.job_idx];
                                const uint32_t K = j.in_dim;
                                const size_t src_row_bytes = static_cast<size_t>(K) * dtype_size(j.src->dtype);
                                const uint8_t* src_base = shard_base(j.src->shard_idx) + j.src->byte_offset;
                                uint32_t* w_base = reinterpret_cast<uint32_t*>(dst_arena_base + j.w_off);
                                uint16_t* s_base = reinterpret_cast<uint16_t*>(dst_arena_base + j.s_off);
                                uint16_t* b_base = reinterpret_cast<uint16_t*>(dst_arena_base + j.b_off);
                                const uint32_t w_stride = K >> 3;
                                const uint32_t g_stride = K >> 6;
                                for (uint32_t r = sl.row0; r < sl.row1; ++r) {
                                    quantize_generic_row_q4_g64(
                                        src_base + static_cast<size_t>(r) * src_row_bytes,
                                        j.src->dtype,
                                        K,
                                        w_base + static_cast<size_t>(r) * w_stride,
                                        s_base + static_cast<size_t>(r) * g_stride,
                                        b_base + static_cast<size_t>(r) * g_stride
                                    );
                                }
                            }
                        });
                    }
                }
                if (!tile_jobs.empty()) {
                    std::atomic<size_t> next_tj{0};
                    std::vector<std::thread> tworkers;
                    const unsigned tn = std::min<unsigned>(n_thr, static_cast<unsigned>(tile_jobs.size()));
                    tworkers.reserve(tn);
                    ThreadJoinGuard tjoin{tworkers};
                    for (unsigned ti = 0; ti < tn; ++ti) {
                        tworkers.emplace_back([&]() {
                            std::vector<uint32_t> w0, w1;
                            std::vector<uint16_t> s0, b0, s1, b1;
                            auto quant_mat = [&](const RawTensorMeta& rm, uint32_t N, uint32_t K, bool gmajor,
                                                 std::vector<uint32_t>& wv, std::vector<uint16_t>& sv, std::vector<uint16_t>& bv) {
                                const uint32_t ws = K >> 3, gs = K >> 6;
                                wv.resize(static_cast<size_t>(N) * ws);
                                sv.resize(static_cast<size_t>(N) * gs);
                                bv.resize(static_cast<size_t>(N) * gs);
                                const size_t srb = static_cast<size_t>(K) * dtype_size(rm.dtype);
                                const uint8_t* sb = shard_base(rm.shard_idx) + rm.byte_offset;
                                const uint32_t G = N >> 2;
                                for (uint32_t r = 0; r < N; ++r) {
                                    const uint32_t src_r = gmajor ? ((r & 3u) * G + (r >> 2u)) : r;
                                    quantize_generic_row_q4_g64(sb + static_cast<size_t>(src_r) * srb, rm.dtype, K,
                                                                wv.data() + static_cast<size_t>(r) * ws,
                                                                sv.data() + static_cast<size_t>(r) * gs,
                                                                bv.data() + static_cast<size_t>(r) * gs);
                                }
                            };
                            while (true) {
                                const size_t idx = next_tj.fetch_add(1u, std::memory_order_relaxed);
                                if (idx >= tile_jobs.size()) break;
                                const TileJob& tj = tile_jobs[idx];
                                uint8_t* dst_t = dst_arena_base + tj.t_off;
                                if (tj.kind == TileKind::TILE576) {
                                    quant_mat(*tj.src0, tj.out_dim, tj.in_dim, false, w0, s0, b0);
                                    quant_mat(*tj.src1, tj.out_dim, tj.in_dim, false, w1, s1, b1);
                                    TileQ4Cache::repack_tile576(reinterpret_cast<const uint8_t*>(w0.data()),
                                                                reinterpret_cast<const uint8_t*>(s0.data()),
                                                                reinterpret_cast<const uint8_t*>(b0.data()),
                                                                reinterpret_cast<const uint8_t*>(w1.data()),
                                                                reinterpret_cast<const uint8_t*>(s1.data()),
                                                                reinterpret_cast<const uint8_t*>(b1.data()),
                                                                tj.out_dim, tj.in_dim, dst_t);
                                } else {
                                    quant_mat(*tj.src0, tj.out_dim, tj.in_dim, tj.gmajor, w0, s0, b0);
                                    TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(w0.data()),
                                                                reinterpret_cast<const uint8_t*>(s0.data()),
                                                                reinterpret_cast<const uint8_t*>(b0.data()),
                                                                tj.out_dim, tj.in_dim, dst_t);
                                }
                            }
                        });
                    }
                }
            };

            size_t q4_data_offset = 0;
            bool mapped_cache = try_map_q4_cache(cache_path, /*verify_payload=*/true);
            if (mapped_cache) {
                q4_data_offset = kDFlashQ4CacheHeaderBytes;
                q4_mode_label  = "disk-cache MAP_SHARED hit";
            } else {
                // Cache miss: build the file under a unique .tmp.<pid>.<tid>.<seq> name. F_PREALLOCATE reserves the
                // blocks, so writes through the mmap cannot raise SIGBUS on a full disk. After the payload and
                // header: msync, fsync, rename into cache_path. On any failure the arena is built in memory.
                bool built_cache = false;
                if (!cache_dir.empty()) {
                    std::error_code ec_dir;
                    fs::create_directories(cache_dir, ec_dir);
                    if (!ec_dir) {
                        static std::atomic<uint64_t> s_tmp_seq{0};
                        uint64_t tid_u64 = 0;
                        ::pthread_threadid_np(nullptr, &tid_u64);
                        const uint64_t seq_u64 = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
                        std::string tmp_path = cache_path + ".tmp." + std::to_string(::getpid()) + "." +
                                               std::to_string(tid_u64) + "." + std::to_string(seq_u64);
                        int tfd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
                        if (tfd >= 0) {
                            void* tptr = MAP_FAILED;
                            bool renamed_ok = false;
                            struct TmpCacheGuard {
                                int& fd;
                                void*& ptr;
                                size_t len;
                                const std::string& path;
                                bool& renamed;
                                ~TmpCacheGuard() {
                                    if (ptr != MAP_FAILED) { ::munmap(ptr, len); ptr = MAP_FAILED; }
                                    if (fd >= 0) { ::close(fd); fd = -1; }
                                    if (!renamed) { std::error_code ec; fs::remove(path, ec); }
                                }
                            } tmp_guard{tfd, tptr, cache_file_bytes, tmp_path, renamed_ok};

                            bool wr_ok = (cache_file_bytes <= static_cast<size_t>(std::numeric_limits<off_t>::max()));
                            if (wr_ok) {
                                fstore_t fstore{};
                                fstore.fst_flags   = F_ALLOCATECONTIG | F_ALLOCATEALL;
                                fstore.fst_posmode = F_PEOFPOSMODE;
                                fstore.fst_offset  = 0;
                                fstore.fst_length  = static_cast<off_t>(cache_file_bytes);
                                int pa_rc = ::fcntl(tfd, F_PREALLOCATE, &fstore);
                                if (pa_rc != 0) {
                                    fstore.fst_flags = F_ALLOCATEALL;
                                    fstore.fst_bytesalloc = 0;
                                    pa_rc = ::fcntl(tfd, F_PREALLOCATE, &fstore);
                                }
                                wr_ok = (pa_rc == 0) &&
                                        (::ftruncate(tfd, static_cast<off_t>(cache_file_bytes)) == 0);
                            }
                            if (wr_ok) {
                                tptr = ::mmap(nullptr, cache_file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, tfd, 0);
                                if (tptr == MAP_FAILED) wr_ok = false;
                            }
                            if (wr_ok) {
                                uint8_t* tbytes = reinterpret_cast<uint8_t*>(tptr);
                                run_parallel_quantize(tbytes + kDFlashQ4CacheHeaderBytes);
                                const uint64_t payload_hash = compute_arena_payload_hash(
                                    tbytes + kDFlashQ4CacheHeaderBytes, q4_cursor, n_thr);

                                DFlashQ4CacheHeader ch{};
                                static constexpr char kMagic[8] = {'M', 'I', 'D', 'F', 'Q', '4', '\0', '\1'};
                                std::memcpy(ch.magic, kMagic, 8);
                                ch.version           = kDFlashQ4CacheVersion;
                                ch.header_bytes      = static_cast<uint32_t>(kDFlashQ4CacheHeaderBytes);
                                ch.fingerprint       = fingerprint_;
                                ch.source_file_size  = total_source_bytes;
                                ch.source_mtime_sec  = src_mtime_sec;
                                ch.source_mtime_nsec = src_mtime_nsec;
                                ch.arena_bytes       = static_cast<uint64_t>(q4_cursor);
                                ch.num_q4_jobs       = total_job_count;
                                ch.flags             = 0u;
                                ch.layout_hash       = layout_hash;
                                ch.payload_hash      = payload_hash;
                                ch.source_meta_hash  = source_meta_hash;
                                std::memcpy(tbytes, &ch, sizeof(ch));

                                if (::msync(tptr, cache_file_bytes, MS_SYNC) != 0) {
                                    wr_ok = false;
                                }
                            }
                            if (tptr != MAP_FAILED) {
                                ::munmap(tptr, cache_file_bytes);
                                tptr = MAP_FAILED;
                            }
                            if (wr_ok && ::fsync(tfd) != 0) {
                                wr_ok = false;
                            }
                            if (wr_ok) {
                                std::error_code ec_rn;
                                fs::rename(tmp_path, cache_path, ec_rn);
                                if (!ec_rn) {
                                    renamed_ok = true;
                                    // Map from the still-open tfd instead of reopening cache_path, so the
                                    // mapping is the file just written even if the path is replaced meanwhile.
                                    if (try_map_q4_cache_fd(tfd, cache_path, /*verify_payload=*/false)) {
                                        built_cache    = true;
                                        q4_data_offset = kDFlashQ4CacheHeaderBytes;
                                        q4_mode_label  = "disk-cache MAP_SHARED built";
                                    }
                                }
                            }
                            ::close(tfd);
                            tfd = -1;
                        }
                    }
                }

                if (!built_cache) {
                    // Fallback when the cache directory is not writable, F_PREALLOCATE fails or the disk is full.
                    buf_q4_arena_  = ctx.alloc_shared(std::max<size_t>(q4_cursor, 256u));
                    q4_data_offset = 0;
                    uint8_t* q4_dst = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)buf_q4_arena_ contents]);
                    run_parallel_quantize(q4_dst);
                    q4_mode_label = "in-memory alloc_shared";
                }
            }

            // Release the converted source pages (MADV_DONTNEED), except pages that overlap a codebook.
            const ShardRange cb_keep[2] = { pred_pg, succ_pg };
            for (const auto& er : evict_ranges) {
                size_t p_lo = align_up_ps(er.lo);
                size_t p_hi = align_down_ps(er.hi);
                if (p_hi <= p_lo) continue;
                std::vector<std::pair<size_t, size_t>> segs = {{p_lo, p_hi}};
                for (const auto& keep : cb_keep) {
                    if (keep.shard_idx != er.shard_idx || keep.hi <= keep.lo) continue;
                    std::vector<std::pair<size_t, size_t>> next_segs;
                    for (const auto& [s_lo, s_hi] : segs) {
                        if (s_hi <= keep.lo || s_lo >= keep.hi) {
                            next_segs.emplace_back(s_lo, s_hi);
                        } else {
                            if (s_lo < keep.lo) next_segs.emplace_back(s_lo, keep.lo);
                            if (s_hi > keep.hi) next_segs.emplace_back(keep.hi, s_hi);
                        }
                    }
                    segs = std::move(next_segs);
                }
                const uint8_t* sbase = shard_base(er.shard_idx);
                for (const auto& [s_lo, s_hi] : segs) {
                    if (s_hi > s_lo) {
                        ::madvise(const_cast<uint8_t*>(sbase + s_lo), s_hi - s_lo, MADV_DONTNEED);
                    }
                }
            }

            const uint8_t* q4_buf_base = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)buf_q4_arena_ contents]);
            for (const auto& j : q4_jobs) {
                DFlashQ4Weight& d = *j.dst;
                d.out_dim = j.out_dim;
                d.in_dim  = j.in_dim;

                d.w.buffer   = buf_q4_arena_;
                d.w.offset   = q4_data_offset + j.w_off;
                d.w.nbytes   = j.w_bytes;
                d.w.host_ptr = q4_buf_base + d.w.offset;
                d.w.dtype    = DType::U32;
                d.w.shape    = {static_cast<int64_t>(j.out_dim), static_cast<int64_t>(j.in_dim / 8u)};

                d.s.buffer   = buf_q4_arena_;
                d.s.offset   = q4_data_offset + j.s_off;
                d.s.nbytes   = j.sb_bytes;
                d.s.host_ptr = q4_buf_base + d.s.offset;
                d.s.dtype    = DType::BF16;
                d.s.shape    = {static_cast<int64_t>(j.out_dim), static_cast<int64_t>(j.in_dim / 64u)};

                d.b.buffer   = buf_q4_arena_;
                d.b.offset   = q4_data_offset + j.b_off;
                d.b.nbytes   = j.sb_bytes;
                d.b.host_ptr = q4_buf_base + d.b.offset;
                d.b.dtype    = DType::BF16;
                d.b.shape    = {static_cast<int64_t>(j.out_dim), static_cast<int64_t>(j.in_dim / 64u)};
            }
            for (const auto& tj : tile_jobs) {
                DFlashQ4Weight& d = *tj.dst0;
                d.out_dim = tj.out_dim;
                d.in_dim  = tj.in_dim;
                TensorView& tv = tj.gmajor ? d.tile_gmajor : d.tile;
                tv.buffer   = buf_q4_arena_;
                tv.offset   = q4_data_offset + tj.t_off;
                tv.nbytes   = tj.t_bytes;
                tv.host_ptr = q4_buf_base + tv.offset;
                tv.dtype    = DType::U8;
                tv.shape    = {static_cast<int64_t>(tj.out_dim), static_cast<int64_t>(tj.in_dim)};
                if (tj.dst1 != nullptr) {
                    tj.dst1->out_dim = tj.out_dim;
                    tj.dst1->in_dim  = tj.in_dim;
                }
            }
            has_tiled_mlp_ = !tile_jobs.empty();
        }

        gpu_weight_bytes_ = q4_total_bytes + f16_cursor;

        // 5. Touch one byte per page of both codebooks, in parallel, to fault the pages in before first use.
        {
            const ShardRange cb_ranges[2] = { pred_pg, succ_pg };
            std::vector<std::thread> warmers;
            warmers.reserve(n_thr);
            ThreadJoinGuard join_guard{warmers};
            for (unsigned ti = 0; ti < n_thr; ++ti) {
                warmers.emplace_back([&, ti]() {
                    for (const auto& r : cb_ranges) {
                        if (r.hi <= r.lo) continue;
                        const volatile uint8_t* vbase = shard_base(r.shard_idx);
                        const size_t n_pages = (r.hi - r.lo + ps - 1u) / ps;
                        const size_t p0 = (n_pages * ti) / n_thr;
                        const size_t p1 = (n_pages * (ti + 1u)) / n_thr;
                        for (size_t pg = p0; pg < p1; ++pg) {
                            const size_t off = r.lo + pg * ps;
                            if (off < r.hi) (void)vbase[off];
                        }
                    }
                });
            }
        }

        ready_ = true;
        load_time_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "[dflash] Loaded %d-layer DFlash2 drafter (block=%d, win=%d, H=%d, Hq=%d/%d, D=%d, rank=%d, topk=%d) | "
            "Q4=%.1f MiB (%s) + F16=%.1f MiB (codebooks %s) in %.1f ms (%u threads)\n",
            cfg_.num_layers, cfg_.block_size, cfg_.sliding_window, cfg_.hidden_size,
            cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.selector_rank, cfg_.selector_top_k,
            q4_total_bytes / (1024.0 * 1024.0), q4_mode_label, f16_cursor / (1024.0 * 1024.0),
            has_gpu_codebooks() ? "MAP_SHARED GPU+CPU 0B dirty" : "CPU-mmap 0B Metal",
            load_time_ms_, n_thr);
    } catch (...) {
        release_resources();
        throw;
    }
}

void DFlashEngine::release_resources() noexcept {
    // Release the Metal buffer references first. Each no-copy buffer's deallocator holds its
    // DFlashMmapOwner, so ::munmap waits until no TensorView or in-flight MTLCommandBuffer retains a buffer.
    layers_.clear();
    fc_ = DFlashQ4Weight{};
    hidden_norm_ = TensorView{};
    norm_ = TensorView{};
    sel_hidden_proj_ = TensorView{};
    pred_cb_tv_ = TensorView{};
    succ_cb_tv_ = TensorView{};
    cb_sub_bufs_.clear();
    buf_q4_arena_ = nil;
    q4_sub_bufs_.clear();
    buf_f16_arena_ = nil;
    buf_dummy_ = nil;
    q4_mmap_.reset();
    shard_mmaps_.clear();
    pred_cb_bytes_ = nullptr;
    succ_cb_bytes_ = nullptr;
    ready_ = false;
}

DFlashEngine::~DFlashEngine() {
    release_resources();
}

int DFlashEngine::target_capture_slot(int target_layer_idx) const {
    if (target_layer_idx < 0 || static_cast<size_t>(target_layer_idx) >= target_slot_lut_.size()) {
        return -1;
    }
    return target_slot_lut_[static_cast<size_t>(target_layer_idx)];
}

void DFlashEngine::select_greedy(int anchor_token,
                                 const LogitCand* topk_cands,
                                 const uint16_t* sel_h_f16,
                                 int* out_draft_ids,
                                 float repeat_penalty,
                                 float presence_penalty,
                                 const uint32_t* seen_bitset,
                                 size_t seen_bitset_bits,
                                 int cand_k,
                                 int max_pos) const {
    run_candidate_selector(cfg_, pred_cb_bytes_, succ_cb_bytes_, anchor_token,
                           topk_cands, sel_h_f16, false, 0.0f, 0ull,
                           out_draft_ids, nullptr, 0, 1.0f,
                           repeat_penalty, presence_penalty, seen_bitset, seen_bitset_bits,
                           cand_k, max_pos);
}

void DFlashEngine::select_sampled(int anchor_token,
                                  const LogitCand* topk_cands,
                                  const uint16_t* sel_h_f16,
                                  float temperature,
                                  uint64_t seed,
                                  int* out_draft_ids,
                                  DraftDist* out_draft_dists,
                                  int top_k,
                                  float top_p,
                                  float repeat_penalty,
                                  float presence_penalty,
                                  const uint32_t* seen_bitset,
                                  size_t seen_bitset_bits,
                                  int cand_k,
                                  int max_pos) const {
    run_candidate_selector(cfg_, pred_cb_bytes_, succ_cb_bytes_, anchor_token,
                           topk_cands, sel_h_f16, true, temperature, seed,
                           out_draft_ids, out_draft_dists, top_k, top_p,
                           repeat_penalty, presence_penalty, seen_bitset, seen_bitset_bits,
                           cand_k, max_pos);
}

uint32_t DFlashEngine::score_bigram_row(int pred_tok,
                                        int pos,
                                        uint32_t cand_k,
                                        const LogitCand* topk_cands,
                                        const uint16_t* sel_h_f16,
                                        LogitCand* out_sorted) const {
    if (!topk_cands || !out_sorted || cand_k == 0u || cand_k > 32u || pos < 0) return 0u;
    const uint32_t V = static_cast<uint32_t>(cfg_.vocab_size);
    const int R = cfg_.selector_rank;
    const LogitCand* row_c = topk_cands + static_cast<size_t>(pos) * cand_k;
    const bool has_cb = (pred_cb_bytes_ && succ_cb_bytes_ && sel_h_f16 &&
                         pred_tok >= 0 && static_cast<uint32_t>(pred_tok) < V && R > 0 && R <= 1024);
    float scores[32];
    if (has_cb) {
        alignas(16) float v_buf[1024];
        score_bigram_candidates(pred_cb_bytes_, succ_cb_bytes_, static_cast<uint32_t>(pred_tok),
                                pos, static_cast<int>(cand_k), R, V, row_c, sel_h_f16, v_buf, scores);
    } else {
        for (uint32_t k = 0u; k < cand_k; ++k) {
            scores[k] = (row_c[k].id < V && std::isfinite(row_c[k].val))
                ? row_c[k].val
                : -std::numeric_limits<float>::infinity();
        }
    }
    uint32_t n_valid = 0u;
    for (uint32_t k = 0u; k < cand_k; ++k) {
        if (row_c[k].id >= V || !std::isfinite(scores[k])) continue;
        out_sorted[n_valid++] = LogitCand{scores[k], row_c[k].id};
    }
    std::sort(out_sorted, out_sorted + n_valid, [](const LogitCand& a, const LogitCand& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    });
    return n_valid;
}

namespace {

struct DFlashTopKParamsHost {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    uint32_t num_chunks;
};

struct DFlashLmHeadQ4ParamsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K_in;
    uint32_t use_row_map;
    uint32_t vocab_size;
    uint32_t _pad;
};

struct DFlashTopKIndexedParamsHost {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    uint32_t num_chunks;
    uint32_t use_row_map;
    uint32_t vocab_size;
};

struct DFlashLmHeadTopKParamsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K_in;
    uint32_t top_k;
    uint32_t num_tgs;
    uint32_t use_row_map;
    uint32_t vocab_size;
    uint32_t _pad;
};

struct DFlashSelectorParamsHost {
    uint32_t P;
    uint32_t K;
    uint32_t R;
    uint32_t V;
    int32_t  anchor_token;
    uint32_t flags;
    float    temperature;
    uint32_t top_k;
    float    top_p;
    float    repeat_penalty;
    float    presence_penalty;
    uint32_t seen_mask_len;
    uint32_t seed_lo;
    uint32_t seed_hi;
};

struct DFlashKernelProjConvParamsHost {
    uint32_t M;
    uint32_t D;
    uint32_t group_size;
    uint32_t G;
    uint32_t aligned_q4;
    uint32_t _pad;
};

struct DFlashQkvFusedParamsHost {
    uint32_t M;
    uint32_t K_in;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t N_v;
    uint32_t tiles_q;
    uint32_t tiles_k;
    uint32_t tiles_v;
    uint32_t aligned_mask;
    uint32_t _pad;
};

struct DFlashOProjConvParamsHost {
    uint32_t M;
    uint32_t D;
    uint32_t K_in;
    uint32_t group_size;
    uint32_t stage;
    uint32_t num_tiles;
    uint32_t aligned_q4;
    uint32_t _pad;
};

struct DFlashSkConvAddParamsHost {
    uint32_t M;
    uint32_t D;
    uint32_t group_size;
    uint32_t stage;
    uint32_t sk;
    uint32_t num_tiles;
};

struct DFlashRmsNormApplyParamsHost {
    uint32_t M;
    uint32_t D;
    uint32_t num_tiles;
    uint32_t norm_row_start;
    float    eps;
    uint32_t _pad;
};

static_assert(sizeof(LogitCand) == 8u, "LogitCand must be 8 bytes (ABI match with DFlashLogitCand)");
static_assert(sizeof(DraftDist) == 2080u, "DraftDist must be 2080 bytes (ABI match with DFlashDraftDist)");
static_assert(offsetof(DraftDist, count) == 0u, "DraftDist::count ABI mismatch");
static_assert(offsetof(DraftDist, sampled_id) == 4u, "DraftDist::sampled_id ABI mismatch");
static_assert(offsetof(DraftDist, sampled_q) == 8u, "DraftDist::sampled_q ABI mismatch");
static_assert(offsetof(DraftDist, q_top1) == 12u, "DraftDist::q_top1 ABI mismatch");
static_assert(offsetof(DraftDist, alt_id) == 16u, "DraftDist::alt_id ABI mismatch");
static_assert(offsetof(DraftDist, alt_count) == 28u, "DraftDist::alt_count ABI mismatch");
static_assert(offsetof(DraftDist, cands) == 32u, "DraftDist::cands ABI mismatch");

} // namespace

uint32_t DFlashEngine::recommended_lmhead_tgs(uint32_t v_eff, uint32_t top_k,
                                              uint32_t max_part_chunks, int gpu_cores) {
    if (v_eff == 0u || top_k == 0u) return 1u;
    const uint32_t total_tiles = (v_eff + 31u) >> 5;
    // dflash_lmhead_topk16_p2 merges any number of partial lists, so the threadgroup count is capped
    // only by the tile count and by max_part_chunks.
    const uint32_t hard_cap = std::min(total_tiles, std::max(1u, max_part_chunks));
    const uint32_t cores = static_cast<uint32_t>(std::max(1, gpu_cores));
    const uint32_t wave = cores * 2u; // assumes two threadgroups per core (11,264 bytes of threadgroup memory each)
    if (hard_cap < cores) return std::max(1u, hard_cap);
    if (hard_cap < wave)  return std::max(1u, (hard_cap / cores) * cores);

    const uint32_t max_w = hard_cap / wave;
    uint32_t best_tgs = wave;
    uint64_t best_cost = UINT64_MAX;
    for (uint32_t w = 1u; w <= max_w; ++w) {
        const uint32_t tgs = w * wave;
        const uint32_t max_tiles_per_tg = (total_tiles + tgs - 1u) / tgs;
        const uint64_t cost = static_cast<uint64_t>(w) * static_cast<uint64_t>(max_tiles_per_tg);
        if (cost < best_cost || (cost == best_cost && w <= 4u)) {
            best_cost = cost;
            best_tgs  = tgs;
        }
    }
    return std::max(1u, best_tgs);
}

void DFlashEngine::encode_kernel_proj_conv_prep(id enc_id,
                                                id pso_kp_conv,
                                                const DFlashQ4Weight& kernel_proj,
                                                const TensorView& base_kernel,
                                                id x_f16_buf, size_t x_f16_off,
                                                id dyn_f32_buf, size_t dyn_f32_off,
                                                id y_f16_buf, size_t y_f16_off,
                                                uint32_t M) const {
    if (!enc_id || !pso_kp_conv || !kernel_proj.w.buffer || !kernel_proj.s.buffer || !kernel_proj.b.buffer ||
        !base_kernel.buffer || !x_f16_buf || !dyn_f32_buf || !y_f16_buf) {
        throw std::runtime_error("DFlashEngine::encode_kernel_proj_conv_prep: null encoder, pipeline, weight, or buffer");
    }
    const uint32_t D  = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t gs = static_cast<uint32_t>(cfg_.conv_group_size);
    const uint32_t G  = D / gs;
    if (M == 0u || M > 8u || cfg_.conv_kernel_size != 2 || G == 0u ||
        kernel_proj.out_dim != 4u * G || kernel_proj.in_dim != D) {
        throw std::runtime_error("DFlashEngine::encode_kernel_proj_conv_prep: invalid M/conv dims");
    }

    const uint32_t aligned_q4 =
        ((kernel_proj.w.offset & 7u) == 0u && (kernel_proj.s.offset & 1u) == 0u && (kernel_proj.b.offset & 1u) == 0u) ? 1u : 0u;
    DFlashKernelProjConvParamsHost kp{ M, D, gs, G, aligned_q4, 0u };

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kp_conv];
    bind_buffers(enc, {kernel_proj.w, kernel_proj.s, kernel_proj.b, base_kernel, {x_f16_buf, x_f16_off},
                       {dyn_f32_buf, dyn_f32_off}, {y_f16_buf, y_f16_off}});
    [enc setBytes:&kp length:sizeof(kp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((G + 1u) >> 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void DFlashEngine::encode_qkv_fused(id enc_id,
                                    id pso_qkv_fused,
                                    const DFlashQ4Weight* q_proj,
                                    const DFlashQ4Weight& k_proj,
                                    const DFlashQ4Weight& v_proj,
                                    id x_f16_buf, size_t x_f16_off,
                                    id yq_f32_buf, size_t yq_off,
                                    id yk_f32_buf, size_t yk_off,
                                    id yv_f32_buf, size_t yv_off,
                                    uint32_t M,
                                    bool trailing_barrier) const {
    if (!enc_id || !pso_qkv_fused ||
        !k_proj.w.buffer || !k_proj.s.buffer || !k_proj.b.buffer ||
        !v_proj.w.buffer || !v_proj.s.buffer || !v_proj.b.buffer ||
        !x_f16_buf || !yk_f32_buf || !yv_f32_buf) {
        throw std::runtime_error("DFlashEngine::encode_qkv_fused: null encoder, pipeline, weight, or buffer");
    }
    if (q_proj != nullptr && (!q_proj->w.buffer || !q_proj->s.buffer || !q_proj->b.buffer || !yq_f32_buf)) {
        throw std::runtime_error("DFlashEngine::encode_qkv_fused: null Q weight or output buffer");
    }
    const uint32_t K_in = k_proj.in_dim;
    if (M == 0u || K_in == 0u || (K_in & 63u) != 0u || v_proj.in_dim != K_in ||
        (q_proj != nullptr && q_proj->in_dim != K_in)) {
        throw std::runtime_error("DFlashEngine::encode_qkv_fused: invalid M or mismatched/unaligned K_in");
    }

    const uint32_t N_q = q_proj ? q_proj->out_dim : 0u;
    const uint32_t N_k = k_proj.out_dim;
    const uint32_t N_v = v_proj.out_dim;
    const uint32_t tiles_q = (N_q + 31u) >> 5;
    const uint32_t tiles_k = (N_k + 31u) >> 5;
    const uint32_t tiles_v = (N_v + 31u) >> 5;
    const uint32_t total_tiles = tiles_q + tiles_k + tiles_v;
    if (total_tiles == 0u) return;

    auto is_aligned_q4 = [](const DFlashQ4Weight& w) -> bool {
        return (w.w.offset & 7u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u;
    };
    uint32_t aligned_mask = 0u;
    if (q_proj != nullptr && is_aligned_q4(*q_proj)) aligned_mask |= 1u;
    if (is_aligned_q4(k_proj)) aligned_mask |= 2u;
    if (is_aligned_q4(v_proj)) aligned_mask |= 4u;

    const DFlashQ4Weight& q_bind = q_proj ? *q_proj : k_proj;
    id<MTLBuffer> yq_bind_buf = (id<MTLBuffer>)(q_proj ? yq_f32_buf : buf_dummy_);

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qkv_fused];
    bind_buffers(enc, {q_bind.w, q_bind.s, q_bind.b, k_proj.w, k_proj.s, k_proj.b, v_proj.w, v_proj.s, v_proj.b});

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min(8u, M - m0);
        DFlashQkvFusedParamsHost qp{
            mb, K_in, N_q, N_k, N_v, tiles_q, tiles_k, tiles_v, aligned_mask, 0u
        };
        bind_buffers(enc, {
            {x_f16_buf, x_f16_off + static_cast<size_t>(m0) * K_in * sizeof(uint16_t)},
            {yq_bind_buf, q_proj ? (yq_off + static_cast<size_t>(m0) * N_q * sizeof(float)) : 0u},
            {yk_f32_buf, yk_off + static_cast<size_t>(m0) * N_k * sizeof(float)},
            {yv_f32_buf, yv_off + static_cast<size_t>(m0) * N_v * sizeof(float)},
        }, 9);
        [enc setBytes:&qp length:sizeof(qp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(total_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (trailing_barrier && enc.dispatchType == MTLDispatchTypeConcurrent)
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void DFlashEngine::encode_o_proj_conv_fin_norm(id enc_id,
                                               id pso_oproj_conv,
                                               id pso_norm_apply,
                                               const DFlashQ4Weight& o_proj,
                                               const TensorView& base_kernel,
                                               const TensorView& next_norm_w,
                                               id attn_out_f16_buf, size_t attn_out_off,
                                               id dyn_f32_buf, size_t dyn_off,
                                               id h_f32_buf, size_t h_off,
                                               id part_sq_buf, size_t part_sq_off,
                                               id y_f16_buf, size_t y_off,
                                               uint32_t M,
                                               uint32_t norm_row_start) const {
    if (!enc_id || !pso_oproj_conv || !pso_norm_apply ||
        !o_proj.w.buffer || !o_proj.s.buffer || !o_proj.b.buffer ||
        !base_kernel.buffer || !next_norm_w.buffer ||
        !attn_out_f16_buf || !dyn_f32_buf || !h_f32_buf || !part_sq_buf || !y_f16_buf) {
        throw std::runtime_error("DFlashEngine::encode_o_proj_conv_fin_norm: null encoder, pipeline, weight, or buffer");
    }
    const uint32_t D  = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t gs = static_cast<uint32_t>(cfg_.conv_group_size);
    if (M == 0u || M > 8u || cfg_.conv_kernel_size != 2 || norm_row_start > M ||
        o_proj.out_dim != D || o_proj.in_dim == 0u || (o_proj.in_dim & 63u) != 0u) {
        throw std::runtime_error("DFlashEngine::encode_o_proj_conv_fin_norm: invalid M/dims/norm_row_start");
    }
    const uint32_t num_tiles = (D + 31u) >> 5;
    const uint32_t aligned_q4 =
        ((o_proj.w.offset & 7u) == 0u && (o_proj.s.offset & 1u) == 0u && (o_proj.b.offset & 1u) == 0u) ? 1u : 0u;

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    DFlashOProjConvParamsHost p1{ M, D, o_proj.in_dim, gs, 1u, num_tiles, aligned_q4, 0u };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_oproj_conv];
    bind_buffers(enc, {o_proj.w, o_proj.s, o_proj.b, {attn_out_f16_buf, attn_out_off}, {dyn_f32_buf, dyn_off},
                       base_kernel, {h_f32_buf, h_off}, {part_sq_buf, part_sq_off}});
    [enc setBytes:&p1 length:sizeof(p1) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (norm_row_start < M) {
        DFlashRmsNormApplyParamsHost p2{ M, D, num_tiles, norm_row_start, cfg_.rms_eps, 0u };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_norm_apply];
        bind_buffers(enc, {{h_f32_buf, h_off}, {part_sq_buf, part_sq_off}, next_norm_w, {y_f16_buf, y_off}});
        [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) >> 8, M - norm_row_start, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void DFlashEngine::encode_sk_reduce_conv_fin_norm(id enc_id,
                                                  id pso_sk_conv,
                                                  id pso_norm_apply,
                                                  const TensorView& base_kernel,
                                                  const TensorView& next_norm_w,
                                                  id part_y_buf, size_t part_y_off,
                                                  id dyn_f32_buf, size_t dyn_off,
                                                  id h_f32_buf, size_t h_off,
                                                  id part_sq_buf, size_t part_sq_off,
                                                  id y_f16_buf, size_t y_off,
                                                  uint32_t M,
                                                  uint32_t sk,
                                                  uint32_t norm_row_start) const {
    if (!enc_id || !pso_sk_conv || !pso_norm_apply ||
        !base_kernel.buffer || !next_norm_w.buffer ||
        !part_y_buf || !dyn_f32_buf || !h_f32_buf || !part_sq_buf || !y_f16_buf) {
        throw std::runtime_error("DFlashEngine::encode_sk_reduce_conv_fin_norm: null encoder, pipeline, weight, or buffer");
    }
    const uint32_t D  = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t gs = static_cast<uint32_t>(cfg_.conv_group_size);
    if (M == 0u || M > 8u || sk == 0u || cfg_.conv_kernel_size != 2 || norm_row_start > M) {
        throw std::runtime_error("DFlashEngine::encode_sk_reduce_conv_fin_norm: invalid M/sk/norm_row_start");
    }
    const uint32_t num_tiles = (D + 31u) >> 5;

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    DFlashSkConvAddParamsHost p1{ M, D, gs, 1u, sk, num_tiles };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sk_conv];
    bind_buffers(enc, {{part_y_buf, part_y_off}, {h_f32_buf, h_off}, {part_sq_buf, part_sq_off},
                       {dyn_f32_buf, dyn_off}, base_kernel});
    [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (norm_row_start < M) {
        DFlashRmsNormApplyParamsHost p2{ M, D, num_tiles, norm_row_start, cfg_.rms_eps, 0u };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_norm_apply];
        bind_buffers(enc, {{h_f32_buf, h_off}, {part_sq_buf, part_sq_off}, next_norm_w, {y_f16_buf, y_off}});
        [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) >> 8, M - norm_row_start, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void DFlashEngine::encode_sk_reduce_rmsnorm(id enc_id,
                                            id pso_sk_sq,
                                            id pso_norm_apply,
                                            const TensorView& norm_w,
                                            id part_y_buf, size_t part_y_off,
                                            id tmp_h_f32_buf, size_t tmp_h_off,
                                            id part_sq_buf, size_t part_sq_off,
                                            id y_f16_buf, size_t y_off,
                                            uint32_t M,
                                            uint32_t sk) const {
    if (!enc_id || !pso_sk_sq || !pso_norm_apply || !norm_w.buffer ||
        !part_y_buf || !tmp_h_f32_buf || !part_sq_buf || !y_f16_buf) {
        throw std::runtime_error("DFlashEngine::encode_sk_reduce_rmsnorm: null encoder, pipeline, weight, or buffer");
    }
    if (M == 0u || sk == 0u) {
        throw std::runtime_error("DFlashEngine::encode_sk_reduce_rmsnorm: invalid M or sk");
    }
    const uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t num_tiles = (D + 31u) >> 5;

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    DFlashSkConvAddParamsHost p1{ M, D, 1u, 0u, sk, num_tiles };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sk_sq];
    bind_buffers(enc, {{part_y_buf, part_y_off}, {tmp_h_f32_buf, tmp_h_off}, {part_sq_buf, part_sq_off}});
    [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(num_tiles, (M + 7u) >> 3, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    DFlashRmsNormApplyParamsHost p2{ M, D, num_tiles, 0u, cfg_.rms_eps, 0u };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_norm_apply];
    bind_buffers(enc, {{tmp_h_f32_buf, tmp_h_off}, {part_sq_buf, part_sq_off}, norm_w, {y_f16_buf, y_off}});
    [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((D + 255u) >> 8, M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void DFlashEngine::encode_lmhead_topk_fast(id enc_id,
                                           id pso_lmhead_q4,
                                           id pso_topk_p1_indexed,
                                           id pso_topk_p2,
                                           const TensorView& lm_w,
                                           const TensorView& lm_s,
                                           const TensorView& lm_b,
                                           const DFlashGpuLmHeadArgs& args) const {
    if (!enc_id || !pso_lmhead_q4 || !pso_topk_p1_indexed || !pso_topk_p2 ||
        !lm_w.buffer || !lm_s.buffer || !lm_b.buffer ||
        !args.x_f16_buf || !args.logits_buf || !args.part_cands_buf || !args.out_cands_buf) {
        throw std::runtime_error("DFlashEngine::encode_lmhead_topk_fast: null encoder, pipeline, weight, or scratch buffer");
    }
    const uint32_t M = args.num_rows ? args.num_rows : static_cast<uint32_t>(cfg_.block_size - 1);
    const uint32_t V_full = static_cast<uint32_t>(cfg_.vocab_size);
    const uint32_t V_eff = args.v_eff ? std::min(args.v_eff, V_full) : V_full;
    const uint32_t K = args.top_k ? args.top_k : static_cast<uint32_t>(cfg_.selector_top_k);
    const uint32_t num_chunks = (V_eff + 2047u) >> 11;
    if (M == 0u || M > 64u || K == 0u || K > 32u || V_eff == 0u ||
        args.max_part_chunks == 0u || num_chunks > args.max_part_chunks) {
        throw std::runtime_error("DFlashEngine::encode_lmhead_topk_fast: invalid M/K/V_eff/part_chunks");
    }
    const uint32_t fc_k1 = lookup_pso_topk(pso_topk_p1_indexed);
    const uint32_t fc_k2 = lookup_pso_topk(pso_topk_p2);
    if ((fc_k1 != 0u && K != fc_k1) || (fc_k2 != 0u && K != fc_k2)) {
        throw std::runtime_error("DFlashEngine::encode_lmhead_topk_fast: top_k does not match specialized pipeline FC_TOP_K");
    }

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    id<MTLBuffer> rmap_buf = (id<MTLBuffer>)(args.row_map_buf ? args.row_map_buf : buf_dummy_);
    const size_t  rmap_off = args.row_map_buf ? args.row_map_off : 0u;
    const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t aligned_q4 =
        ((lm_w.offset & 7u) == 0u && (lm_s.offset & 1u) == 0u && (lm_b.offset & 1u) == 0u) ? 1u : 0u;

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min(8u, M - m0);
        const size_t x_off_m = args.x_f16_off + static_cast<size_t>(m0) * H * sizeof(uint16_t);
        const size_t out_off_m = args.out_cands_off + static_cast<size_t>(m0) * K * sizeof(LogitCand);

        DFlashLmHeadQ4ParamsHost qp{
            mb, V_eff, H, args.row_map_buf ? 1u : 0u, V_full, aligned_q4
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_lmhead_q4];
        bind_buffers(enc, {lm_w, lm_s, lm_b, {args.x_f16_buf, x_off_m}, {rmap_buf, rmap_off},
                           {args.logits_buf, args.logits_off}});
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((V_eff + 31u) >> 5, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        DFlashTopKIndexedParamsHost p1{ mb, V_eff, K, num_chunks, args.row_map_buf ? 1u : 0u, V_full };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_topk_p1_indexed];
        bind_buffers(enc, {{args.logits_buf, args.logits_off}, {rmap_buf, rmap_off},
                           {args.part_cands_buf, args.part_cands_off}});
        [enc setBytes:&p1 length:sizeof(p1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_chunks, mb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        DFlashTopKParamsHost p2{ mb, V_eff, K, num_chunks };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_topk_p2];
        bind_buffers(enc, {{args.part_cands_buf, args.part_cands_off}, {args.out_cands_buf, out_off_m}});
        [enc setBytes:&p2 length:sizeof(p2) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, mb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void DFlashEngine::encode_lmhead_topk(id enc_id,
                                      id pso_q4_topk_p1,
                                      id pso_topk_p2,
                                      const TensorView& lm_w,
                                      const TensorView& lm_s,
                                      const TensorView& lm_b,
                                      const DFlashGpuLmHeadArgs& args,
                                      int gpu_cores) const {
    if (!enc_id || !pso_q4_topk_p1 || !pso_topk_p2 ||
        !lm_w.buffer || !lm_s.buffer || !lm_b.buffer ||
        !args.x_f16_buf || !args.part_cands_buf || !args.out_cands_buf) {
        throw std::runtime_error("DFlashEngine::encode_lmhead_topk: null encoder, pipeline, weight, or scratch buffer");
    }
    const uint32_t M = args.num_rows ? args.num_rows : static_cast<uint32_t>(cfg_.block_size - 1);
    const uint32_t V_full = static_cast<uint32_t>(cfg_.vocab_size);
    const uint32_t V_eff = args.v_eff ? std::min(args.v_eff, V_full) : V_full;
    const uint32_t K = args.top_k ? args.top_k : static_cast<uint32_t>(cfg_.selector_top_k);
    if (M == 0u || M > 64u || K == 0u || K > 32u || V_eff == 0u || args.max_part_chunks == 0u) {
        throw std::runtime_error("DFlashEngine::encode_lmhead_topk: invalid M/K/V_eff/max_part_chunks");
    }
    const uint32_t fc_k1 = lookup_pso_topk(pso_q4_topk_p1);
    const uint32_t fc_k2 = lookup_pso_topk(pso_topk_p2);
    if ((fc_k1 != 0u && K != fc_k1) || (fc_k2 != 0u && K != fc_k2)) {
        throw std::runtime_error("DFlashEngine::encode_lmhead_topk: top_k does not match specialized pipeline FC_TOP_K");
    }
    const uint32_t num_tgs = recommended_lmhead_tgs(V_eff, K, args.max_part_chunks, gpu_cores);
    const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t aligned_q4 =
        ((lm_w.offset & 7u) == 0u && (lm_s.offset & 1u) == 0u && (lm_b.offset & 1u) == 0u) ? 1u : 0u;
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min(8u, M - m0);
        const size_t x_off_m = args.x_f16_off + static_cast<size_t>(m0) * H * sizeof(uint16_t);
        const size_t out_off_m = args.out_cands_off + static_cast<size_t>(m0) * K * sizeof(LogitCand);
        DFlashLmHeadTopKParamsHost p1{
            mb, V_eff, H, K,
            num_tgs, args.row_map_buf ? 1u : 0u, V_full, aligned_q4
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q4_topk_p1];
        bind_buffers(enc, {lm_w, lm_s, lm_b, {args.x_f16_buf, x_off_m}});
        [enc setBuffer:(id<MTLBuffer>)(args.row_map_buf ? args.row_map_buf : buf_dummy_)
                offset:args.row_map_buf ? args.row_map_off : 0u atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)args.part_cands_buf offset:args.part_cands_off atIndex:5];
        [enc setBytes:&p1 length:sizeof(p1) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        DFlashTopKParamsHost p2{ mb, V_eff, K, num_tgs };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_topk_p2];
        bind_buffers(enc, {{args.part_cands_buf, args.part_cands_off}, {args.out_cands_buf, out_off_m}});
        [enc setBytes:&p2 length:sizeof(p2) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, mb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void DFlashEngine::encode_candidate_select(id enc_id,
                                           id pso_select,
                                           const DFlashGpuSelectArgs& args,
                                           bool trailing_barrier) const {
    if (!enc_id || !pso_select ||
        !args.topk_cands_buf || !args.sel_h_f16_buf || !args.out_token_ids_buf) {
        throw std::runtime_error("DFlashEngine::encode_candidate_select: null encoder, pipeline, or required buffer");
    }
    if (!has_gpu_codebooks()) {
        throw std::runtime_error("DFlashEngine::encode_candidate_select: GPU codebook buffers unavailable");
    }

    const uint32_t P = args.num_pos ? std::min<uint32_t>(args.num_pos, static_cast<uint32_t>(cfg_.block_size - 1))
                                    : static_cast<uint32_t>(cfg_.block_size - 1);
    const uint32_t K = args.cand_k ? args.cand_k : static_cast<uint32_t>(cfg_.selector_top_k);
    const uint32_t R = static_cast<uint32_t>(cfg_.selector_rank);
    const uint32_t V = static_cast<uint32_t>(cfg_.vocab_size);
    if (P == 0u || P > 32u || K == 0u || K > 32u || R == 0u || V == 0u) {
        throw std::runtime_error("DFlashEngine::encode_candidate_select: invalid P/K/R/V bounds");
    }
    const uint32_t fc_k = lookup_pso_topk(pso_select);
    if (fc_k != 0u && K != fc_k) {
        throw std::runtime_error("DFlashEngine::encode_candidate_select: cand_k does not match specialized pipeline FC_TOP_K");
    }

    uint32_t flags = 0u;
    if (args.sampled && std::isfinite(args.temperature) && args.temperature > 0.0f) flags |= 1u;
    if (args.write_anchor_at_0)                  flags |= 2u;
    if (args.out_draft_dists_buf != nil)         flags |= 4u;
    if (args.seen_mask_buf != nil && args.seen_mask_len > 0u) flags |= 8u;

    DFlashSelectorParamsHost sp{};
    sp.P                = P;
    sp.K                = K;
    sp.R                = R;
    sp.V                = V;
    sp.anchor_token     = static_cast<int32_t>(args.anchor_token);
    sp.flags            = flags;
    sp.temperature      = args.temperature;
    sp.top_k            = (args.top_k > 0) ? static_cast<uint32_t>(args.top_k) : 0u;
    sp.top_p            = args.top_p;
    sp.repeat_penalty   = args.repeat_penalty;
    sp.presence_penalty = args.presence_penalty;
    sp.seen_mask_len    = args.seen_mask_buf ? args.seen_mask_len : 0u;
    sp.seed_lo          = static_cast<uint32_t>(args.seed & 0xFFFFFFFFull);
    sp.seed_hi          = static_cast<uint32_t>(args.seed >> 32);

    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)pso_select;
    const uint32_t max_tg = static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
    const uint32_t desired_tg = (K > 16u) ? 1024u : 512u;
    const uint32_t want_tg = std::min<uint32_t>(desired_tg, max_tg & ~31u);
    const uint32_t tg_threads = std::max<uint32_t>(32u, want_tg);

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:pso];
    bind_buffers(enc, {pred_cb_tv_, succ_cb_tv_, {args.topk_cands_buf, args.topk_cands_off},
                       {args.sel_h_f16_buf, args.sel_h_f16_off}});
    [enc setBuffer:(id<MTLBuffer>)(args.seen_mask_buf ? args.seen_mask_buf : buf_dummy_)
            offset:args.seen_mask_buf ? args.seen_mask_off : 0u atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)args.out_token_ids_buf offset:args.out_token_ids_off atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)(args.out_draft_dists_buf ? args.out_draft_dists_buf : buf_dummy_)
            offset:args.out_draft_dists_buf ? args.out_draft_dists_off : 0u atIndex:6];
    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    if (trailing_barrier && enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

DFlashPipelines DFlashEngine::build_pipelines(MetalContext& ctx,
                                              const TensorView& lm_head_w,
                                              const TensorView& lm_head_s,
                                              const TensorView& lm_head_b,
                                              uint32_t sel_top_k,
                                              uint32_t lmh_quant_scheme) const {
    if (!ready_) {
        throw std::runtime_error("DFlashEngine::build_pipelines: engine not ready");
    }
    const uint32_t H     = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t I     = static_cast<uint32_t>(cfg_.intermediate_size);
    const uint32_t Hq    = static_cast<uint32_t>(cfg_.num_heads);
    const uint32_t Hkv   = static_cast<uint32_t>(cfg_.num_kv_heads);
    const uint32_t Dh    = static_cast<uint32_t>(cfg_.head_dim);
    const uint32_t gs    = static_cast<uint32_t>(cfg_.conv_group_size);
    const uint32_t win   = static_cast<uint32_t>(cfg_.sliding_window);
    const uint32_t ntgt  = static_cast<uint32_t>(cfg_.target_layer_ids.size());
    const uint32_t R     = static_cast<uint32_t>(cfg_.selector_rank);
    const uint32_t top_k = std::clamp<uint32_t>(
        sel_top_k ? sel_top_k : static_cast<uint32_t>(cfg_.selector_top_k), 1u, 32u);

    if (H == 0u || (H & 63u) != 0u || H > 8192u || gs == 0u || (gs & 3u) != 0u || (H % gs) != 0u ||
        Dh != 128u || Hq == 0u || Hkv == 0u || (Hq % Hkv) != 0u || ((Hq * Dh) & 63u) != 0u ||
        win == 0u || ntgt == 0u || R == 0u) {
        throw std::runtime_error("DFlashEngine::build_pipelines: unsupported drafter dimensions");
    }

    auto a8 = [](const DFlashQ4Weight& w) {
        return (w.w.offset & 7u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u;
    };
    bool kp_a8 = true, qkv_a8 = true, kv_a8 = true, o_a8 = true;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
        kp_a8  = kp_a8  && a8(dl.attn_kernel_proj) && a8(dl.mlp_kernel_proj);
        kv_a8  = kv_a8  && a8(dl.k_proj) && a8(dl.v_proj);
        qkv_a8 = qkv_a8 && a8(dl.q_proj) && a8(dl.k_proj) && a8(dl.v_proj);
        o_a8   = o_a8   && a8(dl.o_proj);
    }
    const bool lmh_a8 = (lm_head_w.offset & 7u) == 0u && (lm_head_s.offset & 1u) == 0u && (lm_head_b.offset & 1u) == 0u;
    const bool lmh_al = (lmh_quant_scheme == 2u)
        ? ((lm_head_w.offset & 15u) == 0u && (lm_head_s.offset & 1u) == 0u && (lm_head_b.offset & 1u) == 0u)
        : lmh_a8;

    DFlashPipelines p{};
    p.fc_sk   = (ntgt * H >= 12288u) ? 8u : 2u;
    p.down_sk = (I >= 12288u) ? 8u : 2u;

    const uint32_t Nq  = Hq * Dh;
    const uint32_t Nkv = Hkv * Dh;
    const auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "dflash_m30.metallib");
        if (!lib) {
            throw std::runtime_error("DFlashEngine::build_pipelines: failed to load dflash_m30.metallib");
        }
        auto mk = [&](const char* fn,
                      const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                      const std::vector<std::pair<uint32_t, bool>>& bools = {},
                      PipelineHints hints = PipelineHints{true, 0u, 0u}) -> id {
            return MetalContext::pipeline_fc_cached(dev, "dflash", lib, fn, u32s, bools, hints);
        };

        const PipelineHints h_tg32{true, 0u, 0u};
        const PipelineHints h_threads{false, 0u, 0u};
        const PipelineHints h_q4 = PipelineHints::q4_weights(/*tg_mult32=*/true);
        const PipelineHints h_qkv = PipelineHints::immutable_buffers(0x1FFu, /*tg_mult32=*/true);
        const PipelineHints h_t288_kp  = PipelineHints::immutable_buffers(0x3u, /*tg_mult32=*/true);
        const PipelineHints h_t288_qkv = PipelineHints::immutable_buffers(0x7u, /*tg_mult32=*/true);
        const PipelineHints h_t288_o   = PipelineHints::immutable_buffers(0x21u, /*tg_mult32=*/true);

        p.rmsnorm       = mk("dflash_sk_reduce_rmsnorm_f16", {{fc::FC_DIM_D, H}, {fc::FC_SPLIT_K, 1u}}, {}, h_tg32);
        p.rms_apply     = mk("dflash_rmsnorm_apply_f16", {{fc::FC_DIM_D, H}}, {}, h_tg32);
        p.sk_sq_2       = mk("dflash_sk_reduce_conv_fin_add_p1",
                             {{fc::FC_DIM_D, H}, {fc::FC_SPLIT_K, 2u}}, {{fc::FC_ADD_RESIDUAL, false}}, h_tg32);
        p.sk_sq_fc      = (p.fc_sk == 2u) ? p.sk_sq_2
                                          : mk("dflash_sk_reduce_conv_fin_add_p1",
                                               {{fc::FC_DIM_D, H}, {fc::FC_SPLIT_K, p.fc_sk}},
                                               {{fc::FC_ADD_RESIDUAL, false}}, h_tg32);
        p.sk_conv_add   = mk("dflash_sk_reduce_conv_fin_add_p1",
                             {{fc::FC_DIM_D, H}, {fc::FC_CONV_WIDTH, gs}, {fc::FC_SPLIT_K, p.down_sk}},
                             {{fc::FC_ADD_RESIDUAL, true}}, h_tg32);
        p.sk_rmsnorm_2  = mk("dflash_sk_reduce_rmsnorm_f16", {{fc::FC_DIM_D, H}, {fc::FC_SPLIT_K, 2u}}, {}, h_tg32);
        p.sk_rmsnorm_fc = (p.fc_sk == 2u) ? p.sk_rmsnorm_2
                                          : mk("dflash_sk_reduce_rmsnorm_f16", {{fc::FC_DIM_D, H}, {fc::FC_SPLIT_K, p.fc_sk}}, {}, h_tg32);
        p.conv_fin_norm = mk("dflash_sk_reduce_conv_fin_norm_f16",
                             {{fc::FC_DIM_D, H}, {fc::FC_CONV_WIDTH, gs}, {fc::FC_SPLIT_K, 1u}}, {}, h_tg32);
        p.sk_conv_fin_norm = mk("dflash_sk_reduce_conv_fin_norm_f16",
                                {{fc::FC_DIM_D, H}, {fc::FC_CONV_WIDTH, gs}, {fc::FC_SPLIT_K, p.down_sk}}, {}, h_tg32);
        p.qkv_prep_batch = mk("dflash_qkv_prep_batch",
                              {{fc::FC_NUM_Q_HEADS, Hq}, {fc::FC_NUM_KV_HEADS, Hkv}, {fc::FC_RING_WINDOW, 0u}}, {}, h_tg32);
        p.qkv_prep       = p.qkv_prep_batch;
        p.kv_write       = mk("dflash_qkv_prep_batch",
                              {{fc::FC_NUM_Q_HEADS, 0u}, {fc::FC_NUM_KV_HEADS, Hkv}, {fc::FC_RING_WINDOW, win}}, {}, h_tg32);
        p.capture       = mk("dflash_capture_hidden", {{fc::FC_DIM_D, H}, {fc::FC_DF_TARGETS, ntgt}}, {}, h_threads);
        p.capture_f16   = mk("dflash_capture_hidden_f16", {{fc::FC_DIM_D, H}, {fc::FC_DF_TARGETS, ntgt}}, {}, h_threads);
        p.hidden_proj   = mk("dflash_hidden_proj_f16", {{fc::FC_DIM_N, R}, {fc::FC_DIM_D, H}}, {}, h_tg32);
        p.topk_p2       = mk("dflash_lmhead_topk16_p2", {{fc::FC_TOP_K, top_k}}, {}, h_tg32);
        p.kp_conv       = mk("dflash_kernel_proj_conv_prep_f16",
                             {{fc::FC_DIM_D, H}, {fc::FC_CONV_WIDTH, gs}}, {{fc::FC_ALIGNED16, kp_a8}}, h_q4);
        p.qkv_fused     = mk("dflash_qkv_fused_q4_f16x",
                             {{fc::FC_DIM_K, H}, {fc::FC_DIM_N, Nq}, {fc::FC_DIM_INTER, Nkv}},
                             {{fc::FC_ALIGNED16, qkv_a8}}, h_qkv);
        p.kv_fused      = mk("dflash_qkv_fused_q4_f16x",
                             {{fc::FC_DIM_K, H}, {fc::FC_DIM_N, 0u}, {fc::FC_DIM_INTER, Nkv}},
                             {{fc::FC_ALIGNED16, kv_a8}}, h_qkv);
        p.oproj_conv    = mk("dflash_o_proj_conv_fin_add_f16x",
                             {{fc::FC_DIM_D, H}, {fc::FC_DIM_K, Nq}, {fc::FC_CONV_WIDTH, gs}},
                             {{fc::FC_ALIGNED16, o_a8}, {fc::FC_ACT_F16, false}}, h_q4);
        p.kp_conv_t288  = mk("dflash_kernel_proj_t288_conv_prep_f16",
                             {{fc::FC_DIM_D, H}, {fc::FC_CONV_WIDTH, gs}}, {}, h_t288_kp);
        p.qkv_fused_t288 = mk("dflash_qkv_fused_t288_f16x",
                              {{fc::FC_DIM_K, H}, {fc::FC_DIM_N, Nq}, {fc::FC_DIM_INTER, Nkv}}, {}, h_t288_qkv);
        p.kv_fused_t288  = mk("dflash_qkv_fused_t288_f16x",
                              {{fc::FC_DIM_K, H}, {fc::FC_DIM_N, 0u}, {fc::FC_DIM_INTER, Nkv}}, {}, h_t288_qkv);
        p.oproj_conv_t288 = mk("dflash_o_proj_conv_fin_add_f16x",
                               {{fc::FC_DIM_D, H}, {fc::FC_DIM_K, Nq}, {fc::FC_CONV_WIDTH, gs}},
                               {{fc::FC_ACT_F16, true}}, h_t288_o);
        std::vector<std::pair<uint32_t, uint32_t>> lmh_topk_u32 = {{fc::FC_DIM_K, H}, {fc::FC_TOP_K, top_k}};
        std::vector<std::pair<uint32_t, uint32_t>> lmh_q4_u32   = {{fc::FC_DIM_K, H}};
        if (lmh_quant_scheme != 0u) {
            lmh_topk_u32.emplace_back(fc::FC_QUANT_SCHEME, lmh_quant_scheme);
            lmh_q4_u32.emplace_back(fc::FC_QUANT_SCHEME, lmh_quant_scheme);
        }
        p.lmh_topk_p1   = mk("dflash_lmhead_q4_topk16_p1", lmh_topk_u32, {{fc::FC_ALIGNED16, lmh_al}}, h_q4);
        p.attn_p1       = mk("dflash_attn_p1",
                             {{fc::FC_NUM_Q_HEADS, Hq}, {fc::FC_NUM_KV_HEADS, Hkv},
                              {fc::FC_RING_WINDOW, win}, {fc::FC_MASK_MODE, cfg_.is_causal ? 1u : 0u}}, {}, h_tg32);
        p.attn_p2       = mk("dflash_attn_p2", {{fc::FC_NUM_Q_HEADS, Hq}, {fc::FC_HEAD_DIM, Dh}}, {}, h_tg32);
        p.lmh_q4        = mk("dflash_lmhead_q4_f16x", lmh_q4_u32, {{fc::FC_ALIGNED16, lmh_al}}, h_q4);
        p.topk_p1_idx         = mk("dflash_lmhead_topk16_p1_indexed", {{fc::FC_TOP_K, top_k}}, {}, h_tg32);
        p.cand_select         = mk("dflash_candidate_select", {{fc::FC_DIM_N, R}, {fc::FC_TOP_K, top_k}}, {}, h_tg32);
        p.conv_prep_batch     = mk("dflash_conv_prep_batch_f16", {{fc::FC_DIM_D, H}, {fc::FC_CONV_WIDTH, gs}}, {}, h_tg32);
        p.conv_fin_norm_batch = p.conv_fin_norm;
    }

    register_pso_topk(p.topk_p2,     top_k);
    register_pso_topk(p.lmh_topk_p1, top_k);
    register_pso_topk(p.topk_p1_idx, top_k);
    register_pso_topk(p.cand_select, top_k);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[dflash] Specialized 31 offline TFC pipelines (H=%u, Hq=%u/%u, win=%u, causal=%d, topk=%u) in %.1f ms\n",
                 H, Hq, Hkv, win, cfg_.is_causal ? 1 : 0, top_k, ms);
    return p;
}

namespace {
struct DFlashCaptureParamsHost    { uint32_t M, D, num_targets, slot_idx, src_row_off, dst_row_off; };
struct DFlashSkNormParamsHost     { uint32_t M, D, sk; float eps; };
struct DFlashSkConvNormParamsHost { uint32_t M, D, group_size, stage, norm_row_start, sk; float eps; uint32_t n_seq, norm_row_end, _pad; };
struct DFlashHiddenProjParamsHost { uint32_t M, R, D; };
struct DFlashConvBatchParamsHost  { uint32_t N_seq, B_blk, D, group_size, norm_row_start, norm_row_end; float eps; uint32_t pad0; };
struct DFlashQkvPrepBatchParamsHost {
    uint32_t N_seq, B_blk, Hq, Hkv, D;
    float rope_theta, eps;
    uint32_t _pad;
    uint32_t pos_start[8];
    int32_t  rope_offset[8];
};

inline blocks::Q4MatRef df_as_q4_ref(const DFlashQ4Weight& w) {
    return blocks::Q4MatRef{w.w, w.s, w.b, w.out_dim, w.in_dim, w.tile};
}
inline uint32_t df_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

inline uint32_t df_norm_tg(id pso_id, uint32_t D) {
    const uint32_t want = (D > 1024u) ? 1024u : 256u;
    const uint32_t max_tg = static_cast<uint32_t>([(id<MTLComputePipelineState>)pso_id maxTotalThreadsPerThreadgroup]) & ~31u;
    return std::max<uint32_t>(32u, std::min<uint32_t>(want, max_tg));
}

inline void df_encode_kp_conv_t288(
    id<MTLComputeCommandEncoder> enc, id pso_kp_t288,
    const DFlashQ4Weight& kernel_proj, const TensorView& base_kernel,
    id x_f16_buf, size_t x_f16_off, id dyn_f32_buf, size_t dyn_f32_off,
    id y_f16_buf, size_t y_f16_off, uint32_t M, uint32_t D, uint32_t gs
) {
    const uint32_t G = D / gs;
    const DFlashKernelProjConvParamsHost kp{ M, D, gs, G, 1u, 0u };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kp_t288];
    bind_buffers(enc, {kernel_proj.tile_gmajor, base_kernel, {x_f16_buf, x_f16_off},
                       {dyn_f32_buf, dyn_f32_off}, {y_f16_buf, y_f16_off}});
    [enc setBytes:&kp length:sizeof(kp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((G + 7u) >> 3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

inline void df_encode_qkv_fused_t288(
    id<MTLComputeCommandEncoder> enc, id pso_qkv_t288, id buf_dummy,
    const DFlashQ4Weight* q_proj, const DFlashQ4Weight& k_proj, const DFlashQ4Weight& v_proj,
    id x_f16_buf, size_t x_f16_off,
    id yq_f32_buf, size_t yq_off, id yk_f32_buf, size_t yk_off, id yv_f32_buf, size_t yv_off,
    uint32_t M, bool trailing_barrier
) {
    const uint32_t K_in = k_proj.in_dim;
    const uint32_t N_q = q_proj ? q_proj->out_dim : 0u;
    const uint32_t N_k = k_proj.out_dim;
    const uint32_t N_v = v_proj.out_dim;
    const uint32_t tiles_q = (N_q + 31u) >> 5;
    const uint32_t tiles_k = (N_k + 31u) >> 5;
    const uint32_t tiles_v = (N_v + 31u) >> 5;
    const uint32_t total_tiles = tiles_q + tiles_k + tiles_v;
    if (total_tiles == 0u) return;
    const DFlashQ4Weight& q_bind = q_proj ? *q_proj : k_proj;
    id yq_bind_buf = q_proj ? yq_f32_buf : buf_dummy;

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qkv_t288];
    bind_buffers(enc, {q_bind.tile, k_proj.tile, v_proj.tile});
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mb = std::min(8u, M - m0);
        const DFlashQkvFusedParamsHost qp{ mb, K_in, N_q, N_k, N_v, tiles_q, tiles_k, tiles_v, 7u, 0u };
        bind_buffers(enc, {
            {x_f16_buf, x_f16_off + static_cast<size_t>(m0) * K_in * sizeof(uint16_t)},
            {yq_bind_buf, q_proj ? (yq_off + static_cast<size_t>(m0) * N_q * sizeof(float)) : 0u},
            {yk_f32_buf, yk_off + static_cast<size_t>(m0) * N_k * sizeof(float)},
            {yv_f32_buf, yv_off + static_cast<size_t>(m0) * N_v * sizeof(float)},
        }, 3);
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(total_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (trailing_barrier && enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

inline void df_encode_oproj_conv_fin_norm_t288(
    id<MTLComputeCommandEncoder> enc, id pso_oproj_t288, id pso_norm_apply,
    const DFlashQ4Weight& o_proj, const TensorView& base_kernel, const TensorView& next_norm_w,
    id attn_out_f16_buf, size_t attn_out_off, id dyn_f32_buf, size_t dyn_off,
    id h_f32_buf, size_t h_off, id part_sq_buf, size_t part_sq_off,
    id y_f16_buf, size_t y_off, uint32_t M, uint32_t D, uint32_t gs, float rms_eps, uint32_t norm_row_start
) {
    const uint32_t num_tiles = (D + 31u) >> 5;
    const DFlashOProjConvParamsHost p1{ M, D, o_proj.in_dim, gs, 1u, num_tiles, 1u, 0u };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_oproj_t288];
    bind_buffers(enc, {o_proj.tile});
    bind_buffers(enc, {{attn_out_f16_buf, attn_out_off}, {dyn_f32_buf, dyn_off},
                       base_kernel, {h_f32_buf, h_off}, {part_sq_buf, part_sq_off}}, 3);
    [enc setBytes:&p1 length:sizeof(p1) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (norm_row_start < M) {
        const DFlashRmsNormApplyParamsHost p2{ M, D, num_tiles, norm_row_start, rms_eps, 0u };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_norm_apply];
        bind_buffers(enc, {{h_f32_buf, h_off}, {part_sq_buf, part_sq_off}, next_norm_w, {y_f16_buf, y_off}});
        [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) >> 8, M - norm_row_start, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}
} // namespace

void DFlashEngine::encode_capture(
    id enc_id, id pso_capture, id src_buf, id dst_capture_buf,
    uint32_t src_row_off, uint32_t dst_row_off, uint32_t n_rows, uint32_t slot_idx
) const {
    if (n_rows == 0u) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);
    const DFlashCaptureParamsHost cp{
        n_rows, H, static_cast<uint32_t>(cfg_.target_layer_ids.size()), slot_idx, src_row_off, dst_row_off
    };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_capture];
    bind_buffers(enc, {src_buf, dst_capture_buf});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(df_ceil_div(H, 4u), n_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DFlashEngine::encode_context_commit(
    id enc_id, const DFlashPipelines& pso, const blocks::LinearExec& lin_exec,
    const DFlashContextCommitBuffers& b, uint32_t cap_row_off, uint32_t n_rows,
    uint32_t pos_start, int32_t rope_offset
) const {
    if (n_rows == 0u || !b.k_cache || !b.v_cache) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t H    = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t Hkv  = static_cast<uint32_t>(cfg_.num_kv_heads);
    const uint32_t Dh   = static_cast<uint32_t>(cfg_.head_dim);
    const size_t n_tgt  = cfg_.target_layer_ids.size();
    const uint32_t max_c = std::max(1u, b.max_chunk);
    const blocks::Q4MatRef fc_ref = df_as_q4_ref(fc_);

    uint32_t done = 0u;
    while (done < n_rows) {
        const uint32_t sub = std::min(n_rows - done, max_c);
        const size_t cap_off = static_cast<size_t>(cap_row_off + done) * n_tgt * H * sizeof(uint16_t);

        const uint32_t sk = (sub == 1u) ? 2u : (b.fc_sk > 0u ? b.fc_sk : ((fc_.in_dim >= 12288u) ? 8u : 2u));
        const bool sk_supported = (sk == 2u || sk == pso.fc_sk);
        id sk_1pass_pso = (sk == 2u) ? pso.sk_rmsnorm_2 : ((sk == pso.fc_sk) ? pso.sk_rmsnorm_fc : nil);
        id sk_2pass_pso = (sk == 2u) ? pso.sk_sq_2      : ((sk == pso.fc_sk) ? pso.sk_sq_fc      : nil);
        const bool can_sk_1pass = (sk_supported && b.buf_sk_part != nil && sk_1pass_pso != nil && H <= 8192u);
        const bool can_sk_2pass =
            (!can_sk_1pass && sk_supported && b.buf_part_sq != nil && b.buf_sk_part != nil &&
             sk_2pass_pso != nil && pso.rms_apply != nil &&
             [(id<MTLBuffer>)b.buf_fc_f32 length] >= static_cast<size_t>(sub) * H * sizeof(float) &&
             [(id<MTLBuffer>)b.buf_part_sq length] >= part_sq_bytes(sub, H));
        if (sub <= 8u && fc_.out_dim == H && fc_.in_dim >= 6144u && (can_sk_1pass || can_sk_2pass)) {
            lin_exec.encode_partials(enc, fc_ref, b.buf_capture, cap_off, b.buf_sk_part, sub, sk);
            barrier();
            if (can_sk_1pass) {
                const DFlashSkNormParamsHost snp{sub, H, sk, cfg_.rms_eps};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)sk_1pass_pso];
                bind_buffers(enc, {b.buf_sk_part, hidden_norm_, b.buf_normed});
                [enc setBytes:&snp length:sizeof(snp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(df_norm_tg(sk_1pass_pso, H), 1, 1)];
                barrier();
            } else {
                encode_sk_reduce_rmsnorm(enc, sk_2pass_pso, pso.rms_apply,
                                         hidden_norm_, b.buf_sk_part, 0, b.buf_fc_f32, 0, b.buf_part_sq, 0,
                                         b.buf_normed, 0, sub, sk);
            }
        } else {
            lin_exec.encode_linear(enc, fc_ref, b.buf_capture, cap_off, b.buf_fc_f32, 0, sub, false);
            barrier();
            const DFlashSkNormParamsHost np{sub, H, 1u, cfg_.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.rmsnorm];
            bind_buffers(enc, {b.buf_fc_f32, hidden_norm_, b.buf_normed});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.rmsnorm, H), 1, 1)];
            barrier();
        }

        DFlashQkvPrepBatchParamsHost kp{};
        kp.N_seq          = 1u;
        kp.B_blk          = sub;
        kp.Hq             = 0u;
        kp.Hkv            = Hkv;
        kp.D              = Dh;
        kp.rope_theta     = cfg_.rope_theta;
        kp.eps            = cfg_.rms_eps;
        kp.pos_start[0]   = pos_start + done;
        kp.rope_offset[0] = rope_offset;
        const size_t kv_slice = static_cast<size_t>(sub) * Hkv * Dh * sizeof(float);
        const size_t total_kv = kv_slice * static_cast<size_t>(cfg_.num_layers);
        const bool can_batch =
            (b.prefer_batched_kv_fused || H < 6144u) &&
            b.buf_k_tmp != nil && b.buf_v_tmp != nil &&
            total_kv <= [(id<MTLBuffer>)b.buf_k_tmp length] &&
            total_kv <= [(id<MTLBuffer>)b.buf_v_tmp length];

        if (can_batch) {
            const bool can_kv_t288 =
                (sub >= 2u && sub <= 8u && pso.kv_fused_t288 != nil && cfg_.num_layers > 0 &&
                 layers_[0].k_proj.tile.buffer != nil && layers_[0].v_proj.tile.buffer != nil);
            if (can_kv_t288) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
                    const size_t off = static_cast<size_t>(l) * kv_slice;
                    df_encode_qkv_fused_t288(enc, pso.kv_fused_t288, buf_dummy_, nullptr, dl.k_proj, dl.v_proj,
                                             b.buf_normed, 0, nil, 0, b.buf_k_tmp, off, b.buf_v_tmp, off,
                                             sub, /*trailing_barrier=*/false);
                }
            } else if (b.prefer_batched_kv_fused && sub <= 8u && pso.kv_fused != nil &&
                       cfg_.num_layers > 0 && layers_[0].k_proj.w.buffer != nil && layers_[0].v_proj.w.buffer != nil) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
                    const size_t off = static_cast<size_t>(l) * kv_slice;
                    encode_qkv_fused(enc, pso.kv_fused, nullptr, dl.k_proj, dl.v_proj,
                                     b.buf_normed, 0, nil, 0, b.buf_k_tmp, off, b.buf_v_tmp, off,
                                     sub, /*trailing_barrier=*/false);
                }
            } else {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
                    const size_t off = static_cast<size_t>(l) * kv_slice;
                    lin_exec.encode_linear(enc, df_as_q4_ref(dl.k_proj), b.buf_normed, 0, b.buf_k_tmp, off, sub, false);
                    lin_exec.encode_linear(enc, df_as_q4_ref(dl.v_proj), b.buf_normed, 0, b.buf_v_tmp, off, sub, false);
                }
            }
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.kv_write];
            [enc setBytes:&kp length:sizeof(kp) atIndex:8];
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
                const size_t off = static_cast<size_t>(l) * kv_slice;
                bind_buffers(enc, {{b.buf_k_tmp, off}, {b.buf_v_tmp, off}, dl.k_norm,
                                   (*b.k_cache)[static_cast<size_t>(l)], (*b.v_cache)[static_cast<size_t>(l)]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            barrier();
        } else {
            id ks = b.buf_k_single ? b.buf_k_single : b.buf_k_tmp;
            id vs = b.buf_v_single ? b.buf_v_single : b.buf_v_tmp;
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
                if (sub >= 2u && sub <= 8u && pso.kv_fused_t288 != nil &&
                    dl.k_proj.tile.buffer != nil && dl.v_proj.tile.buffer != nil &&
                    dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u && dl.v_proj.in_dim == dl.k_proj.in_dim) {
                    df_encode_qkv_fused_t288(enc, pso.kv_fused_t288, buf_dummy_, nullptr, dl.k_proj, dl.v_proj,
                                             b.buf_normed, 0, nil, 0, ks, 0, vs, 0, sub, /*trailing_barrier=*/true);
                } else if (sub <= 8u && pso.kv_fused != nil &&
                           dl.k_proj.w.buffer != nil && dl.v_proj.w.buffer != nil &&
                           dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u && dl.v_proj.in_dim == dl.k_proj.in_dim) {
                    encode_qkv_fused(enc, pso.kv_fused, nullptr, dl.k_proj, dl.v_proj,
                                     b.buf_normed, 0, nil, 0, ks, 0, vs, 0, sub);
                } else {
                    lin_exec.encode_linear(enc, df_as_q4_ref(dl.k_proj), b.buf_normed, 0, ks, 0, sub, false);
                    lin_exec.encode_linear(enc, df_as_q4_ref(dl.v_proj), b.buf_normed, 0, vs, 0, sub, false);
                    barrier();
                }
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.kv_write];
                bind_buffers(enc, {ks, vs, dl.k_norm,
                                   (*b.k_cache)[static_cast<size_t>(l)], (*b.v_cache)[static_cast<size_t>(l)]});
                [enc setBytes:&kp length:sizeof(kp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            }
        }
        done += sub;
    }
}

void DFlashEngine::encode_context_commit_mrope(
    id enc_id, const DFlashPipelines& pso, const blocks::LinearExec& lin_exec,
    const DFlashContextCommitBuffers& b, uint32_t cap_row_off, uint32_t n_rows,
    uint32_t pos_start, const int* pos3d_cap, int end_rope_delta, int32_t fallback_rope_delta
) const {
    if (n_rows == 0u) return;
    if (pos3d_cap == nullptr) {
        encode_context_commit(enc_id, pso, lin_exec, b, cap_row_off, n_rows, pos_start, fallback_rope_delta);
        return;
    }
    // Splits captured rows into constant rope_offset = pos3d_t - pos runs. Image spans (constant t_r)
    // inherit the offset of the following text run so ring positions stay strictly increasing.
    const int n = static_cast<int>(n_rows);
    int r = 0;
    while (r < n) {
        const int t_r = pos3d_cap[static_cast<size_t>(r) * 3u + 0u];
        int run_end = r + 1;
        int run_delta = t_r - (static_cast<int>(pos_start) + r);
        if (r + 1 < n && pos3d_cap[static_cast<size_t>(r + 1) * 3u + 0u] == t_r) {
            while (run_end < n && pos3d_cap[static_cast<size_t>(run_end) * 3u + 0u] == t_r) ++run_end;
            run_delta = (run_end < n)
                ? (pos3d_cap[static_cast<size_t>(run_end) * 3u + 0u] - (static_cast<int>(pos_start) + run_end))
                : end_rope_delta;
        }
        while (run_end < n) {
            const int tr = pos3d_cap[static_cast<size_t>(run_end) * 3u + 0u];
            if (run_end + 1 < n && pos3d_cap[static_cast<size_t>(run_end + 1) * 3u + 0u] == tr) break;
            if (tr - (static_cast<int>(pos_start) + run_end) != run_delta) break;
            ++run_end;
        }
        encode_context_commit(enc_id, pso, lin_exec, b,
                              cap_row_off + static_cast<uint32_t>(r),
                              static_cast<uint32_t>(run_end - r),
                              pos_start + static_cast<uint32_t>(r), run_delta);
        r = run_end;
    }
}

void DFlashEngine::encode_draft_core(
    id enc_id, const DFlashPipelines& pso, const blocks::LinearExec& lin_exec,
    const DFlashDraftCoreBuffers& b, uint32_t start_pos, uint32_t kv_len,
    uint32_t ring_valid_from, int32_t rope_delta, uint32_t num_splits, uint32_t down_sk
) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t B   = static_cast<uint32_t>(cfg_.block_size);
    const uint32_t P   = B - 1u;
    const uint32_t H   = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t Hq  = static_cast<uint32_t>(cfg_.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(cfg_.num_kv_heads);
    const uint32_t Dh  = static_cast<uint32_t>(cfg_.head_dim);
    const uint32_t gs  = static_cast<uint32_t>(cfg_.conv_group_size);
    const uint32_t win = static_cast<uint32_t>(cfg_.sliding_window);
    const float eps    = cfg_.rms_eps;
    const uint32_t gqa = Hq / std::max(1u, Hkv);

    const DFlashSkNormParamsHost np_b{B, H, 1u, eps};
    const DFlashSkConvNormParamsHost cnp_mid{B, H, gs, 1u, 0u, 1u, eps, 1u, 0u, 0u};
    const DFlashSkConvNormParamsHost cnp_fin{B, H, gs, 1u, 1u, 1u, eps, 1u, 0u, 0u};
    DFlashQkvPrepBatchParamsHost qkvp{};
    qkvp.N_seq          = 1u;
    qkvp.B_blk          = B;
    qkvp.Hq             = Hq;
    qkvp.Hkv            = Hkv;
    qkvp.D              = Dh;
    qkvp.rope_theta     = cfg_.rope_theta;
    qkvp.eps            = eps;
    qkvp.pos_start[0]   = start_pos;
    qkvp.rope_offset[0] = rope_delta;
    UnifiedAttnParams up{};
    up.Q_batch       = B;
    up.kv_len        = kv_len;
    up.q_start_pos   = start_pos;
    up.num_splits    = num_splits;
    up.scale_log2    = (1.0f / std::sqrt(static_cast<float>(Dh))) * 1.4426950408889634f;
    up.window_size   = win;
    up.sink_tokens   = ring_valid_from;
    up.ring_capacity = win;
    up.mask_mode     = 2u;
    up.mask_base_pos = start_pos;
    up.min_q_pos     = start_pos;
    up.max_q_pos     = start_pos + B - 1u;
    up.num_q_heads   = Hq;
    up.num_kv_heads  = Hkv;
    up.head_dim      = Dh;
    up.flags         = blocks::UATTN_FLAG_OUT_F16 | blocks::UATTN_FLAG_Q_HALF_H8;

    // 1. Layer-0 input layernorm (subsequent norms are fused into conv-finish).
    if (cfg_.num_layers > 0) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.rmsnorm];
        bind_buffers(enc, {b.buf_h, layers_[0].input_layernorm, b.buf_x});
        [enc setBytes:&np_b length:sizeof(np_b) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.rmsnorm, H), 1, 1)];
        barrier();
    }

    // 2. DFlash decoder layers.
    const uint32_t n_qtiles = df_ceil_div(B * gqa, 16u);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
        if (dl.attn_kernel_proj.tile_gmajor.buffer != nil && pso.kp_conv_t288 != nil) {
            df_encode_kp_conv_t288(enc, pso.kp_conv_t288, dl.attn_kernel_proj, dl.attn_base_kernel,
                                   b.buf_x, 0, b.buf_dyn, 0, b.buf_x2, 0, B, H, gs);
        } else {
            encode_kernel_proj_conv_prep(enc, pso.kp_conv, dl.attn_kernel_proj, dl.attn_base_kernel,
                                         b.buf_x, 0, b.buf_dyn, 0, b.buf_x2, 0, B);
        }
        if (dl.q_proj.tile.buffer != nil && dl.k_proj.tile.buffer != nil && dl.v_proj.tile.buffer != nil &&
            pso.qkv_fused_t288 != nil) {
            df_encode_qkv_fused_t288(enc, pso.qkv_fused_t288, buf_dummy_, &dl.q_proj, dl.k_proj, dl.v_proj,
                                     b.buf_x2, 0, b.buf_q, 0, b.buf_k, 0, b.buf_v, 0, B, /*trailing_barrier=*/true);
        } else {
            encode_qkv_fused(enc, pso.qkv_fused, &dl.q_proj, dl.k_proj, dl.v_proj,
                             b.buf_x2, 0, b.buf_q, 0, b.buf_k, 0, b.buf_v, 0, B);
        }

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.qkv_prep];
        bind_buffers(enc, {b.buf_k, b.buf_v, dl.k_norm, b.buf_kn, b.buf_vn, b.buf_q, dl.q_norm, b.buf_q_h});
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.attn_p1];
        bind_buffers(enc, {b.buf_q_h, (*b.k_cache)[static_cast<size_t>(l)], (*b.v_cache)[static_cast<size_t>(l)],
                           b.buf_dummy, b.buf_dummy, b.buf_dummy,
                           num_splits == 1u ? b.buf_attn_out : b.buf_split_o,
                           num_splits == 1u ? b.buf_dummy : b.buf_split_m});
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        bind_buffers(enc, {b.buf_dummy, b.buf_dummy, b.buf_dummy, b.buf_kn, b.buf_vn}, 9);
        [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
        if (num_splits > 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.attn_p2];
            bind_buffers(enc, {b.buf_split_o, b.buf_split_m, b.buf_dummy, b.buf_attn_out});
            [enc setBytes:&up length:sizeof(up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        }

        if (dl.o_proj.tile.buffer != nil && pso.oproj_conv_t288 != nil) {
            df_encode_oproj_conv_fin_norm_t288(enc, pso.oproj_conv_t288, pso.rms_apply, dl.o_proj,
                                               dl.attn_base_kernel, dl.post_attention_layernorm,
                                               b.buf_attn_out, 0, b.buf_dyn, 0, b.buf_h, 0,
                                               b.buf_o, 0, b.buf_x, 0, B, H, gs, eps, 0u);
        } else {
            encode_o_proj_conv_fin_norm(enc, pso.oproj_conv, pso.rms_apply, dl.o_proj, dl.attn_base_kernel,
                                        dl.post_attention_layernorm, b.buf_attn_out, 0, b.buf_dyn, 0, b.buf_h, 0,
                                        b.buf_o, 0, b.buf_x, 0, B, 0u);
        }
        if (dl.mlp_kernel_proj.tile_gmajor.buffer != nil && pso.kp_conv_t288 != nil) {
            df_encode_kp_conv_t288(enc, pso.kp_conv_t288, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                                   b.buf_x, 0, b.buf_dyn, 0, b.buf_x2, 0, B, H, gs);
        } else {
            encode_kernel_proj_conv_prep(enc, pso.kp_conv, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                                         b.buf_x, 0, b.buf_dyn, 0, b.buf_x2, 0, B);
        }
        lin_exec.encode_swiglu(enc, df_as_q4_ref(dl.gate_proj), df_as_q4_ref(dl.up_proj),
                               b.buf_x2, 0, b.buf_mlp_mid, B, /*rows8=*/true);
        barrier();

        const bool is_last = (l + 1 == cfg_.num_layers);
        const TensorView& next_norm_w = is_last ? norm_ : layers_[static_cast<size_t>(l + 1)].input_layernorm;
        const uint32_t sk = (down_sk > 0u) ? down_sk : ((dl.down_proj.in_dim >= 12288u) ? 8u : 2u);
        const bool can_down_sk =
            (B >= 2u && B <= 8u && dl.down_proj.out_dim == H &&
             (down_sk > 0u || dl.down_proj.in_dim >= 6144u) &&
             b.buf_sk_part != nil && sk == pso.down_sk &&
             ((H <= 8192u && pso.sk_conv_fin_norm != nil) ||
              (pso.sk_conv_add != nil && pso.rms_apply != nil)));
        if (can_down_sk) {
            lin_exec.encode_partials(enc, df_as_q4_ref(dl.down_proj), b.buf_mlp_mid, 0, b.buf_sk_part, B, sk);
            barrier();
            if (H <= 8192u && pso.sk_conv_fin_norm != nil) {
                const DFlashSkConvNormParamsHost scnp{B, H, gs, 1u, is_last ? 1u : 0u, sk, eps, 1u, 0u, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.sk_conv_fin_norm];
                bind_buffers(enc, {b.buf_sk_part, b.buf_dyn, dl.mlp_base_kernel, b.buf_h, next_norm_w, b.buf_x});
                [enc setBytes:&scnp length:sizeof(scnp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.sk_conv_fin_norm, H), 1, 1)];
                barrier();
            } else {
                encode_sk_reduce_conv_fin_norm(enc, pso.sk_conv_add, pso.rms_apply, dl.mlp_base_kernel, next_norm_w,
                                               b.buf_sk_part, 0, b.buf_dyn, 0, b.buf_h, 0, b.buf_o, 0, b.buf_x, 0,
                                               B, sk, is_last ? 1u : 0u);
            }
        } else {
            lin_exec.encode_linear(enc, df_as_q4_ref(dl.down_proj), b.buf_mlp_mid, 0, b.buf_o, 0, B, false);
            barrier();
            const DFlashSkConvNormParamsHost& cnp_use = is_last ? cnp_fin : cnp_mid;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.conv_fin_norm];
            bind_buffers(enc, {b.buf_o, b.buf_dyn, dl.mlp_base_kernel, b.buf_h, next_norm_w, b.buf_x});
            [enc setBytes:&cnp_use length:sizeof(cnp_use) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.conv_fin_norm, H), 1, 1)];
            barrier();
        }
    }

    // 3. Selector hidden projection (buf_x -> buf_sel_h).
    const DFlashHiddenProjParamsHost hpp{P, static_cast<uint32_t>(cfg_.selector_rank), H};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.hidden_proj];
    bind_buffers(enc, {b.buf_x, sel_hidden_proj_, b.buf_sel_h});
    [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(df_ceil_div(hpp.R, 4u), df_ceil_div(P, 8u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DFlashEngine::encode_context_commit_batch(
    id enc_id, const DFlashPipelines& pso, const blocks::LinearExec& lin_exec,
    id buf_capture, id buf_fc_f32, id buf_normed, id buf_k_tmp, id buf_v_tmp,
    uint32_t total_rows, const DFlashBatchContextStreamDesc* streams, uint32_t n_seq
) const {
    if (total_rows == 0u || n_seq == 0u || !streams) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t H   = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t Hkv = static_cast<uint32_t>(cfg_.num_kv_heads);
    const uint32_t Dh  = static_cast<uint32_t>(cfg_.head_dim);
    const size_t kv_row_bytes = static_cast<size_t>(Hkv) * Dh * sizeof(float);
    const size_t kv_layer_bytes = static_cast<size_t>(total_rows) * kv_row_bytes;

    // 1. Project all captured rows through fc + hidden_norm ONCE (shared Q4 weight read).
    lin_exec.encode_linear(enc, df_as_q4_ref(fc_), buf_capture, 0, buf_fc_f32, 0, total_rows, false);
    barrier();
    const DFlashSkNormParamsHost np{total_rows, H, 1u, cfg_.rms_eps};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.rmsnorm];
    bind_buffers(enc, {buf_fc_f32, hidden_norm_, buf_normed});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(total_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.rmsnorm, H), 1, 1)];
    barrier();

    // 2. Project K and V across all layers concurrently (reading each layer's K/V weights ONCE).
    const size_t total_kv_bytes = kv_layer_bytes * static_cast<size_t>(cfg_.num_layers);
    const bool batch_all_layers = (buf_k_tmp != nil && buf_v_tmp != nil &&
                                   total_kv_bytes <= [(id<MTLBuffer>)buf_k_tmp length] &&
                                   total_kv_bytes <= [(id<MTLBuffer>)buf_v_tmp length]);
    if (batch_all_layers) {
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
            const size_t loff = static_cast<size_t>(l) * kv_layer_bytes;
            lin_exec.encode_linear(enc, df_as_q4_ref(dl.k_proj), buf_normed, 0, buf_k_tmp, loff, total_rows, false);
            lin_exec.encode_linear(enc, df_as_q4_ref(dl.v_proj), buf_normed, 0, buf_v_tmp, loff, total_rows, false);
        }
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.kv_write];
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
            const size_t loff = static_cast<size_t>(l) * kv_layer_bytes;
            for (uint32_t s = 0u; s < n_seq; ++s) {
                const DFlashBatchContextStreamDesc& sd = streams[s];
                if (sd.n_rows == 0u || !sd.k_cache || !sd.v_cache) continue;
                const size_t soff = loff + static_cast<size_t>(sd.row_off) * kv_row_bytes;
                DFlashQkvPrepBatchParamsHost kp{};
                kp.N_seq          = 1u;
                kp.B_blk          = sd.n_rows;
                kp.Hq             = 0u;
                kp.Hkv            = Hkv;
                kp.D              = Dh;
                kp.rope_theta     = cfg_.rope_theta;
                kp.eps            = cfg_.rms_eps;
                kp.pos_start[0]   = sd.pos_start;
                kp.rope_offset[0] = sd.rope_offset;
                bind_buffers(enc, {{buf_k_tmp, soff}, {buf_v_tmp, soff}, dl.k_norm,
                                   (*sd.k_cache)[static_cast<size_t>(l)], (*sd.v_cache)[static_cast<size_t>(l)]});
                [enc setBytes:&kp length:sizeof(kp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sd.n_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
        barrier();
    } else {
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];
            lin_exec.encode_linear(enc, df_as_q4_ref(dl.k_proj), buf_normed, 0, buf_k_tmp, 0, total_rows, false);
            lin_exec.encode_linear(enc, df_as_q4_ref(dl.v_proj), buf_normed, 0, buf_v_tmp, 0, total_rows, false);
            barrier();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.kv_write];
            for (uint32_t s = 0u; s < n_seq; ++s) {
                const DFlashBatchContextStreamDesc& sd = streams[s];
                if (sd.n_rows == 0u || !sd.k_cache || !sd.v_cache) continue;
                const size_t soff = static_cast<size_t>(sd.row_off) * kv_row_bytes;
                DFlashQkvPrepBatchParamsHost kp{};
                kp.N_seq          = 1u;
                kp.B_blk          = sd.n_rows;
                kp.Hq             = 0u;
                kp.Hkv            = Hkv;
                kp.D              = Dh;
                kp.rope_theta     = cfg_.rope_theta;
                kp.eps            = cfg_.rms_eps;
                kp.pos_start[0]   = sd.pos_start;
                kp.rope_offset[0] = sd.rope_offset;
                bind_buffers(enc, {{buf_k_tmp, soff}, {buf_v_tmp, soff}, dl.k_norm,
                                   (*sd.k_cache)[static_cast<size_t>(l)], (*sd.v_cache)[static_cast<size_t>(l)]});
                [enc setBytes:&kp length:sizeof(kp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sd.n_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            barrier();
        }
    }
}

void DFlashEngine::encode_draft_core_batch(
    id enc_id, const DFlashPipelines& pso, const blocks::LinearExec& lin_exec,
    const DFlashDraftCoreBuffers& b, const DFlashBatchStreamDesc* streams,
    uint32_t n_seq, uint32_t split_slots_per_seq, uint32_t max_out_pos
) const {
    if (n_seq == 0u || n_seq > 8u || !streams) {
        throw std::invalid_argument("DFlashEngine::encode_draft_core_batch: n_seq must be in 1..8");
    }
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t B       = static_cast<uint32_t>(cfg_.block_size);
    const uint32_t P       = B - 1u;
    const uint32_t out_P   = (max_out_pos > 0u) ? std::min(max_out_pos, P) : P;
    const uint32_t total_M = n_seq * B;
    const uint32_t total_P = n_seq * out_P;
    const uint32_t H       = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t Hq      = static_cast<uint32_t>(cfg_.num_heads);
    const uint32_t Hkv     = static_cast<uint32_t>(cfg_.num_kv_heads);
    const uint32_t Dh      = static_cast<uint32_t>(cfg_.head_dim);
    const uint32_t gs      = static_cast<uint32_t>(cfg_.conv_group_size);
    const uint32_t win     = static_cast<uint32_t>(cfg_.sliding_window);
    const float eps        = cfg_.rms_eps;
    const uint32_t gqa     = Hq / std::max(1u, Hkv);
    const uint32_t n_qtiles = df_ceil_div(B * gqa, 16u);

    const DFlashSkNormParamsHost np_all{total_M, H, 1u, eps};
    const DFlashConvBatchParamsHost cp_mid{n_seq, B, H, gs, 0u, B, eps, 0u};
    const DFlashSkConvNormParamsHost cfn_mid{B, H, gs, 1u, 0u, 1u, eps, n_seq, B, 0u};
    const DFlashSkConvNormParamsHost cfn_fin{B, H, gs, 1u, 1u, 1u, eps, n_seq, 1u + out_P, 0u};
    DFlashQkvPrepBatchParamsHost qkvp{};
    qkvp.N_seq      = n_seq;
    qkvp.B_blk      = B;
    qkvp.Hq         = Hq;
    qkvp.Hkv        = Hkv;
    qkvp.D          = Dh;
    qkvp.rope_theta = cfg_.rope_theta;
    qkvp.eps        = eps;
    for (uint32_t s = 0u; s < n_seq; ++s) {
        qkvp.pos_start[s]   = streams[s].start_pos;
        qkvp.rope_offset[s] = streams[s].rope_delta;
    }

    const size_t q_h_stride   = static_cast<size_t>(Hq) * 8u * Dh * sizeof(uint16_t);
    const size_t kn_stride    = static_cast<size_t>(Hkv) * B * Dh * sizeof(uint16_t);
    const size_t attn_stride  = static_cast<size_t>(B) * Hq * Dh * sizeof(uint16_t);
    const size_t sp_o_stride  = static_cast<size_t>(split_slots_per_seq) * Dh * sizeof(uint16_t);
    const size_t sp_m_stride  = static_cast<size_t>(split_slots_per_seq) * sizeof(float);

    bool any_multi_split = false;
    UnifiedAttnParams up_s[8]{};
    for (uint32_t s = 0u; s < n_seq; ++s) {
        const DFlashBatchStreamDesc& sd = streams[s];
        UnifiedAttnParams& up = up_s[s];
        up.Q_batch       = B;
        up.kv_len        = sd.kv_len;
        up.q_start_pos   = sd.start_pos;
        up.num_splits    = std::max(1u, sd.num_splits);
        up.scale_log2    = (1.0f / std::sqrt(static_cast<float>(Dh))) * 1.4426950408889634f;
        up.window_size   = win;
        up.sink_tokens   = sd.ring_valid_from;
        up.ring_capacity = win;
        up.mask_mode     = 2u;
        up.mask_base_pos = sd.start_pos;
        up.min_q_pos     = sd.start_pos;
        up.max_q_pos     = sd.start_pos + B - 1u;
        up.num_q_heads   = Hq;
        up.num_kv_heads  = Hkv;
        up.head_dim      = Dh;
        up.flags         = blocks::UATTN_FLAG_OUT_F16 | blocks::UATTN_FLAG_Q_HALF_H8;
        if (up.num_splits > 1u) any_multi_split = true;
    }

    // 1. Layer-0 input layernorm over all total_M = n_seq * B rows.
    if (cfg_.num_layers > 0) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.rmsnorm];
        bind_buffers(enc, {b.buf_h, layers_[0].input_layernorm, b.buf_x});
        [enc setBytes:&np_all length:sizeof(np_all) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(total_M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.rmsnorm, H), 1, 1)];
        barrier();
    }

    // 2. Weight-shared DFlash decoder layers across all n_seq streams.
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const DFlashLayerWeights& dl = layers_[static_cast<size_t>(l)];

        // 2a. Attention kernel_proj (shared Q4 read) + per-stream isolated causal conv prep.
        lin_exec.encode_linear(enc, df_as_q4_ref(dl.attn_kernel_proj), b.buf_x, 0, b.buf_dyn, 0, total_M, false);
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.conv_prep_batch];
        bind_buffers(enc, {b.buf_x, b.buf_dyn, dl.attn_base_kernel, b.buf_x2});
        [enc setBytes:&cp_mid length:sizeof(cp_mid) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_seq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // 2b. Q/K/V projections (concurrently reading each Q4 weight ONCE for all total_M rows).
        lin_exec.encode_linear(enc, df_as_q4_ref(dl.q_proj), b.buf_x2, 0, b.buf_q, 0, total_M, false);
        lin_exec.encode_linear(enc, df_as_q4_ref(dl.k_proj), b.buf_x2, 0, b.buf_k, 0, total_M, false);
        lin_exec.encode_linear(enc, df_as_q4_ref(dl.v_proj), b.buf_x2, 0, b.buf_v, 0, total_M, false);
        barrier();

        // 2c. Batched Q/K/V norm + RoPE + per-stream layout packing.
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.qkv_prep_batch];
        bind_buffers(enc, {b.buf_k, b.buf_v, dl.k_norm, b.buf_kn, b.buf_vn, b.buf_q, dl.q_norm, b.buf_q_h});
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, n_seq) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        // 2d. Concurrent multi-stream attention (all n_seq streams dispatch with zero inter-stream barrier).
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.attn_p1];
        for (uint32_t s = 0u; s < n_seq; ++s) {
            const DFlashBatchStreamDesc& sd = streams[s];
            const bool multi = (up_s[s].num_splits > 1u);
            bind_buffers(enc, {
                {b.buf_q_h, s * q_h_stride},
                (*sd.k_cache)[static_cast<size_t>(l)],
                (*sd.v_cache)[static_cast<size_t>(l)],
                b.buf_dummy, b.buf_dummy, b.buf_dummy,
                {multi ? b.buf_split_o : b.buf_attn_out, multi ? (s * sp_o_stride) : (s * attn_stride)},
                {multi ? b.buf_split_m : (b.buf_split_m ? b.buf_split_m : b.buf_dummy),
                 b.buf_split_m ? (s * sp_m_stride) : static_cast<size_t>(s) * 16u}
            });
            [enc setBytes:&up_s[s] length:sizeof(up_s[s]) atIndex:8];
            bind_buffers(enc, {b.buf_dummy, b.buf_dummy, b.buf_dummy,
                               {b.buf_kn, s * kn_stride}, {b.buf_vn, s * kn_stride}}, 9);
            [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, up_s[s].num_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
        if (any_multi_split) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.attn_p2];
            for (uint32_t s = 0u; s < n_seq; ++s) {
                if (up_s[s].num_splits <= 1u) continue;
                bind_buffers(enc, {{b.buf_split_o, s * sp_o_stride}, {b.buf_split_m, s * sp_m_stride},
                                   b.buf_dummy, {b.buf_attn_out, s * attn_stride}});
                [enc setBytes:&up_s[s] length:sizeof(up_s[s]) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier();
        }

        // 2e. O_proj (shared Q4 read) + per-stream conv finish + residual add + post-attn RMSNorm.
        lin_exec.encode_linear(enc, df_as_q4_ref(dl.o_proj), b.buf_attn_out, 0, b.buf_o, 0, total_M, false);
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.conv_fin_norm_batch];
        bind_buffers(enc, {b.buf_o, b.buf_dyn, dl.attn_base_kernel, b.buf_h, dl.post_attention_layernorm, b.buf_x});
        [enc setBytes:&cfn_mid length:sizeof(cfn_mid) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_seq, 1)
            threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.conv_fin_norm_batch, H), 1, 1)];
        barrier();

        // 2f. MLP kernel_proj (shared Q4 read) + per-stream conv prep + SwiGLU MLP (shared Tile576/Q4).
        lin_exec.encode_linear(enc, df_as_q4_ref(dl.mlp_kernel_proj), b.buf_x, 0, b.buf_dyn, 0, total_M, false);
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.conv_prep_batch];
        bind_buffers(enc, {b.buf_x, b.buf_dyn, dl.mlp_base_kernel, b.buf_x2});
        [enc setBytes:&cp_mid length:sizeof(cp_mid) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_seq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        lin_exec.encode_swiglu(enc, df_as_q4_ref(dl.gate_proj), df_as_q4_ref(dl.up_proj),
                               b.buf_x2, 0, b.buf_mlp_mid, total_M, /*rows8=*/false);
        barrier();

        // 2g. Down_proj (shared Q4 read) + per-stream conv finish + residual add + next RMSNorm
        // (on the final layer, norm_row_start=1 packs buf_x contiguously as [n_seq * P, H]).
        lin_exec.encode_linear(enc, df_as_q4_ref(dl.down_proj), b.buf_mlp_mid, 0, b.buf_o, 0, total_M, false);
        barrier();
        const bool is_last = (l + 1 == cfg_.num_layers);
        const TensorView& next_norm_w = is_last ? norm_ : layers_[static_cast<size_t>(l + 1)].input_layernorm;
        const DFlashSkConvNormParamsHost& cfn_use = is_last ? cfn_fin : cfn_mid;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.conv_fin_norm_batch];
        bind_buffers(enc, {b.buf_o, b.buf_dyn, dl.mlp_base_kernel, b.buf_h, next_norm_w, b.buf_x});
        [enc setBytes:&cfn_use length:sizeof(cfn_use) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_seq, 1)
            threadsPerThreadgroup:MTLSizeMake(df_norm_tg(pso.conv_fin_norm_batch, H), 1, 1)];
        barrier();
    }

    // 3. Selector hidden projection across all n_seq * P rows (buf_x -> buf_sel_h).
    const DFlashHiddenProjParamsHost hpp{total_P, static_cast<uint32_t>(cfg_.selector_rank), H};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso.hidden_proj];
    bind_buffers(enc, {b.buf_x, sel_hidden_proj_, b.buf_sel_h});
    [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(df_ceil_div(hpp.R, 4u), df_ceil_div(total_P, 8u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

} // namespace mi
