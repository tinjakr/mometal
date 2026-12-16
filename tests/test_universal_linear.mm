// Comprehensive GPU parity, E2E BlockGraphModel multi-quant, and M4 Max SOL roofline test suite
// for the quant-agnostic universal linear engine (all 19 non-Q4 native QuantKinds).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane/ane_split.hpp"
#include "blocks/arch_specs.hpp"
#include "blocks/block_graph_model.hpp"
#include "blocks/linear_exec.hpp"
#include "core/gguf.hpp"
#include "core/gguf_store.hpp"
#include "core/json.hpp"
#include "core/metal_bind.hpp"
#include "core/metal_ctx.hpp"
#include "core/quant_kind.hpp"
#include "core/safetensors.hpp"
#include "core/tile_cache.hpp"
#include "models/model_registry.hpp"
#include "mometal_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;
using namespace mi::blocks;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, ...) do {                                                                 \
    if (!(cond)) {                                                                            \
        std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                         \
        std::fprintf(stderr, __VA_ARGS__);                                                    \
        std::fprintf(stderr, "\n");                                                           \
        return false;                                                                         \
    }                                                                                         \
} while (0)

struct TempDirGuard {
    std::string path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    ScopedEnv(const char* k, const char* v) : name(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            prev = cur;
        }
        if (v) ::setenv(k, v, 1);
        else   ::unsetenv(k);
    }
    ~ScopedEnv() {
        if (had) ::setenv(name.c_str(), prev.c_str(), 1);
        else     ::unsetenv(name.c_str());
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct ScopedTestCacheDirs {
    std::string root;
    struct SavedEnv {
        const char* name = nullptr;
        bool had = false;
        std::string prev;
    };
    std::vector<SavedEnv> saved;

    explicit ScopedTestCacheDirs(const char* prefix) {
        std::string tmpl = (fs::temp_directory_path() / (std::string(prefix) + "_XXXXXX")).string();
        char* p = ::mkdtemp(tmpl.data());
        if (!p) throw std::runtime_error("mkdtemp failed for cache isolation");
        root = p;
        const std::string tile_dir = root + "/tile";
        const std::string ane_dir  = root + "/ane";
        const std::string pso_dir  = root + "/pso";
        const std::string df_dir   = root + "/dflash";
        std::error_code ec;
        fs::create_directories(tile_dir, ec);
        fs::create_directories(ane_dir, ec);
        fs::create_directories(pso_dir, ec);
        fs::create_directories(df_dir, ec);
        set_env("MOMETAL_TILE_CACHE_DIR", tile_dir);
        set_env("MOMETAL_ANE_CACHE_DIR", ane_dir);
        set_env("MOMETAL_PSO_CACHE_DIR", pso_dir);
        set_env("MOMETAL_DFLASH_CACHE_DIR", df_dir);
    }

    ~ScopedTestCacheDirs() {
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
            if (it->had) ::setenv(it->name, it->prev.c_str(), 1);
            else         ::unsetenv(it->name);
        }
        if (!root.empty()) {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    }

    ScopedTestCacheDirs(const ScopedTestCacheDirs&) = delete;
    ScopedTestCacheDirs& operator=(const ScopedTestCacheDirs&) = delete;

private:
    void set_env(const char* name, const std::string& val) {
        SavedEnv s{};
        s.name = name;
        if (const char* cur = std::getenv(name)) {
            s.had = true;
            s.prev = cur;
        }
        saved.push_back(std::move(s));
        ::setenv(name, val.c_str(), 1);
    }
};

struct Rng {
    uint64_t s = 0x123456789ABCDEF0ull;
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo = -1.0f, float hi = 1.0f) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

inline uint16_t f32_to_f16_bits(float f) noexcept {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

inline float f16_bits_to_f32_local(uint16_t u) noexcept {
    _Float16 h;
    std::memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

inline uint8_t encode_fp8_e4m3_val(float x) noexcept {
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 448.0f) ax = 448.0f;
    // Search exact closest finite E4M3 code (only 127 magnitudes -> instant & exact!).
    uint8_t best = 0u;
    float best_err = ax;
    for (uint32_t code = 1u; code < 127u; ++code) {
        const uint32_t e = (code >> 3u) & 0xFu;
        const uint32_t m = code & 7u;
        float val = 0.0f;
        if (e == 0u) {
            val = static_cast<float>(m) * 0.001953125f;
        } else {
            const uint32_t u = ((e + 120u) << 23u) | (m << 20u);
            std::memcpy(&val, &u, sizeof(val));
        }
        const float err = std::fabs(val - ax);
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(code);
        }
    }
    return static_cast<uint8_t>(sign | best);
}

inline float decode_fp8_e4m3_ref(uint8_t b) noexcept {
    const uint32_t s = (static_cast<uint32_t>(b) >> 7u) & 1u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 7u;
    if (e == 0u) {
        const float mag = static_cast<float>(m) * 0.001953125f;
        return s ? -mag : mag;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t u = (s << 31u) | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

constexpr float kFp4E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Generates realistic raw blocks for any GGML type (non-trivial scales/mins/high bits) and exact FP64 dequant ref.
struct SynthMat {
    QuantKind kind = QuantKind::BF16;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t group_size = 64u;
    uint32_t scale_block_n = 0u;
    uint32_t row_bytes = 0u;
    uint8_t  scale_dtype = 3u;
    std::vector<uint8_t> w_bytes;
    std::vector<uint8_t> s_bytes;
    std::vector<uint8_t> b_bytes;
    std::vector<double>  ref_f64; // [N, K] exact dequantized weights

    MatRef to_mat_ref(MetalContext& ctx, __strong id<MTLBuffer>& bw, __strong id<MTLBuffer>& bs, __strong id<MTLBuffer>& bb) const {
        bw = ctx.alloc_shared_copy(w_bytes.data(), w_bytes.size());
        bs = s_bytes.empty() ? nil : ctx.alloc_shared_copy(s_bytes.data(), s_bytes.size());
        bb = b_bytes.empty() ? nil : ctx.alloc_shared_copy(b_bytes.data(), b_bytes.size());
        MatRef m;
        m.w.buffer = bw; m.w.offset = 0u; m.w.nbytes = w_bytes.size();
        m.w.host_ptr = static_cast<const uint8_t*>([bw contents]);
        if (bs != nil) {
            m.s.buffer = bs; m.s.offset = 0u; m.s.nbytes = s_bytes.size();
            m.s.host_ptr = static_cast<const uint8_t*>([bs contents]);
        }
        if (bb != nil) {
            m.b.buffer = bb; m.b.offset = 0u; m.b.nbytes = b_bytes.size();
            m.b.host_ptr = static_cast<const uint8_t*>([bb contents]);
        }
        m.out_dim       = N;
        m.in_dim        = K;
        m.quant         = kind;
        m.group_size    = group_size;
        m.scale_block_n = scale_block_n;
        m.row_bytes     = row_bytes;
        m.scale_dtype   = scale_dtype;
        return m;
    }
};

void append_typed_scalar(std::vector<uint8_t>& dst, float v, uint8_t dtype, float& rounded_out) {
    if (dtype == 0u) {
        const uint16_t b = f32_to_bf16_bits(v);
        dst.push_back(static_cast<uint8_t>(b & 0xFFu));
        dst.push_back(static_cast<uint8_t>(b >> 8u));
        rounded_out = bf16_bits_to_f32(b);
    } else if (dtype == 1u) {
        const uint16_t h = f32_to_f16_bits(v);
        dst.push_back(static_cast<uint8_t>(h & 0xFFu));
        dst.push_back(static_cast<uint8_t>(h >> 8u));
        rounded_out = f16_bits_to_f32_local(h);
    } else {
        uint8_t tmp[4];
        std::memcpy(tmp, &v, 4u);
        dst.insert(dst.end(), tmp, tmp + 4u);
        rounded_out = v;
    }
}

SynthMat make_synth_ggml(QuantKind qk, GgmlType gt, uint32_t N, uint32_t K, Rng& rng, float scale_mag = 0.02f) {
    SynthMat sm;
    sm.kind = qk;
    sm.N = N;
    sm.K = K;
    sm.group_size = ggml_block_size(gt);
    sm.row_bytes = quant_kind_row_bytes(qk, K);
    sm.scale_dtype = 3u;
    const uint32_t nb = K / sm.group_size;
    const uint32_t bs = ggml_type_size(gt);
    sm.w_bytes.resize(static_cast<size_t>(N) * sm.row_bytes, 0u);
    sm.ref_f64.resize(static_cast<size_t>(N) * K, 0.0);

    for (uint32_t r = 0u; r < N; ++r) {
        uint8_t* row_p = sm.w_bytes.data() + static_cast<size_t>(r) * sm.row_bytes;
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* bp = row_p + static_cast<size_t>(b) * bs;
            for (uint32_t i = 0u; i < bs; ++i) bp[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            // Overwrite FP16 scale fields with controlled finite values so dot products stay well-conditioned.
            auto put_f16 = [&](size_t off, float v) {
                const uint16_t h = f32_to_f16_bits(v);
                std::memcpy(bp + off, &h, 2u);
            };
            switch (gt) {
                case GgmlType::Q8_0:   put_f16(0u, rng.uniform(0.002f, scale_mag)); break;
                case GgmlType::Q4_0:   put_f16(0u, rng.uniform(0.005f, scale_mag * 2.0f)); break;
                case GgmlType::Q4_1:   put_f16(0u, rng.uniform(0.005f, scale_mag * 2.0f));
                                       put_f16(2u, rng.uniform(-scale_mag * 8.0f, scale_mag * 8.0f)); break;
                case GgmlType::Q5_0:   put_f16(0u, rng.uniform(0.004f, scale_mag * 1.5f)); break;
                case GgmlType::Q5_1:   put_f16(0u, rng.uniform(0.004f, scale_mag * 1.5f));
                                       put_f16(2u, rng.uniform(-scale_mag * 12.0f, scale_mag * 12.0f)); break;
                case GgmlType::Q4_K:   put_f16(0u, rng.uniform(0.0005f, scale_mag * 0.25f));
                                       put_f16(2u, rng.uniform(0.0005f, scale_mag * 0.25f)); break;
                case GgmlType::Q5_K:   put_f16(0u, rng.uniform(0.0004f, scale_mag * 0.15f));
                                       put_f16(2u, rng.uniform(0.0004f, scale_mag * 0.15f)); break;
                case GgmlType::Q6_K:   put_f16(208u, rng.uniform(0.0001f, scale_mag * 0.05f)); break;
                case GgmlType::Q3_K:   put_f16(108u, rng.uniform(0.0004f, scale_mag * 0.25f)); break;
                case GgmlType::Q2_K:   put_f16(80u, rng.uniform(0.001f, scale_mag * 0.5f));
                                       put_f16(82u, rng.uniform(0.001f, scale_mag * 0.5f)); break;
                case GgmlType::IQ4_NL: put_f16(0u, rng.uniform(0.0005f, scale_mag * 0.15f)); break;
                case GgmlType::IQ4_XS: put_f16(0u, rng.uniform(0.00005f, scale_mag * 0.02f)); break;
                default: break;
            }
        }
        std::vector<float> row_f32(K);
        if (!ggml_dequantize_row(gt, row_p, K, row_f32.data())) {
            throw std::runtime_error("ggml_dequantize_row failed in synthetic test");
        }
        for (uint32_t k = 0u; k < K; ++k) {
            sm.ref_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(row_f32[k]);
        }
    }
    return sm;
}

SynthMat make_synth_dense(QuantKind qk, uint32_t N, uint32_t K, Rng& rng, float amp = 0.2f) {
    SynthMat sm;
    sm.kind = qk;
    sm.N = N;
    sm.K = K;
    sm.group_size = 1u;
    sm.row_bytes = quant_kind_row_bytes(qk, K);
    sm.scale_dtype = 3u;
    sm.w_bytes.resize(static_cast<size_t>(N) * sm.row_bytes);
    sm.ref_f64.resize(static_cast<size_t>(N) * K);

    for (uint32_t r = 0u; r < N; ++r) {
        uint8_t* rp = sm.w_bytes.data() + static_cast<size_t>(r) * sm.row_bytes;
        for (uint32_t k = 0u; k < K; ++k) {
            const float v = rng.uniform(-amp, amp);
            if (qk == QuantKind::BF16) {
                const uint16_t b = f32_to_bf16_bits(v);
                std::memcpy(rp + k * 2u, &b, 2u);
                sm.ref_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(bf16_bits_to_f32(b));
            } else if (qk == QuantKind::F16) {
                const uint16_t h = f32_to_f16_bits(v);
                std::memcpy(rp + k * 2u, &h, 2u);
                sm.ref_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(f16_bits_to_f32_local(h));
            } else {
                std::memcpy(rp + k * 4u, &v, 4u);
                sm.ref_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(v);
            }
        }
    }
    return sm;
}

// scale_mode: 0=unit, 1=scalar(F32), 2=per-row(BF16), 3=block2D(bn x bk, sc_dtype)
SynthMat make_synth_fp8(uint32_t N, uint32_t K, int scale_mode, uint32_t bn, uint32_t bk,
                        uint8_t sc_dtype, Rng& rng) {
    SynthMat sm;
    sm.kind = QuantKind::FP8_E4M3;
    sm.N = N;
    sm.K = K;
    sm.row_bytes = K;
    sm.w_bytes.resize(static_cast<size_t>(N) * K);
    sm.ref_f64.resize(static_cast<size_t>(N) * K);

    std::vector<float> sc_vals;
    uint32_t n_blk_k = 1u;
    if (scale_mode == 0) {
        sm.scale_dtype = 3u; sm.group_size = 0u; sm.scale_block_n = 0u;
    } else if (scale_mode == 1) {
        sm.scale_dtype = sc_dtype; sm.group_size = 0u; sm.scale_block_n = 0u;
        float r0 = 0.0f;
        append_typed_scalar(sm.s_bytes, 0.0625f, sc_dtype, r0);
        sc_vals.push_back(r0);
    } else if (scale_mode == 2) {
        sm.scale_dtype = sc_dtype; sm.group_size = 1u; sm.scale_block_n = 0u;
        sc_vals.resize(N);
        for (uint32_t r = 0u; r < N; ++r) {
            append_typed_scalar(sm.s_bytes, rng.uniform(0.01f, 0.15f), sc_dtype, sc_vals[r]);
        }
    } else {
        sm.scale_dtype = sc_dtype; sm.scale_block_n = bn; sm.group_size = bk;
        const uint32_t n_blk_n = (N + bn - 1u) / bn;
        n_blk_k = (K + bk - 1u) / bk;
        sc_vals.resize(static_cast<size_t>(n_blk_n) * n_blk_k);
        for (size_t i = 0; i < sc_vals.size(); ++i) {
            append_typed_scalar(sm.s_bytes, rng.uniform(0.01f, 0.15f), sc_dtype, sc_vals[i]);
        }
    }

    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t k = 0u; k < K; ++k) {
            // Exercise subnormals, normals, negative values, and NaN (0x7F -> 0.0)
            uint8_t b = 0u;
            if ((r + k) % 97u == 0u) {
                b = 0x7Fu; // E4M3 NaN -> 0.0
            } else if ((r + k) % 29u == 0u) {
                b = static_cast<uint8_t>((rng.next_u64() & 7u) | ((rng.next_u64() & 1u) << 7u)); // subnormal
            } else {
                b = encode_fp8_e4m3_val(rng.uniform(-4.0f, 4.0f));
            }
            sm.w_bytes[static_cast<size_t>(r) * K + k] = b;
            float sc = 1.0f;
            if (scale_mode == 1) sc = sc_vals[0];
            else if (scale_mode == 2) sc = sc_vals[r];
            else if (scale_mode == 3) sc = sc_vals[static_cast<size_t>(r / bn) * n_blk_k + (k / bk)];
            sm.ref_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(decode_fp8_e4m3_ref(b)) * static_cast<double>(sc);
        }
    }
    return sm;
}

SynthMat make_synth_mlx_affine(QuantKind qk, uint32_t N, uint32_t K, uint32_t gs, uint8_t sc_dtype, Rng& rng,
                               bool zero_mean = false) {
    SynthMat sm;
    sm.kind = qk;
    sm.N = N;
    sm.K = K;
    sm.group_size = gs;
    sm.row_bytes = quant_kind_row_bytes(qk, K);
    sm.scale_dtype = sc_dtype;
    sm.w_bytes.resize(static_cast<size_t>(N) * sm.row_bytes, 0u);
    sm.ref_f64.resize(static_cast<size_t>(N) * K, 0.0);

    const uint32_t gpr = K / gs;
    const uint32_t max_q = (qk == QuantKind::MLX_Q8_G64) ? 255u : 63u;
    for (uint32_t r = 0u; r < N; ++r) {
        uint8_t* rp = sm.w_bytes.data() + static_cast<size_t>(r) * sm.row_bytes;
        for (uint32_t g = 0u; g < gpr; ++g) {
            float sc = 0.0f, bi = 0.0f;
            if (zero_mean) {
                const float sc_hi = (qk == QuantKind::MLX_Q8_G64) ? 0.0012f : 0.0045f;
                append_typed_scalar(sm.s_bytes, rng.uniform(sc_hi * 0.35f, sc_hi), sc_dtype, sc);
                append_typed_scalar(sm.b_bytes, -0.5f * static_cast<float>(max_q) * sc + rng.uniform(-0.005f, 0.005f), sc_dtype, bi);
            } else {
                append_typed_scalar(sm.s_bytes, rng.uniform(0.001f, 0.008f), sc_dtype, sc);
                append_typed_scalar(sm.b_bytes, rng.uniform(-0.4f, 0.1f), sc_dtype, bi);
            }
            for (uint32_t kk = 0u; kk < gs; kk += 8u) {
                const uint32_t k0 = g * gs + kk;
                uint32_t qs[8];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    qs[j] = static_cast<uint32_t>(rng.next_u64() % (max_q + 1u));
                    sm.ref_f64[static_cast<size_t>(r) * K + k0 + j] =
                        static_cast<double>(qs[j]) * static_cast<double>(sc) + static_cast<double>(bi);
                }
                if (qk == QuantKind::MLX_Q8_G64) {
                    for (uint32_t j = 0u; j < 8u; ++j) rp[k0 + j] = static_cast<uint8_t>(qs[j]);
                } else {
                    const uint64_t pack =
                        (uint64_t(qs[0]) <<  0u) | (uint64_t(qs[1]) <<  6u) |
                        (uint64_t(qs[2]) << 12u) | (uint64_t(qs[3]) << 18u) |
                        (uint64_t(qs[4]) << 24u) | (uint64_t(qs[5]) << 30u) |
                        (uint64_t(qs[6]) << 36u) | (uint64_t(qs[7]) << 42u);
                    uint8_t* bp = rp + static_cast<size_t>(k0 >> 3u) * 6u;
                    for (uint32_t b = 0u; b < 6u; ++b) bp[b] = static_cast<uint8_t>((pack >> (b * 8u)) & 0xFFu);
                }
            }
        }
    }
    return sm;
}

SynthMat make_synth_mxfp4(uint32_t N, uint32_t K, Rng& rng) {
    SynthMat sm;
    sm.kind = QuantKind::MXFP4;
    sm.N = N;
    sm.K = K;
    sm.group_size = 32u;
    sm.row_bytes = quant_kind_row_bytes(QuantKind::MXFP4, K);
    sm.scale_dtype = 3u;
    sm.w_bytes.resize(static_cast<size_t>(N) * sm.row_bytes, 0u);
    sm.ref_f64.resize(static_cast<size_t>(N) * K, 0.0);

    const uint32_t nb = K / 32u;
    for (uint32_t r = 0u; r < N; ++r) {
        uint8_t* rp = sm.w_bytes.data() + static_cast<size_t>(r) * sm.row_bytes;
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* bp = rp + static_cast<size_t>(b) * 17u;
            uint8_t e = static_cast<uint8_t>(120u + (rng.next_u64() % 8u)); // 2^-7 .. 2^0
            if (r == 0u && b == 0u) e = 0u;   // edge case: E8M0 subnormal 2^-127
            if (r == 1u && b == 0u) e = 255u; // edge case: E8M0 NaN -> 0.0
            bp[0] = e;
            float sc = 0.0f;
            if (e == 0u) {
                const uint32_t u = 0x00400000u;
                std::memcpy(&sc, &u, sizeof(sc));
            } else if (e == 255u) {
                sc = 0.0f;
            } else {
                const uint32_t u = static_cast<uint32_t>(e) << 23u;
                std::memcpy(&sc, &u, sizeof(sc));
            }
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t q0 = static_cast<uint8_t>(rng.next_u64() & 0x0Fu);
                const uint8_t q1 = static_cast<uint8_t>(rng.next_u64() & 0x0Fu);
                bp[1u + j] = static_cast<uint8_t>(q0 | (q1 << 4u));
                sm.ref_f64[static_cast<size_t>(r) * K + b * 32u + 2u * j + 0u] = static_cast<double>(kFp4E2M1[q0]) * sc;
                sm.ref_f64[static_cast<size_t>(r) * K + b * 32u + 2u * j + 1u] = static_cast<double>(kFp4E2M1[q1]) * sc;
            }
        }
    }
    return sm;
}

bool check_linear_parity(MetalContext& ctx, const LinearExec& exec, const SynthMat& sm,
                         const char* label, const std::vector<uint32_t>& Ms, Rng& rng) {
    constexpr uint32_t kCanary = 32u;
    constexpr float kCanaryVal = -98765.25f;
    id<MTLBuffer> bw = nil, bs = nil, bb = nil;
    const MatRef w = sm.to_mat_ref(ctx, bw, bs, bb);

    for (uint32_t M : Ms) {
        std::vector<uint16_t> X_f16(static_cast<size_t>(M) * sm.K);
        std::vector<double>   X_f64(static_cast<size_t>(M) * sm.K);
        for (size_t i = 0; i < X_f16.size(); ++i) {
            const uint16_t h = f32_to_f16_bits(rng.uniform(-0.8f, 0.8f));
            X_f16[i] = h;
            X_f64[i] = static_cast<double>(f16_bits_to_f32_local(h));
        }
        id<MTLBuffer> bx = ctx.alloc_shared_copy(X_f16.data(), X_f16.size() * sizeof(uint16_t));

        for (bool add_res : {false, true}) {
            std::vector<float> Y_init(static_cast<size_t>(M) * sm.N + kCanary, kCanaryVal);
            std::vector<double> Y_base(static_cast<size_t>(M) * sm.N, 0.0);
            for (size_t i = 0; i < Y_base.size(); ++i) {
                const float r0 = add_res ? rng.uniform(-1.0f, 1.0f) : 12345.0f;
                Y_init[i] = r0;
                Y_base[i] = add_res ? static_cast<double>(r0) : 0.0;
            }
            id<MTLBuffer> by = ctx.alloc_shared_copy(Y_init.data(), Y_init.size() * sizeof(float));

            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                exec.encode_linear(enc, w, bx, 0u, by, 0u, M, add_res);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                MetalContext::check_command_buffer(cb, label);
            }

            const float* Y = static_cast<const float*>([by contents]);
            for (uint32_t c = 0u; c < kCanary; ++c) {
                CHECK(Y[static_cast<size_t>(M) * sm.N + c] == kCanaryVal,
                      "%s M=%u add=%d canary clobbered at %u", label, M, int(add_res), c);
            }

            double err_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < sm.N; ++n) {
                    double acc = Y_base[static_cast<size_t>(m) * sm.N + n];
                    for (uint32_t k = 0u; k < sm.K; ++k) {
                        acc += X_f64[static_cast<size_t>(m) * sm.K + k] *
                               sm.ref_f64[static_cast<size_t>(n) * sm.K + k];
                    }
                    const float got = Y[static_cast<size_t>(m) * sm.N + n];
                    CHECK(std::isfinite(got), "%s M=%u non-finite at (%u,%u)", label, M, m, n);
                    const double d = static_cast<double>(got) - acc;
                    err_sq += d * d;
                    ref_sq += acc * acc;
                    max_abs = std::max(max_abs, std::fabs(d));
                }
            }
            const double rel_rms = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
            const double eff_bits = (rel_rms > 0.0) ? -std::log2(rel_rms) : 53.0;
            // M=1 uses pure FP32 FMA (>= 18 eff bits); M>=2 uses FP16 Apple9 MMA with FP32 accum (>= 11.5 eff bits).
            const double floor_bits = (M == 1u) ? 17.0 : 11.5;
            CHECK(eff_bits >= floor_bits,
                  "%s M=%u add=%d eff_bits=%.2f < %.1f (rel_rms=%.3e, max_abs=%.3e)",
                  label, M, int(add_res), eff_bits, floor_bits, rel_rms, max_abs);
        }
    }
    return true;
}

bool test_all_19_linear_kernels(MetalContext& ctx) {
    LinearExec exec;
    LinearExecConfig cfg;
    cfg.cache_tag = "test_univ_all19";
    for (uint8_t q = 1u; q < static_cast<uint8_t>(QuantKind::COUNT); ++q) {
        cfg.quant_kinds.push_back(static_cast<QuantKind>(q));
    }
    exec.init(ctx, {}, {}, cfg);

    Rng rng;
    const std::vector<uint32_t> Ms_full = {1u, 2u, 3u, 7u, 8u, 9u, 16u, 33u, 64u, 129u};
    const std::vector<uint32_t> Ms_fast = {1u, 2u, 7u, 8u, 9u, 33u, 65u};

    // Dense formats (including odd non-multiple N=37, K=35 to stress unaligned tail & fallback readers!)
    CHECK(check_linear_parity(ctx, exec, make_synth_dense(QuantKind::BF16, 37u, 35u, rng), "BF16_odd", Ms_full, rng), "BF16 odd");
    CHECK(check_linear_parity(ctx, exec, make_synth_dense(QuantKind::BF16, 83u, 256u, rng), "BF16_256", Ms_fast, rng), "BF16 256");
    CHECK(check_linear_parity(ctx, exec, make_synth_dense(QuantKind::F16,  37u, 35u, rng), "F16_odd",  Ms_full, rng), "F16 odd");
    CHECK(check_linear_parity(ctx, exec, make_synth_dense(QuantKind::F32,  37u, 35u, rng), "F32_odd",  Ms_full, rng), "F32 odd");

    // FP8 E4M3 across all 4 scaling modes (unit, scalar F32, per-row BF16, 2D block 128x128 F16/F32)
    CHECK(check_linear_parity(ctx, exec, make_synth_fp8(37u, 35u, 0, 0u, 0u, 3u, rng), "FP8_unit_odd", Ms_full, rng), "FP8 unit");
    CHECK(check_linear_parity(ctx, exec, make_synth_fp8(83u, 256u, 1, 0u, 0u, 2u, rng), "FP8_scalar", Ms_fast, rng), "FP8 scalar");
    CHECK(check_linear_parity(ctx, exec, make_synth_fp8(83u, 256u, 2, 0u, 0u, 0u, rng), "FP8_row",    Ms_fast, rng), "FP8 row");
    CHECK(check_linear_parity(ctx, exec, make_synth_fp8(260u, 300u, 3, 128u, 128u, 1u, rng), "FP8_blk128_f16", Ms_fast, rng), "FP8 blk128 f16");
    CHECK(check_linear_parity(ctx, exec, make_synth_fp8(133u, 260u, 3, 128u, 128u, 2u, rng), "FP8_blk128_f32", Ms_fast, rng), "FP8 blk128 f32");

    // MLX affine Q8 & Q6 across group_size 32/64/128 and BF16/F16/F32 scale dtypes
    CHECK(check_linear_parity(ctx, exec, make_synth_mlx_affine(QuantKind::MLX_Q8_G64, 83u, 256u, 32u, 1u, rng), "MLX_Q8_g32_f16",  Ms_fast, rng), "MLX Q8 g32");
    CHECK(check_linear_parity(ctx, exec, make_synth_mlx_affine(QuantKind::MLX_Q8_G64, 83u, 256u, 64u, 0u, rng), "MLX_Q8_g64_bf16", Ms_full, rng), "MLX Q8 g64");
    CHECK(check_linear_parity(ctx, exec, make_synth_mlx_affine(QuantKind::MLX_Q8_G64, 83u, 256u, 128u, 2u, rng),"MLX_Q8_g128_f32", Ms_fast, rng), "MLX Q8 g128");
    CHECK(check_linear_parity(ctx, exec, make_synth_mlx_affine(QuantKind::MLX_Q6_G64, 83u, 256u, 32u, 1u, rng), "MLX_Q6_g32_f16",  Ms_fast, rng), "MLX Q6 g32");
    CHECK(check_linear_parity(ctx, exec, make_synth_mlx_affine(QuantKind::MLX_Q6_G64, 83u, 256u, 64u, 0u, rng), "MLX_Q6_g64_bf16", Ms_full, rng), "MLX Q6 g64");
    CHECK(check_linear_parity(ctx, exec, make_synth_mlx_affine(QuantKind::MLX_Q6_G64, 83u, 256u, 128u, 2u, rng),"MLX_Q6_g128_f32", Ms_fast, rng), "MLX Q6 g128");

    // All 12 GGML quantized formats
    struct GgmlSpec { QuantKind qk; GgmlType gt; uint32_t K; const char* name; };
    const GgmlSpec ggmls[] = {
        {QuantKind::GGUF_Q8_0,   GgmlType::Q8_0,   256u, "GGUF_Q8_0"},
        {QuantKind::GGUF_Q4_0,   GgmlType::Q4_0,   256u, "GGUF_Q4_0"},
        {QuantKind::GGUF_Q4_1,   GgmlType::Q4_1,   256u, "GGUF_Q4_1"},
        {QuantKind::GGUF_Q5_0,   GgmlType::Q5_0,   256u, "GGUF_Q5_0"},
        {QuantKind::GGUF_Q5_1,   GgmlType::Q5_1,   256u, "GGUF_Q5_1"},
        {QuantKind::GGUF_Q4_K,   GgmlType::Q4_K,   512u, "GGUF_Q4_K"},
        {QuantKind::GGUF_Q5_K,   GgmlType::Q5_K,   512u, "GGUF_Q5_K"},
        {QuantKind::GGUF_Q6_K,   GgmlType::Q6_K,   512u, "GGUF_Q6_K"},
        {QuantKind::GGUF_Q3_K,   GgmlType::Q3_K,   512u, "GGUF_Q3_K"},
        {QuantKind::GGUF_Q2_K,   GgmlType::Q2_K,   512u, "GGUF_Q2_K"},
        {QuantKind::GGUF_IQ4_NL, GgmlType::IQ4_NL, 256u, "GGUF_IQ4_NL"},
        {QuantKind::GGUF_IQ4_XS, GgmlType::IQ4_XS, 512u, "GGUF_IQ4_XS"},
    };
    for (const auto& gs : ggmls) {
        CHECK(check_linear_parity(ctx, exec, make_synth_ggml(gs.qk, gs.gt, 83u, gs.K, rng), gs.name, Ms_full, rng), "%s failed", gs.name);
    }

    // MXFP4 (including E8M0 subnormal e=0 and NaN e=255 edge cases)
    CHECK(check_linear_parity(ctx, exec, make_synth_mxfp4(83u, 256u, rng), "MXFP4", Ms_full, rng), "MXFP4 failed");

    std::printf("    All 19 native QuantKinds verified across M=1..129, add_res={0,1}, odd N/K, 0 canary faults.\n");
    return true;
}

bool test_splitk_swiglu_head(MetalContext& ctx) {
    LinearExec exec;
    LinearExecConfig cfg;
    cfg.cache_tag = "test_univ_ops";
    exec.init(ctx, {}, {}, cfg);
    Rng rng;

    // 2a. Split-K M=1 (K=6144, N=137)
    {
        const uint32_t N = 137u, K = 6144u;
        std::vector<SynthMat> mats;
        mats.push_back(make_synth_dense(QuantKind::BF16, N, K, rng, 0.05f));
        mats.push_back(make_synth_ggml(QuantKind::GGUF_Q8_0,   GgmlType::Q8_0,   N, K, rng, 0.01f));
        mats.push_back(make_synth_ggml(QuantKind::GGUF_Q4_K,   GgmlType::Q4_K,   N, K, rng, 0.01f));
        mats.push_back(make_synth_ggml(QuantKind::GGUF_Q6_K,   GgmlType::Q6_K,   N, K, rng, 0.01f));
        mats.push_back(make_synth_ggml(QuantKind::GGUF_Q3_K,   GgmlType::Q3_K,   N, K, rng, 0.01f));
        mats.push_back(make_synth_ggml(QuantKind::GGUF_Q2_K,   GgmlType::Q2_K,   N, K, rng, 0.01f));
        mats.push_back(make_synth_ggml(QuantKind::GGUF_IQ4_XS, GgmlType::IQ4_XS, N, K, rng, 0.01f));
        mats.push_back(make_synth_mxfp4(N, K, rng));

        std::vector<uint16_t> X_f16(K);
        std::vector<double> X_f64(K);
        for (uint32_t k = 0u; k < K; ++k) {
            X_f16[k] = f32_to_f16_bits(rng.uniform(-0.25f, 0.25f));
            X_f64[k] = static_cast<double>(f16_bits_to_f32_local(X_f16[k]));
        }
        id<MTLBuffer> bx = ctx.alloc_shared_copy(X_f16.data(), X_f16.size() * sizeof(uint16_t));
        id<MTLBuffer> bsk = ctx.alloc_shared(8u * N * sizeof(float));

        for (const auto& sm : mats) {
            id<MTLBuffer> bw = nil, bs = nil, bb = nil;
            const MatRef w = sm.to_mat_ref(ctx, bw, bs, bb);
            for (bool add_res : {false, true}) {
                std::vector<float> y0(N, add_res ? 0.75f : -99.0f);
                id<MTLBuffer> by = ctx.alloc_shared_copy(y0.data(), N * sizeof(float));
                bool did_sk = false;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    did_sk = exec.encode_linear(enc, w, bx, 0u, by, 0u, 1u, add_res, bsk, N);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    MetalContext::check_command_buffer(cb, "splitk");
                }
                CHECK(did_sk, "Split-K did not engage for %s", quant_kind_name(sm.kind));
                const float* Y = static_cast<const float*>([by contents]);
                double err_sq = 0.0, ref_sq = 0.0;
                for (uint32_t n = 0u; n < N; ++n) {
                    double acc = add_res ? 0.75 : 0.0;
                    for (uint32_t k = 0u; k < K; ++k) acc += X_f64[k] * sm.ref_f64[static_cast<size_t>(n) * K + k];
                    const double d = static_cast<double>(Y[n]) - acc;
                    err_sq += d * d;
                    ref_sq += acc * acc;
                }
                const double rel_rms = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
                const double eff_bits = (rel_rms > 0.0) ? -std::log2(rel_rms) : 53.0;
                CHECK(eff_bits >= 17.0, "Split-K %s add=%d eff_bits=%.2f < 17.0",
                      quant_kind_name(sm.kind), int(add_res), eff_bits);
            }
        }
    }

    // 2b. Fused SwiGLU (homogeneous across 10 formats + heterogeneous gate/up fallback)
    {
        const uint32_t N = 83u, K = 256u;
        auto check_sw = [&](const SynthMat& sg, const SynthMat& su, const char* name,
                            const std::vector<uint32_t>& Ms, bool hetero) -> bool {
            id<MTLBuffer> bwg = nil, bsg = nil, bbg = nil;
            id<MTLBuffer> bwu = nil, bsu = nil, bbu = nil;
            const MatRef mg = sg.to_mat_ref(ctx, bwg, bsg, bbg);
            const MatRef mu = su.to_mat_ref(ctx, bwu, bsu, bbu);
            id<MTLBuffer> sc_g = hetero ? ctx.alloc_shared(128u * N * sizeof(float)) : nil;
            id<MTLBuffer> sc_u = hetero ? ctx.alloc_shared(128u * N * sizeof(float)) : nil;

            for (uint32_t M : Ms) {
                std::vector<uint16_t> X_f16(static_cast<size_t>(M) * K);
                std::vector<double> X_f64(static_cast<size_t>(M) * K);
                for (size_t i = 0; i < X_f16.size(); ++i) {
                    X_f16[i] = f32_to_f16_bits(rng.uniform(-0.5f, 0.5f));
                    X_f64[i] = static_cast<double>(f16_bits_to_f32_local(X_f16[i]));
                }
                id<MTLBuffer> bx = ctx.alloc_shared_copy(X_f16.data(), X_f16.size() * sizeof(uint16_t));
                id<MTLBuffer> by = ctx.alloc_shared(static_cast<size_t>(M) * N * sizeof(uint16_t));

                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    exec.encode_swiglu(enc, mg, mu, bx, 0u, by, M, false, sc_g, sc_u);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    MetalContext::check_command_buffer(cb, name);
                }
                const uint16_t* Y = static_cast<const uint16_t*>([by contents]);
                double err_sq = 0.0, ref_sq = 0.0;
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t n = 0u; n < N; ++n) {
                        double ag = 0.0, au = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            const double xk = X_f64[static_cast<size_t>(m) * K + k];
                            ag += xk * sg.ref_f64[static_cast<size_t>(n) * K + k];
                            au += xk * su.ref_f64[static_cast<size_t>(n) * K + k];
                        }
                        const double ref = (ag / (1.0 + std::exp(-ag))) * au;
                        const double got = static_cast<double>(f16_bits_to_f32_local(Y[static_cast<size_t>(m) * N + n]));
                        CHECK(std::isfinite(got), "SwiGLU %s M=%u non-finite", name, M);
                        const double d = got - ref;
                        err_sq += d * d;
                        ref_sq += ref * ref;
                    }
                }
                const double rel_rms = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
                const double eff_bits = (rel_rms > 0.0) ? -std::log2(rel_rms) : 53.0;
                // Output is FP16 -> max theoretical ~11 bits; expect >= 9.5 eff bits.
                CHECK(eff_bits >= 9.5, "SwiGLU %s M=%u eff_bits=%.2f < 9.5", name, M, eff_bits);
            }
            return true;
        };

        const std::vector<uint32_t> Ms_sw = {1u, 5u, 17u, 65u};
        CHECK(check_sw(make_synth_dense(QuantKind::BF16, N, K, rng), make_synth_dense(QuantKind::BF16, N, K, rng), "SwiGLU_BF16", Ms_sw, false), "SwiGLU BF16");
        CHECK(check_sw(make_synth_dense(QuantKind::F16,  N, K, rng), make_synth_dense(QuantKind::F16,  N, K, rng), "SwiGLU_F16",  Ms_sw, false), "SwiGLU F16");
        CHECK(check_sw(make_synth_fp8(N, K, 3, 64u, 64u, 0u, rng), make_synth_fp8(N, K, 3, 64u, 64u, 0u, rng), "SwiGLU_FP8", Ms_sw, false), "SwiGLU FP8");
        CHECK(check_sw(make_synth_mlx_affine(QuantKind::MLX_Q8_G64, N, K, 64u, 0u, rng), make_synth_mlx_affine(QuantKind::MLX_Q8_G64, N, K, 64u, 0u, rng), "SwiGLU_MLX_Q8", Ms_sw, false), "SwiGLU MLX Q8");
        CHECK(check_sw(make_synth_mlx_affine(QuantKind::MLX_Q6_G64, N, K, 64u, 1u, rng), make_synth_mlx_affine(QuantKind::MLX_Q6_G64, N, K, 64u, 1u, rng), "SwiGLU_MLX_Q6", Ms_sw, false), "SwiGLU MLX Q6");
        CHECK(check_sw(make_synth_ggml(QuantKind::GGUF_Q8_0, GgmlType::Q8_0, N, K, rng), make_synth_ggml(QuantKind::GGUF_Q8_0, GgmlType::Q8_0, N, K, rng), "SwiGLU_Q8_0", Ms_sw, false), "SwiGLU Q8_0");
        CHECK(check_sw(make_synth_ggml(QuantKind::GGUF_Q4_K, GgmlType::Q4_K, N, K, rng), make_synth_ggml(QuantKind::GGUF_Q4_K, GgmlType::Q4_K, N, K, rng), "SwiGLU_Q4_K", Ms_sw, false), "SwiGLU Q4_K");
        CHECK(check_sw(make_synth_ggml(QuantKind::GGUF_Q6_K, GgmlType::Q6_K, N, K, rng), make_synth_ggml(QuantKind::GGUF_Q6_K, GgmlType::Q6_K, N, K, rng), "SwiGLU_Q6_K", Ms_sw, false), "SwiGLU Q6_K");
        CHECK(check_sw(make_synth_ggml(QuantKind::GGUF_Q3_K, GgmlType::Q3_K, N, K, rng), make_synth_ggml(QuantKind::GGUF_Q3_K, GgmlType::Q3_K, N, K, rng), "SwiGLU_Q3_K", Ms_sw, false), "SwiGLU Q3_K");
        CHECK(check_sw(make_synth_ggml(QuantKind::GGUF_Q2_K, GgmlType::Q2_K, N, K, rng), make_synth_ggml(QuantKind::GGUF_Q2_K, GgmlType::Q2_K, N, K, rng), "SwiGLU_Q2_K", Ms_sw, false), "SwiGLU Q2_K");
        CHECK(check_sw(make_synth_mxfp4(N, K, rng), make_synth_mxfp4(N, K, rng), "SwiGLU_MXFP4", Ms_sw, false), "SwiGLU MXFP4");
        // Heterogeneous gate/up pairs
        CHECK(check_sw(make_synth_ggml(QuantKind::GGUF_Q4_K, GgmlType::Q4_K, N, K, rng),
                       make_synth_ggml(QuantKind::GGUF_Q6_K, GgmlType::Q6_K, N, K, rng),
                       "SwiGLU_Hetero_Q4K_Q6K", {1u, 5u, 17u}, true), "SwiGLU hetero Q4K/Q6K");
        CHECK(check_sw(make_synth_dense(QuantKind::BF16, N, K, rng),
                       make_synth_ggml(QuantKind::GGUF_Q8_0, GgmlType::Q8_0, N, K, rng),
                       "SwiGLU_Hetero_BF16_Q8_0", {1u, 5u, 17u}, true), "SwiGLU hetero BF16/Q8_0");
    }

    // 2c. Fused LM-Head Argmax + Softcap + tfc_argmax2 integration (non-multiple V = 263)
    {
        id<MTLLibrary> head_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(ctx.device(), "tfc_head_m30.metallib");
        CHECK(head_lib != nil, "tfc_head_m30.metallib required");
        id<MTLComputePipelineState> pso_am2 = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
            ctx.device(), "test_univ_am2", head_lib, "tfc_argmax2", {}, {});

        const uint32_t V = 263u, K = 256u;
        const uint32_t n_parts = (V + 7u) / 8u;
        std::vector<uint16_t> X_f16(K);
        std::vector<double> X_f64(K);
        for (uint32_t k = 0u; k < K; ++k) {
            X_f16[k] = f32_to_f16_bits(rng.uniform(-0.8f, 0.8f));
            X_f64[k] = static_cast<double>(f16_bits_to_f32_local(X_f16[k]));
        }
        id<MTLBuffer> bx = ctx.alloc_shared_copy(X_f16.data(), K * sizeof(uint16_t));
        id<MTLBuffer> bp = ctx.alloc_shared(n_parts * sizeof(ArgmaxOut));
        id<MTLBuffer> bo = ctx.alloc_shared(sizeof(uint32_t));

        std::vector<SynthMat> heads;
        heads.push_back(make_synth_dense(QuantKind::BF16, V, K, rng, 0.3f));
        heads.push_back(make_synth_ggml(QuantKind::GGUF_Q6_K, GgmlType::Q6_K, V, K, rng, 0.04f));
        heads.push_back(make_synth_ggml(QuantKind::GGUF_Q4_K, GgmlType::Q4_K, V, K, rng, 0.04f));
        heads.push_back(make_synth_mlx_affine(QuantKind::MLX_Q8_G64, V, K, 64u, 0u, rng));
        heads.push_back(make_synth_fp8(V, K, 2, 0u, 0u, 2u, rng));
        heads.push_back(make_synth_mxfp4(V, K, rng));

        for (const auto& sm : heads) {
            id<MTLBuffer> bw = nil, bs = nil, bb = nil;
            const MatRef w = sm.to_mat_ref(ctx, bw, bs, bb);
            for (float softcap : {0.0f, 15.0f}) {
                for (bool skip_logits : {false, true}) {
                    std::vector<float> l_init(V, -777.0f);
                    id<MTLBuffer> bl = ctx.alloc_shared_copy(l_init.data(), V * sizeof(float));
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        exec.encode_head_argmax1(enc, w, bx, 0u, skip_logits ? nil : bl, bp, skip_logits, softcap);
                        [enc setComputePipelineState:pso_am2];
                        bind_buffers(enc, {bp, bo});
                        [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        MetalContext::check_command_buffer(cb, "head_argmax1");
                    }
                    double best_v = -1e300;
                    uint32_t best_i = 0u;
                    const float* lg = static_cast<const float*>([bl contents]);
                    double max_lerr = 0.0;
                    for (uint32_t v = 0u; v < V; ++v) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) acc += X_f64[k] * sm.ref_f64[static_cast<size_t>(v) * K + k];
                        if (softcap > 0.0f) acc = static_cast<double>(softcap) * std::tanh(acc / static_cast<double>(softcap));
                        if (acc > best_v) { best_v = acc; best_i = v; }
                        if (!skip_logits) max_lerr = std::max(max_lerr, std::fabs(static_cast<double>(lg[v]) - acc));
                    }
                    const uint32_t got_am = *static_cast<const uint32_t*>([bo contents]);
                    CHECK(got_am == best_i && (skip_logits || max_lerr < 1e-4),
                          "head_argmax1 %s sc=%.1f skip=%d failed: am %u vs %u, max_lerr=%.3e",
                          quant_kind_name(sm.kind), softcap, int(skip_logits), got_am, best_i, max_lerr);
                }
            }
        }
    }

    std::printf("    Split-K (8 formats), Fused/Hetero SwiGLU (13 pairs), and LM-Head Argmax+Softcap (6 formats) OK.\n");
    return true;
}

// Minimal GGUF & Safetensors writers for E2E BlockGraphModel multi-quant tests.
struct SimpleGgufWriter {
    struct Kv { std::string k; uint32_t t; std::vector<uint8_t> v; };
    struct Tn { std::string name; std::vector<uint64_t> ne; GgmlType gt; std::vector<uint8_t> data; };
    std::vector<Kv> kvs;
    std::vector<Tn> tns;

    static void push_u32(std::vector<uint8_t>& b, uint32_t x) {
        for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    }
    static void push_u64(std::vector<uint8_t>& b, uint64_t x) {
        for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    }
    static void push_str(std::vector<uint8_t>& b, const std::string& s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b; push_str(b, v); kvs.push_back({k, 8u, std::move(b)});
    }
    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b; push_u32(b, v); kvs.push_back({k, 4u, std::move(b)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b(4u); std::memcpy(b.data(), &v, 4u); kvs.push_back({k, 6u, std::move(b)});
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        std::vector<uint8_t> b; push_u32(b, 8u); push_u64(b, arr.size());
        for (const auto& s : arr) push_str(b, s);
        kvs.push_back({k, 9u, std::move(b)});
    }
    void add_tensor(const std::string& nm, const std::vector<uint64_t>& ne, GgmlType gt, const std::vector<uint8_t>& raw) {
        tns.push_back({nm, ne, gt, raw});
    }
    void add_f32_1d(const std::string& nm, const std::vector<float>& v) {
        std::vector<uint8_t> raw(v.size() * 4u);
        std::memcpy(raw.data(), v.data(), raw.size());
        tns.push_back({nm, {v.size()}, GgmlType::F32, std::move(raw)});
    }
    void write(const std::string& path) const {
        std::vector<uint8_t> h;
        push_u32(h, 0x46554747u);
        push_u32(h, 3u);
        push_u64(h, tns.size());
        push_u64(h, kvs.size());
        for (const auto& kv : kvs) {
            push_str(h, kv.k);
            push_u32(h, kv.t);
            h.insert(h.end(), kv.v.begin(), kv.v.end());
        }
        uint64_t cur_off = 0u;
        std::vector<uint64_t> offs;
        for (const auto& t : tns) {
            cur_off = (cur_off + 31ull) & ~31ull;
            offs.push_back(cur_off);
            push_str(h, t.name);
            push_u32(h, static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) push_u64(h, d);
            push_u32(h, static_cast<uint32_t>(t.gt));
            push_u64(h, cur_off);
            cur_off += t.data.size();
        }
        while ((h.size() & 31u) != 0u) h.push_back(0u);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size()));
        uint64_t written = 0u;
        for (size_t i = 0; i < tns.size(); ++i) {
            while (written < offs[i]) { char z = 0; ofs.write(&z, 1); ++written; }
            ofs.write(reinterpret_cast<const char*>(tns[i].data.data()), static_cast<std::streamsize>(tns[i].data.size()));
            written += tns[i].data.size();
        }
    }
};

struct SimpleSafetensorsWriter {
    struct Ent { std::string name; std::string dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };
    std::vector<Ent> ents;
    void add_raw(const std::string& nm, const std::string& dt, const std::vector<int64_t>& sh, std::vector<uint8_t> b) {
        ents.push_back({nm, dt, sh, std::move(b)});
    }
    void add_bf16_1d(const std::string& nm, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 2u);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t u = f32_to_bf16_bits(v[i]);
            std::memcpy(b.data() + i * 2u, &u, 2u);
        }
        add_raw(nm, "BF16", {static_cast<int64_t>(v.size())}, std::move(b));
    }
    void write(const std::string& path) const {
        std::string hdr = "{";
        size_t off = 0u;
        for (size_t i = 0; i < ents.size(); ++i) {
            if (i > 0u) hdr += ",";
            const auto& e = ents[i];
            const size_t end = off + e.bytes.size();
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t d = 0; d < e.shape.size(); ++d) {
                if (d > 0u) hdr += ",";
                hdr += std::to_string(e.shape[d]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            off = end;
        }
        hdr += "}";
        while (((8u + hdr.size()) & 15u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = hdr.size();
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& e : ents) {
            ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
};

struct CpuRefLayer {
    std::vector<float> pre_m, pre_f;
    std::vector<double> q, k, v, o, gate, up, down;
    bool interleaved_rope = false;
    double rope_theta = 1000000.0;
};

std::vector<float> run_cpu_ref(const std::vector<int>& toks, int V, int D, int I, int Hq, int Hkv, int Dh,
                               float eps, const std::vector<double>& emb, const std::vector<float>& fn,
                               const std::vector<double>& lm, const std::vector<CpuRefLayer>& layers) {
    const int T = static_cast<int>(toks.size());
    const int QN = Hq * Dh, KVN = Hkv * Dh, gqa = Hq / Hkv;
    std::vector<double> h(static_cast<size_t>(T) * D, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) h[static_cast<size_t>(t) * D + d] = emb[static_cast<size_t>(toks[t]) * D + d];
    }
    auto rmsnorm = [&](const std::vector<double>& in, const std::vector<float>& w) {
        std::vector<double> out(static_cast<size_t>(T) * D);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += in[static_cast<size_t>(t) * D + d] * in[static_cast<size_t>(t) * D + d];
            const double inv = 1.0 / std::sqrt(ss / D + static_cast<double>(eps));
            for (int d = 0; d < D; ++d) out[static_cast<size_t>(t) * D + d] = in[static_cast<size_t>(t) * D + d] * inv * static_cast<double>(w[d]);
        }
        return out;
    };
    auto matmul = [&](const std::vector<double>& x, const std::vector<double>& w, int N, int K) {
        std::vector<double> y(static_cast<size_t>(T) * N, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += x[static_cast<size_t>(t) * K + k] * w[static_cast<size_t>(n) * K + k];
                y[static_cast<size_t>(t) * N + n] = acc;
            }
        }
        return y;
    };
    auto apply_rope = [&](std::vector<double>& x, int H, bool interleaved, double theta) {
        for (int t = 0; t < T; ++t) {
            for (int hd = 0; hd < H; ++hd) {
                double* p = x.data() + (static_cast<size_t>(t) * H + hd) * Dh;
                for (int i = 0; i < Dh / 2; ++i) {
                    const double ang = static_cast<double>(t) / std::pow(theta, 2.0 * i / Dh);
                    const double c = std::cos(ang), s = std::sin(ang);
                    const int i0 = interleaved ? (2 * i) : i;
                    const int i1 = interleaved ? (2 * i + 1) : (i + Dh / 2);
                    const double x0 = p[i0], x1 = p[i1];
                    p[i0] = x0 * c - x1 * s;
                    p[i1] = x0 * s + x1 * c;
                }
            }
        }
    };
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(Dh));
    for (const auto& ly : layers) {
        auto nx = rmsnorm(h, ly.pre_m);
        auto Q = matmul(nx, ly.q, QN, D);
        auto K = matmul(nx, ly.k, KVN, D);
        auto Vm = matmul(nx, ly.v, KVN, D);
        apply_rope(Q, Hq, ly.interleaved_rope, ly.rope_theta);
        apply_rope(K, Hkv, ly.interleaved_rope, ly.rope_theta);
        std::vector<double> ao(static_cast<size_t>(T) * QN, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int qh = 0; qh < Hq; ++qh) {
                const int kvh = qh / gqa;
                std::vector<double> sc(static_cast<size_t>(t + 1));
                double mx = -1e300;
                for (int s = 0; s <= t; ++s) {
                    double dot = 0.0;
                    for (int d = 0; d < Dh; ++d) {
                        dot += Q[(static_cast<size_t>(t) * Hq + qh) * Dh + d] *
                               K[(static_cast<size_t>(s) * Hkv + kvh) * Dh + d];
                    }
                    sc[s] = dot * attn_scale;
                    mx = std::max(mx, sc[s]);
                }
                double sum = 0.0;
                for (int s = 0; s <= t; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                for (int d = 0; d < Dh; ++d) {
                    double acc = 0.0;
                    for (int s = 0; s <= t; ++s) {
                        acc += (sc[s] / sum) * Vm[(static_cast<size_t>(s) * Hkv + kvh) * Dh + d];
                    }
                    ao[(static_cast<size_t>(t) * Hq + qh) * Dh + d] = acc;
                }
            }
        }
        auto bo = matmul(ao, ly.o, D, QN);
        for (size_t i = 0; i < h.size(); ++i) h[i] += bo[i];

        auto mx = rmsnorm(h, ly.pre_f);
        auto g = matmul(mx, ly.gate, I, D);
        auto u = matmul(mx, ly.up, I, D);
        std::vector<double> mid(static_cast<size_t>(T) * I);
        for (size_t i = 0; i < mid.size(); ++i) mid[i] = (g[i] / (1.0 + std::exp(-g[i]))) * u[i];
        auto dn = matmul(mid, ly.down, D, I);
        for (size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
    }
    auto fx = rmsnorm(h, fn);
    std::vector<float> logits(V);
    for (int v = 0; v < V; ++v) {
        double acc = 0.0;
        for (int d = 0; d < D; ++d) acc += fx[static_cast<size_t>(T - 1) * D + d] * lm[static_cast<size_t>(v) * D + d];
        logits[v] = static_cast<float>(acc);
    }
    return logits;
}

bool verify_model_e2e_and_batch(Model& m, const std::vector<int>& prompt, const std::vector<float>& ref_logits,
                                int V, const char* label) {
    const int ref_am = static_cast<int>(std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
    int am_pf = -1;
    const float* lg_pf = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
    std::vector<float> v_pf(lg_pf, lg_pf + V);
    float max_err = 0.0f, max_ref_abs = 1.0f;
    double err_sq = 0.0, ref_sq = 0.0;
    for (int i = 0; i < V; ++i) {
        const float d = std::fabs(v_pf[i] - ref_logits[i]);
        max_err = std::max(max_err, d);
        max_ref_abs = std::max(max_ref_abs, std::fabs(ref_logits[i]));
        err_sq += static_cast<double>(d) * static_cast<double>(d);
        ref_sq += static_cast<double>(ref_logits[i]) * static_cast<double>(ref_logits[i]);
    }
    const double rel_rms = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    CHECK(am_pf == ref_am && rel_rms < 0.005 && max_err < std::max(0.05f, 0.01f * max_ref_abs),
          "%s prefill parity failed: am %d vs %d, max_err=%.5f, rel_rms=%.5f", label, am_pf, ref_am, max_err, rel_rms);

    // M=1 incremental decode parity + forward_greedy
    m.reset();
    int am_inc = -1;
    std::vector<float> v_inc(V);
    for (size_t i = 0; i < prompt.size(); ++i) {
        const float* p = m.forward(&prompt[i], 1, &am_inc);
        if (i + 1 == prompt.size()) std::memcpy(v_inc.data(), p, V * sizeof(float));
    }
    float inc_diff = 0.0f;
    double inc_err_sq = 0.0;
    for (int i = 0; i < V; ++i) {
        const float d = std::fabs(v_pf[i] - v_inc[i]);
        inc_diff = std::max(inc_diff, d);
        inc_err_sq += static_cast<double>(d) * static_cast<double>(d);
    }
    const double inc_rel_rms = (ref_sq > 0.0) ? std::sqrt(inc_err_sq / ref_sq) : std::sqrt(inc_err_sq);
    CHECK(am_inc == am_pf && inc_rel_rms < 0.005 && inc_diff < std::max(0.02f, 0.008f * max_ref_abs),
          "%s prefill vs M=1 diff=%.5f rel_rms=%.5f (am %d vs %d)", label, inc_diff, inc_rel_rms, am_inc, am_pf);

    const int greedy_next = m.forward_greedy(am_pf);

    // Batched decode via fork_seq + forward_batch_decode (B = 3)
    m.reset();
    const Model::SeqId s0 = m.alloc_seq();
    m.prefill_seq_chunk(s0, prompt.data(), static_cast<int>(prompt.size()), false);
    const Model::SeqId s1 = m.fork_seq(s0);
    const Model::SeqId s2 = m.fork_seq(s0);
    const Model::SeqId bseqs[3] = {s0, s1, s2};
    const int btoks[3] = {am_pf, (am_pf + 1) % V, (am_pf + 2) % V};
    int bam[3] = {-1, -1, -1};
    const float* blg = m.forward_batch_decode(bseqs, btoks, 3, true, bam);
    CHECK(blg != nullptr && bam[0] == greedy_next,
          "%s batch decode lane 0 argmax %d != forward_greedy %d", label, bam[0], greedy_next);
    m.free_seq(s2); m.free_seq(s1); m.free_seq(s0);

    std::printf("    E2E %-30s [%s]: max_err=%.5f, pf-vs-m1=%.5f, batch_ok (am=%d)\n",
                label, m.info().quant_desc.c_str(), max_err, inc_diff, am_pf);
    return true;
}

bool test_e2e_multiquant_models(MetalContext& ctx, const std::string& tmp_root) {
    Rng rng;
    constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
    const int QN = Hq * Dh, KVN = Hkv * Dh;
    const std::vector<int> prompt = {7, 23, 88, 12, 199, 45, 3, 140, 61};

    auto mk_norm = [&](int n) {
        std::vector<float> v(n);
        for (int i = 0; i < n; ++i) v[i] = bf16_bits_to_f32(f32_to_bf16_bits(0.85f + 0.3f * rng.uniform(0.0f, 1.0f)));
        return v;
    };

    // 3a. Native Mixed-Precision GGUF covering Q4_K, Q5_K, Q6_K, Q3_K, Q2_K, IQ4_NL, IQ4_XS, Q5_0, Q5_1, Q4_1, Q8_0
    {
        SimpleGgufWriter gb;
        gb.add_str("general.architecture", "llama");
        gb.add_u32("llama.block_count", NL);
        gb.add_u32("llama.embedding_length", D);
        gb.add_u32("llama.feed_forward_length", I);
        gb.add_u32("llama.attention.head_count", Hq);
        gb.add_u32("llama.attention.head_count_kv", Hkv);
        gb.add_u32("llama.attention.key_length", Dh);
        gb.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gb.add_f32("llama.rope.freq_base", 500000.0f);
        gb.add_u32("llama.context_length", 1024u);
        gb.add_u32("tokenizer.ggml.bos_token_id", 0u);
        gb.add_u32("tokenizer.ggml.eos_token_id", 1u);
        std::vector<std::string> vocab(V);
        for (int i = 0; i < V; ++i) vocab[i] = "t" + std::to_string(i);
        gb.add_str_arr("tokenizer.ggml.tokens", vocab);

        const auto emb = make_synth_ggml(QuantKind::GGUF_Q8_0, GgmlType::Q8_0, V, D, rng, 0.015f);
        gb.add_tensor("token_embd.weight", {D, V}, GgmlType::Q8_0, emb.w_bytes);
        const auto fn = mk_norm(D);
        gb.add_f32_1d("output_norm.weight", fn);
        const auto lm = make_synth_ggml(QuantKind::GGUF_Q6_K, GgmlType::Q6_K, V, D, rng, 0.02f);
        gb.add_tensor("output.weight", {D, V}, GgmlType::Q6_K, lm.w_bytes);

        const std::pair<QuantKind, GgmlType> l0_types[7] = {
            {QuantKind::GGUF_Q4_K, GgmlType::Q4_K},     // q
            {QuantKind::GGUF_Q5_K, GgmlType::Q5_K},     // k
            {QuantKind::GGUF_Q6_K, GgmlType::Q6_K},     // v
            {QuantKind::GGUF_Q3_K, GgmlType::Q3_K},     // o
            {QuantKind::GGUF_Q2_K, GgmlType::Q2_K},     // gate
            {QuantKind::GGUF_Q2_K, GgmlType::Q2_K},     // up (homogeneous Q2_K fused SwiGLU!)
            {QuantKind::GGUF_IQ4_XS, GgmlType::IQ4_XS}, // down
        };
        const std::pair<QuantKind, GgmlType> l1_types[7] = {
            {QuantKind::GGUF_IQ4_NL, GgmlType::IQ4_NL}, // q
            {QuantKind::GGUF_Q5_0,   GgmlType::Q5_0},   // k
            {QuantKind::GGUF_Q5_1,   GgmlType::Q5_1},   // v
            {QuantKind::GGUF_Q4_1,   GgmlType::Q4_1},   // o
            {QuantKind::GGUF_Q5_K,   GgmlType::Q5_K},   // gate (heterogeneous Q5_K + Q6_K SwiGLU!)
            {QuantKind::GGUF_Q6_K,   GgmlType::Q6_K},   // up
            {QuantKind::GGUF_Q8_0,   GgmlType::Q8_0},   // down
        };

        std::vector<CpuRefLayer> cl(NL);
        for (int l = 0; l < NL; ++l) {
            const auto* ts = (l == 0) ? l0_types : l1_types;
            const std::string p = "blk." + std::to_string(l) + ".";
            cl[l].interleaved_rope = true;
            cl[l].rope_theta = 500000.0;
            cl[l].pre_m = mk_norm(D);
            cl[l].pre_f = mk_norm(D);
            gb.add_f32_1d(p + "attn_norm.weight", cl[l].pre_m);
            gb.add_f32_1d(p + "ffn_norm.weight",  cl[l].pre_f);
            auto add_t = [&](const std::string& nm, int N, int K, int idx) {
                auto sm = make_synth_ggml(ts[idx].first, ts[idx].second, N, K, rng, 0.015f);
                gb.add_tensor(nm, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, ts[idx].second, sm.w_bytes);
                return sm.ref_f64;
            };
            cl[l].q    = add_t(p + "attn_q.weight",      QN,  D, 0);
            cl[l].k    = add_t(p + "attn_k.weight",      KVN, D, 1);
            cl[l].v    = add_t(p + "attn_v.weight",      KVN, D, 2);
            cl[l].o    = add_t(p + "attn_output.weight", D,   QN, 3);
            cl[l].gate = add_t(p + "ffn_gate.weight",    I,   D, 4);
            cl[l].up   = add_t(p + "ffn_up.weight",      I,   D, 5);
            cl[l].down = add_t(p + "ffn_down.weight",    D,   I, 6);
        }
        const std::string path = tmp_root + "/mixed_all_ggml.gguf";
        gb.write(path);

        const auto ref = run_cpu_ref(prompt, V, D, I, Hq, Hkv, Dh, 1e-5f, emb.ref_f64, fn, lm.ref_f64, cl);
        ModelLoadConfig cfg;
        cfg.model_dir = path;
        cfg.kv_bits = 16; cfg.kv_bits_explicit = true;
        cfg.max_seq_len = 512; cfg.max_seq_explicit = true;
        cfg.allow_lossy_q4 = false;
        auto m = ModelRegistry::load(ctx, cfg);
        CHECK(verify_model_e2e_and_batch(*m, prompt, ref, V, "Mixed-GGUF(11-types)"), "Mixed GGUF failed");
    }

    // 3b/3c/3d. Native Safetensors: F16, F32, MLX-Q8 (g64 F16), MLX-Q6 (g64 BF16), FP8_E4M3 (block-128 F32)
    struct StCase { const char* name; QuantKind qk; uint8_t sc_dt; };
    const StCase cases[] = {
        {"Safetensors_F16",        QuantKind::F16,        3u},
        {"Safetensors_F32",        QuantKind::F32,        3u},
        {"Safetensors_MLX_Q8_f16", QuantKind::MLX_Q8_G64, 1u},
        {"Safetensors_MLX_Q6_bf16",QuantKind::MLX_Q6_G64, 0u},
        {"Safetensors_FP8_blk128", QuantKind::FP8_E4M3,   2u},
    };
    for (const auto& cs : cases) {
        const std::string dir = tmp_root + "/" + cs.name;
        fs::create_directories(dir);
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{\"model_type\":\"llama\",\"hidden_size\":" << D
               << ",\"intermediate_size\":" << I
               << ",\"num_hidden_layers\":" << NL
               << ",\"num_attention_heads\":" << Hq
               << ",\"num_key_value_heads\":" << Hkv
               << ",\"head_dim\":" << Dh
               << ",\"vocab_size\":" << V
               << ",\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0"
               << ",\"max_position_embeddings\":1024,\"tie_word_embeddings\":false";
            if (cs.qk == QuantKind::MLX_Q8_G64) {
                cf << ",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}";
            } else if (cs.qk == QuantKind::MLX_Q6_G64) {
                cf << ",\"quantization\":{\"bits\":6,\"group_size\":64,\"mode\":\"affine\"}";
            } else if (cs.qk == QuantKind::FP8_E4M3) {
                cf << ",\"quantization_config\":{\"quant_method\":\"fp8\"}";
            }
            cf << "}";
        }
        SimpleSafetensorsWriter sb;
        auto add_mat = [&](const std::string& pfx, int N, int K, float amp) -> std::vector<double> {
            SynthMat sm;
            if (cs.qk == QuantKind::F16 || cs.qk == QuantKind::F32) {
                sm = make_synth_dense(cs.qk, N, K, rng, amp);
                sb.add_raw(pfx + ".weight", cs.qk == QuantKind::F16 ? "F16" : "F32", {N, K}, sm.w_bytes);
            } else if (cs.qk == QuantKind::MLX_Q8_G64 || cs.qk == QuantKind::MLX_Q6_G64) {
                sm = make_synth_mlx_affine(cs.qk, N, K, 64u, cs.sc_dt, rng);
                const int64_t w1 = (cs.qk == QuantKind::MLX_Q8_G64) ? (K / 4) : ((K * 6) / 32);
                const char* sdt = (cs.sc_dt == 0u) ? "BF16" : ((cs.sc_dt == 1u) ? "F16" : "F32");
                sb.add_raw(pfx + ".weight", "U32", {N, w1}, sm.w_bytes);
                sb.add_raw(pfx + ".scales", sdt,   {N, K / 64}, sm.s_bytes);
                sb.add_raw(pfx + ".biases", sdt,   {N, K / 64}, sm.b_bytes);
            } else {
                sm = make_synth_fp8(N, K, 3, 128u, 128u, cs.sc_dt, rng);
                const int64_t sn = (N + 127) / 128;
                const int64_t sk = (K + 127) / 128;
                sb.add_raw(pfx + ".weight", "F8_E4M3", {N, K}, sm.w_bytes);
                sb.add_raw(pfx + ".weight_scale_inv", "F32", {sn, sk}, sm.s_bytes);
            }
            return sm.ref_f64;
        };

        const auto emb = add_mat("model.embed_tokens", V, D, 0.25f);
        const auto fn  = mk_norm(D);
        sb.add_bf16_1d("model.norm.weight", fn);
        const auto lm  = add_mat("lm_head", V, D, 0.08f);

        std::vector<CpuRefLayer> cl(NL);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            cl[l].interleaved_rope = false;
            cl[l].rope_theta = 500000.0;
            cl[l].pre_m = mk_norm(D);
            cl[l].pre_f = mk_norm(D);
            sb.add_bf16_1d(p + "input_layernorm.weight", cl[l].pre_m);
            sb.add_bf16_1d(p + "post_attention_layernorm.weight", cl[l].pre_f);
            cl[l].q    = add_mat(p + "self_attn.q_proj", QN,  D, 0.06f);
            cl[l].k    = add_mat(p + "self_attn.k_proj", KVN, D, 0.06f);
            cl[l].v    = add_mat(p + "self_attn.v_proj", KVN, D, 0.06f);
            cl[l].o    = add_mat(p + "self_attn.o_proj", D,   QN, 0.06f);
            cl[l].gate = add_mat(p + "mlp.gate_proj",    I,   D, 0.06f);
            cl[l].up   = add_mat(p + "mlp.up_proj",      I,   D, 0.06f);
            cl[l].down = add_mat(p + "mlp.down_proj",    D,   I, 0.06f);
        }
        sb.write(dir + "/model.safetensors");

        const auto ref = run_cpu_ref(prompt, V, D, I, Hq, Hkv, Dh, 1e-5f, emb, fn, lm, cl);
        ModelLoadConfig cfg;
        cfg.model_dir = dir;
        cfg.kv_bits = 16; cfg.kv_bits_explicit = true;
        cfg.max_seq_len = 512; cfg.max_seq_explicit = true;
        cfg.allow_lossy_q4 = false;
        auto m = ModelRegistry::load(ctx, cfg);
        CHECK(verify_model_e2e_and_batch(*m, prompt, ref, V, cs.name), "%s failed", cs.name);
    }
    return true;
}

bool bench_sol_roofline(MetalContext& ctx) {
    LinearExec exec;
    LinearExecConfig cfg;
    cfg.cache_tag = "bench_univ_sol";
    exec.init(ctx, {}, {}, cfg);

    constexpr uint32_t N = 4096u, K = 4096u;
    constexpr double kDramPeakGBs = 508.0; // M4 Max measured cold DRAM peak
    constexpr double kMmaPeakTF   = 16.01; // M4 Max Apple9 FP16 MMA peak

    struct BenchSpec {
        const char* name;
        QuantKind qk;
        uint32_t group_size;
        uint32_t scale_block_n;
        uint8_t  scale_dtype;
        size_t   s_bytes_per_mat;
        size_t   b_bytes_per_mat;
    };
    const BenchSpec specs[] = {
        {"BF16",     QuantKind::BF16,        1u,   0u,   3u, 0u, 0u},
        {"F16",      QuantKind::F16,         1u,   0u,   3u, 0u, 0u},
        {"FP8_blk",  QuantKind::FP8_E4M3,  128u, 128u,   2u, (N/128u)*(K/128u)*4u, 0u},
        {"MLX_Q8",   QuantKind::MLX_Q8_G64, 64u,   0u,   0u, N*(K/64u)*2u, N*(K/64u)*2u},
        {"MLX_Q6",   QuantKind::MLX_Q6_G64, 64u,   0u,   0u, N*(K/64u)*2u, N*(K/64u)*2u},
        {"Q8_0",     QuantKind::GGUF_Q8_0,  32u,   0u,   3u, 0u, 0u},
        {"Q6_K",     QuantKind::GGUF_Q6_K, 256u,   0u,   3u, 0u, 0u},
        {"Q4_K",     QuantKind::GGUF_Q4_K, 256u,   0u,   3u, 0u, 0u},
        {"Q3_K",     QuantKind::GGUF_Q3_K, 256u,   0u,   3u, 0u, 0u},
        {"Q2_K",     QuantKind::GGUF_Q2_K, 256u,   0u,   3u, 0u, 0u},
        {"MXFP4",    QuantKind::MXFP4,      32u,   0u,   3u, 0u, 0u},
    };

    id<MTLBuffer> bx128 = ctx.alloc_shared(128u * K * sizeof(uint16_t));
    id<MTLBuffer> by128 = ctx.alloc_shared(128u * N * sizeof(float));
    std::memset([bx128 contents], 0x3C, 128u * K * sizeof(uint16_t));

    std::printf("\n    === M4 Max Universal Linear SOL Roofline (4096x4096, Cold DRAM M=1, MMA M=128) ===\n");
    std::printf("    %-10s | %6s | %9s | %7s | %9s | %7s\n",
                "Format", "B/elem", "M=1 GB/s", "% 508", "M=128 TF", "% 16.01");
    std::printf("    -----------+--------+-----------+---------+-----------+--------\n");

    for (const auto& sp : specs) {
        const uint32_t rb = quant_kind_row_bytes(sp.qk, K);
        const size_t w_sz = static_cast<size_t>(N) * rb;
        const size_t total_mat_bytes = w_sz + sp.s_bytes_per_mat + sp.b_bytes_per_mat;
        // Cycle enough distinct matrices to exceed 144 MB (> 3x M4 Max 48 MB SLC) for honest cold DRAM M=1!
        const uint32_t n_mats = std::clamp<uint32_t>(
            static_cast<uint32_t>((144ull << 20u) / std::max<size_t>(1u, total_mat_bytes) + 1u), 4u, 20u);

        std::vector<id<MTLBuffer>> bws(n_mats), bss(n_mats), bbs(n_mats);
        std::vector<MatRef> ms(n_mats);
        for (uint32_t i = 0u; i < n_mats; ++i) {
            bws[i] = ctx.alloc_private(w_sz);
            if (sp.s_bytes_per_mat > 0u) bss[i] = ctx.alloc_private(sp.s_bytes_per_mat);
            if (sp.b_bytes_per_mat > 0u) bbs[i] = ctx.alloc_private(sp.b_bytes_per_mat);
            ms[i].w.buffer = bws[i]; ms[i].w.nbytes = w_sz;
            if (bss[i] != nil) { ms[i].s.buffer = bss[i]; ms[i].s.nbytes = sp.s_bytes_per_mat; }
            if (bbs[i] != nil) { ms[i].b.buffer = bbs[i]; ms[i].b.nbytes = sp.b_bytes_per_mat; }
            ms[i].out_dim = N; ms[i].in_dim = K;
            ms[i].quant = sp.qk; ms[i].row_bytes = rb;
            ms[i].group_size = sp.group_size; ms[i].scale_block_n = sp.scale_block_n;
            ms[i].scale_dtype = sp.scale_dtype;
        }

        // Warmup GPU clocks + pipelines before timing
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t w = 0u; w < 8u; ++w) {
                exec.encode_linear(enc, ms[w % n_mats], bx128, 0u, by128, 0u, 1u, false);
                exec.encode_linear(enc, ms[w % n_mats], bx128, 0u, by128, 0u, 128u, false);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        // Measure M=1 cold DRAM across all n_mats * 2 passes
        const uint32_t m1_iters = n_mats * 2u;
        double m1_gpu_s = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t i = 0u; i < m1_iters; ++i) {
                exec.encode_linear(enc, ms[i % n_mats], bx128, 0u, by128, 0u, 1u, false);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            m1_gpu_s = cb.GPUEndTime - cb.GPUStartTime;
        }
        const double bytes_m1 = static_cast<double>(m1_iters) * static_cast<double>(total_mat_bytes + K * 2u + N * 4u);
        const double gbs = (m1_gpu_s > 0.0) ? (bytes_m1 / m1_gpu_s / 1e9) : 0.0;

        // Measure M=128 compute throughput across 16 dispatches
        constexpr uint32_t m128_iters = 16u;
        double m128_gpu_s = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t i = 0u; i < m128_iters; ++i) {
                exec.encode_linear(enc, ms[i % n_mats], bx128, 0u, by128, 0u, 128u, false);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            m128_gpu_s = cb.GPUEndTime - cb.GPUStartTime;
        }
        const double flops = static_cast<double>(m128_iters) * 2.0 * 128.0 * N * K;
        const double tflops = (m128_gpu_s > 0.0) ? (flops / m128_gpu_s / 1e12) : 0.0;

        const double bpe = static_cast<double>(total_mat_bytes) / (static_cast<double>(N) * K);
        std::printf("    %-10s | %6.3f | %9.1f | %6.1f%% | %9.2f | %6.1f%%\n",
                    sp.name, bpe, gbs, 100.0 * gbs / kDramPeakGBs, tflops, 100.0 * tflops / kMmaPeakTF);
    }
    return true;
}

// ----------------------------------------------------------------------------
// Test 5: Universal Move 1 ANE-Split v2 Parity across ALL 20 QuantKinds,
//         non-256-aligned K-quants, 2-Half Ping-Pong, Mixed-Precision Tile+Univ,
//         GeGLU (Gemma 3), SANDWICH_NORM (LFM3), and MoE Shared-Expert ANE Offload.
// ----------------------------------------------------------------------------
bool test_universal_ane_split_v2(MetalContext& ctx, const std::string& tmp_root) {
    Rng rng;
    auto mk_norm = [&](int n) {
        std::vector<float> v(n);
        for (int i = 0; i < n; ++i) v[i] = bf16_bits_to_f32(f32_to_bf16_bits(0.85f + 0.3f * rng.uniform(0.0f, 1.0f)));
        return v;
    };
    auto make_q4_mlx = [&](uint32_t N, uint32_t K) -> SynthMat {
        SynthMat sm;
        sm.kind = QuantKind::Q4_G64_MLX;
        sm.N = N; sm.K = K; sm.group_size = 64u; sm.scale_dtype = 0u;
        sm.row_bytes = quant_kind_row_bytes(QuantKind::Q4_G64_MLX, K);
        sm.w_bytes.resize(static_cast<size_t>(N) * sm.row_bytes, 0u);
        sm.ref_f64.resize(static_cast<size_t>(N) * K, 0.0);
        const uint32_t gpr = K / 64u;
        for (uint32_t r = 0u; r < N; ++r) {
            uint32_t* rp = reinterpret_cast<uint32_t*>(sm.w_bytes.data() + static_cast<size_t>(r) * sm.row_bytes);
            for (uint32_t g = 0u; g < gpr; ++g) {
                float sc = 0.0f, bi = 0.0f;
                append_typed_scalar(sm.s_bytes, rng.uniform(0.004f, 0.02f), 0u, sc);
                append_typed_scalar(sm.b_bytes, rng.uniform(-0.15f, -0.02f), 0u, bi);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    uint32_t pack = 0u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t q = static_cast<uint32_t>(rng.next_u64() & 15u);
                        pack |= (q << (j * 4u));
                        sm.ref_f64[static_cast<size_t>(r) * K + g * 64u + w * 8u + j] =
                            static_cast<double>(q) * sc + bi;
                    }
                    rp[g * 8u + w] = pack;
                }
            }
        }
        return sm;
    };

    // 5A. Direct GPU staging kernel parity across ALL 20 QuantKinds (1-pass col=256, 2-pass col=768,
    //     non-256-aligned col_start=192, and fused univ_ane_stage_gateup_i8).
    {
        LinearExec exec;
        LinearExecConfig lcfg{};
        lcfg.cache_tag = "test_ane_stage_all20";
        for (uint8_t q = 0u; q < static_cast<uint8_t>(QuantKind::COUNT); ++q) {
            lcfg.quant_kinds.push_back(static_cast<QuantKind>(q));
        }
        exec.init(ctx, {}, {}, lcfg);

        constexpr uint32_t N = 128u, K = 1024u;
        constexpr float kQ8Sc = 0.00787353515625f;
        const struct StageCase { const char* name; QuantKind qk; GgmlType gt; } all20[] = {
            {"Q4_G64_MLX",  QuantKind::Q4_G64_MLX,  GgmlType::F32},
            {"BF16",        QuantKind::BF16,        GgmlType::F32},
            {"F16",         QuantKind::F16,         GgmlType::F32},
            {"F32",         QuantKind::F32,         GgmlType::F32},
            {"FP8_E4M3",    QuantKind::FP8_E4M3,    GgmlType::F32},
            {"MLX_Q8_G64",  QuantKind::MLX_Q8_G64,  GgmlType::F32},
            {"MLX_Q6_G64",  QuantKind::MLX_Q6_G64,  GgmlType::F32},
            {"GGUF_Q8_0",   QuantKind::GGUF_Q8_0,   GgmlType::Q8_0},
            {"GGUF_Q4_0",   QuantKind::GGUF_Q4_0,   GgmlType::Q4_0},
            {"GGUF_Q4_1",   QuantKind::GGUF_Q4_1,   GgmlType::Q4_1},
            {"GGUF_Q5_0",   QuantKind::GGUF_Q5_0,   GgmlType::Q5_0},
            {"GGUF_Q5_1",   QuantKind::GGUF_Q5_1,   GgmlType::Q5_1},
            {"GGUF_Q4_K",   QuantKind::GGUF_Q4_K,   GgmlType::Q4_K},
            {"GGUF_Q5_K",   QuantKind::GGUF_Q5_K,   GgmlType::Q5_K},
            {"GGUF_Q6_K",   QuantKind::GGUF_Q6_K,   GgmlType::Q6_K},
            {"GGUF_Q3_K",   QuantKind::GGUF_Q3_K,   GgmlType::Q3_K},
            {"GGUF_Q2_K",   QuantKind::GGUF_Q2_K,   GgmlType::Q2_K},
            {"GGUF_IQ4_NL", QuantKind::GGUF_IQ4_NL, GgmlType::IQ4_NL},
            {"GGUF_IQ4_XS", QuantKind::GGUF_IQ4_XS, GgmlType::IQ4_XS},
            {"MXFP4",       QuantKind::MXFP4,       GgmlType::F32},
        };
        auto check_stage = [&](const char* nm, const SynthMat& sm, uint32_t row_start, uint32_t row_count,
                               uint32_t col_start, uint32_t col_count, bool fused_gu) -> bool {
            id<MTLBuffer> bw = nil, bs = nil, bb = nil;
            const MatRef mr = sm.to_mat_ref(ctx, bw, bs, bb);

            const uint32_t stride = ((row_count + 63u) & ~63u);
            id<MTLBuffer> b_dg = ctx.alloc_shared(static_cast<size_t>(col_count) * stride);
            id<MTLBuffer> b_sg = ctx.alloc_shared(static_cast<size_t>(row_count) * sizeof(uint16_t));
            id<MTLBuffer> b_du = fused_gu ? ctx.alloc_shared(static_cast<size_t>(col_count) * stride) : nil;
            id<MTLBuffer> b_su = fused_gu ? ctx.alloc_shared(static_cast<size_t>(row_count) * sizeof(uint16_t)) : nil;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (fused_gu) {
                    exec.encode_ane_stage_gateup_i8(enc, mr, mr, row_start, row_count, col_start, col_count,
                                                    b_dg, stride, b_sg, b_du, stride, b_su, 64u, 0.125f);
                } else {
                    exec.encode_ane_stage_mat_i8(enc, mr, row_start, row_count, col_start, col_count,
                                                 b_dg, stride, b_sg, 64u, 0.125f);
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                MetalContext::check_command_buffer(cb, "univ_ane_stage_parity");
            }
            const int8_t* dg = static_cast<const int8_t*>([b_dg contents]);
            const __fp16* sg = static_cast<const __fp16*>([b_sg contents]);
            double err2 = 0.0, ref2 = 0.0, max_sc_rel = 0.0;
            int max_i8_diff = 0;
            std::vector<float> row_rot(col_count);
            for (uint32_t r = 0u; r < row_count; ++r) {
                float amax = 0.0f;
                for (uint32_t c = 0u; c < col_count; ++c) {
                    row_rot[c] = static_cast<float>(sm.ref_f64[static_cast<size_t>(row_start + r) * K + col_start + c]);
                }
                fwht_block_contig_f32(row_rot.data(), col_count, 64u, 0.125f);
                for (uint32_t c = 0u; c < col_count; ++c) amax = std::max(amax, std::fabs(row_rot[c]));
                const float ref_sc_f16 = static_cast<float>(static_cast<__fp16>(std::max(amax, 1.0e-5f)));
                const float got_sc_f16 = static_cast<float>(sg[r]);
                const double sc_rel = std::fabs(double(got_sc_f16) - double(ref_sc_f16)) / std::max(double(ref_sc_f16), 1e-6);
                max_sc_rel = std::max(max_sc_rel, sc_rel);
                const float inv_ref = (amax > 0.0f) ? (1.0f / (ref_sc_f16 * kQ8Sc)) : 0.0f;
                const double sc = static_cast<double>(got_sc_f16) * static_cast<double>(kQ8Sc);
                for (uint32_t c = 0u; c < col_count; ++c) {
                    const int got_q = static_cast<int>(dg[static_cast<size_t>(c) * stride + r]);
                    const int ref_q = std::clamp(static_cast<int>(std::lrintf(row_rot[c] * inv_ref)), -127, 127);
                    max_i8_diff = std::max(max_i8_diff, std::abs(got_q - ref_q));
                    const double got = static_cast<double>(got_q) * sc;
                    const double ref = static_cast<double>(row_rot[c]);
                    const double d = got - ref;
                    err2 += d * d;
                    ref2 += ref * ref;
                }
            }
            const double rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
            CHECK(std::isfinite(rel_l2) && max_i8_diff <= 1 && max_sc_rel < 2e-3 && rel_l2 < 0.04,
                  "Stage parity failed for %s (col_start=%u col_count=%u fused=%d): max_i8=%d max_sc_rel=%.5f rel_l2=%.5f",
                  nm, col_start, col_count, fused_gu ? 1 : 0, max_i8_diff, max_sc_rel, rel_l2);
            if (fused_gu) {
                CHECK(std::memcmp([b_dg contents], [b_du contents], static_cast<size_t>(col_count) * stride) == 0 &&
                      std::memcmp([b_sg contents], [b_su contents], static_cast<size_t>(row_count) * 2u) == 0,
                      "Fused gateup staging mismatch between gate & up halves for %s", nm);
            }
            return true;
        };

        for (const auto& sc : all20) {
            SynthMat sm;
            if (sc.qk == QuantKind::Q4_G64_MLX) sm = make_q4_mlx(N, K);
            else if (sc.qk == QuantKind::BF16 || sc.qk == QuantKind::F16 || sc.qk == QuantKind::F32) sm = make_synth_dense(sc.qk, N, K, rng, 0.25f);
            else if (sc.qk == QuantKind::FP8_E4M3) sm = make_synth_fp8(N, K, 3, 128u, 128u, 2u, rng);
            else if (sc.qk == QuantKind::MLX_Q8_G64 || sc.qk == QuantKind::MLX_Q6_G64) sm = make_synth_mlx_affine(sc.qk, N, K, 64u, 1u, rng);
            else if (sc.qk == QuantKind::MXFP4) sm = make_synth_mxfp4(N, K, rng);
            else sm = make_synth_ggml(sc.qk, sc.gt, N, K, rng, 0.02f);

            // 1-pass (col_count=256) with non-256-aligned col_start=192 + fused gateup
            if (!check_stage(sc.name, sm, 32u, 64u, 192u, 256u, true)) return false;
            // 2-pass (col_count=768) with non-256-aligned col_start=192
            if (!check_stage(sc.name, sm, 16u, 48u, 192u, 768u, false)) return false;
        }
        std::printf("    5A. Direct GPU staging parity (1-pass + 2-pass + fused gate/up, col_start=192): 20/20 QuantKinds PASS\n");
    }

    auto cosine_sim = [](const float* a, const float* b, int n) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < n; ++i) {
            dot += double(a[i]) * double(b[i]);
            na  += double(a[i]) * double(a[i]);
            nb  += double(b[i]) * double(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };
    auto check_ane_pair = [&](const char* label, const std::string& path, int V, int ane_inter,
                              int M_run, uint64_t expect_calls, bool expect_2half = false,
                              int ane_rows = 64) -> bool {
        std::vector<int> toks(M_run);
        for (int i = 0; i < M_run; ++i) toks[i] = (i * 13 + 7) % V;
        ModelLoadConfig gcfg{};
        gcfg.model_dir = path;
        gcfg.kv_bits = 16; gcfg.kv_bits_explicit = true;
        gcfg.max_seq_len = 512; gcfg.max_seq_explicit = true;
        gcfg.allow_lossy_q4 = false;
        gcfg.ane_dir = "off";
        gcfg.ane_split_inter = 0;

        ModelLoadConfig acfg = gcfg;
        acfg.ane_dir = "auto";
        acfg.ane_rows = ane_rows;
        acfg.ane_split_inter = ane_inter;

        auto mg = ModelRegistry::load(ctx, gcfg);
        auto ma = ModelRegistry::load(ctx, acfg);
        CHECK(ma->has_ane(), "%s: has_ane() was false!", label);
        if (expect_2half) {
            CHECK(ma->preferred_prefill_chunk_tokens() == 2 * ane_rows,
                  "%s: expected 2-half preferred chunk %d, got %d",
                  label, 2 * ane_rows, ma->preferred_prefill_chunk_tokens());
        }
        int am_g = -1, am_a = -1;
        const float* lg = mg->forward(toks.data(), M_run, &am_g);
        const float* la = ma->forward(toks.data(), M_run, &am_a);
        for (int v = 0; v < V; ++v) CHECK(std::isfinite(la[v]), "%s: non-finite logit[%d]", label, v);
        CHECK(ma->ane_offload_calls() == expect_calls,
              "%s: expected %llu ANE calls, got %llu", label,
              static_cast<unsigned long long>(expect_calls),
              static_cast<unsigned long long>(ma->ane_offload_calls()));
        const double cos_v = cosine_sim(lg, la, V);
        if (cos_v <= 0.990) {
            std::fprintf(stderr, "    [diag] %s lg[0..3]=(%.4g,%.4g,%.4g,%.4g) la[0..3]=(%.4g,%.4g,%.4g,%.4g)\n",
                         label, lg[0], lg[1], lg[2], lg[3], la[0], la[1], la[2], la[3]);
        }
        CHECK(cos_v > 0.990, "%s: ANE-Split parity cos=%.6f (am=%d vs %d)", label, cos_v, am_a, am_g);
        std::printf("    5B. %-38s M=%3d calls=%2llu cos=%.6f [%s]\n",
                    label, M_run, static_cast<unsigned long long>(ma->ane_offload_calls()),
                    cos_v, ma->info().quant_desc.c_str());
        return true;
    };

    // 5B-1. Mixed GGUF covering all 12 GGML quant kinds across 4 layers with NON-256-ALIGNED I_ane=320 / I_gpu=192
    //       tested at BOTH 1-half (M=64) and 2-half (M=128)!
    {
        constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 4;
        SimpleGgufWriter gb;
        gb.add_str("general.architecture", "llama");
        gb.add_u32("llama.block_count", NL);
        gb.add_u32("llama.embedding_length", D);
        gb.add_u32("llama.feed_forward_length", I);
        gb.add_u32("llama.attention.head_count", Hq);
        gb.add_u32("llama.attention.head_count_kv", Hkv);
        gb.add_u32("llama.attention.key_length", Dh);
        gb.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gb.add_f32("llama.rope.freq_base", 500000.0f);
        gb.add_u32("llama.context_length", 1024u);
        gb.add_u32("tokenizer.ggml.bos_token_id", 0u);
        gb.add_u32("tokenizer.ggml.eos_token_id", 1u);
        std::vector<std::string> vocab(V);
        for (int i = 0; i < V; ++i) vocab[i] = "t" + std::to_string(i);
        gb.add_str_arr("tokenizer.ggml.tokens", vocab);

        auto add_gg = [&](const std::string& nm, uint32_t N, uint32_t K, QuantKind qk, GgmlType gt) {
            SynthMat sm = make_synth_ggml(qk, gt, N, K, rng, 0.015f);
            gb.add_tensor(nm, {K, N}, gt, sm.w_bytes);
        };
        add_gg("token_embd.weight", V, D, QuantKind::GGUF_Q8_0, GgmlType::Q8_0);
        gb.add_f32_1d("output_norm.weight", mk_norm(D));
        add_gg("output.weight", V, D, QuantKind::GGUF_Q6_K, GgmlType::Q6_K);

        const std::pair<QuantKind, GgmlType> mlp_triples[NL][3] = {
            {{QuantKind::GGUF_Q4_K,   GgmlType::Q4_K},   {QuantKind::GGUF_Q5_K,   GgmlType::Q5_K},   {QuantKind::GGUF_Q6_K,   GgmlType::Q6_K}},
            {{QuantKind::GGUF_Q3_K,   GgmlType::Q3_K},   {QuantKind::GGUF_Q2_K,   GgmlType::Q2_K},   {QuantKind::GGUF_Q8_0,   GgmlType::Q8_0}},
            {{QuantKind::GGUF_Q4_0,   GgmlType::Q4_0},   {QuantKind::GGUF_Q4_1,   GgmlType::Q4_1},   {QuantKind::GGUF_Q5_0,   GgmlType::Q5_0}},
            {{QuantKind::GGUF_Q5_1,   GgmlType::Q5_1},   {QuantKind::GGUF_IQ4_NL, GgmlType::IQ4_NL}, {QuantKind::GGUF_IQ4_XS, GgmlType::IQ4_XS}},
        };
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            gb.add_f32_1d(p + "attn_norm.weight", mk_norm(D));
            gb.add_f32_1d(p + "ffn_norm.weight",  mk_norm(D));
            add_gg(p + "attn_q.weight",      Hq * Dh, D, QuantKind::GGUF_Q4_K, GgmlType::Q4_K);
            add_gg(p + "attn_k.weight",      Hkv * Dh, D, QuantKind::GGUF_Q4_K, GgmlType::Q4_K);
            add_gg(p + "attn_v.weight",      Hkv * Dh, D, QuantKind::GGUF_Q4_K, GgmlType::Q4_K);
            add_gg(p + "attn_output.weight", D, Hq * Dh, QuantKind::GGUF_Q4_K, GgmlType::Q4_K);
            add_gg(p + "ffn_gate.weight", I, D, mlp_triples[l][0].first, mlp_triples[l][0].second);
            add_gg(p + "ffn_up.weight",   I, D, mlp_triples[l][1].first, mlp_triples[l][1].second);
            add_gg(p + "ffn_down.weight", D, I, mlp_triples[l][2].first, mlp_triples[l][2].second);
        }
        const std::string p_gg = tmp_root + "/ane_all12_gguf.gguf";
        gb.write(p_gg);
        // I_ane=320 => I_gpu=192 (non-256-aligned across 256-elem K-quants & IQ4_XS!)
        if (!check_ane_pair("GGUF-12quants (I_ane=320/512, 1-half)", p_gg, V, 320, 64, NL, true)) return false;
        if (!check_ane_pair("GGUF-12quants (I_ane=320/512, 2-half)", p_gg, V, 320, 128, 2u * NL, true)) return false;
    }

    // 5B-2. Safetensors ANE-Split (2-half M=128) for F16, F32, MLX-Q8 (g64/g128), MLX-Q6, FP8 (per-row + blk128),
    //       and Mixed-Precision MLX (Tile576 Q4 gate/up + MLX-Q8 down_proj!).
    {
        constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
        struct StAneSpec { const char* name; int mode; };
        // mode: 0=F16, 1=F32, 2=MLX_Q8_g64, 3=MLX_Q8_g128, 4=MLX_Q6_g64, 5=FP8_perrow, 6=FP8_blk128, 7=Mixed_Q4Tile_Q8Down
        const StAneSpec specs[] = {
            {"ST_F16_2half",             0},
            {"ST_F32_2half",             1},
            {"ST_MLX_Q8_g64_2half",      2},
            {"ST_MLX_Q8_g128_2half",     3},
            {"ST_MLX_Q6_g64_2half",      4},
            {"ST_FP8_perrow_2half",      5},
            {"ST_FP8_blk128_2half",      6},
            {"ST_Mixed_TileQ4_Q8dn_2h",  7},
        };
        for (const auto& sp : specs) {
            const std::string dir = tmp_root + "/" + sp.name;
            fs::create_directories(dir);
            {
                std::ofstream cf(dir + "/config.json");
                cf << "{\"model_type\":\"llama\",\"hidden_size\":" << D
                   << ",\"intermediate_size\":" << I
                   << ",\"num_hidden_layers\":" << NL
                   << ",\"num_attention_heads\":" << Hq
                   << ",\"num_key_value_heads\":" << Hkv
                   << ",\"head_dim\":" << Dh
                   << ",\"vocab_size\":" << V
                   << ",\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0"
                   << ",\"max_position_embeddings\":1024,\"tie_word_embeddings\":false}";
            }
            SimpleSafetensorsWriter sb;
            auto add_m = [&](const std::string& pfx, int N, int K, bool is_down) {
                int m = sp.mode;
                if (m == 7) m = is_down ? 2 : 99; // 99 = Q4_G64_MLX
                if (m == 0 || m == 1) {
                    const QuantKind qk = (m == 0) ? QuantKind::F16 : QuantKind::F32;
                    auto sm = make_synth_dense(qk, N, K, rng, 0.08f);
                    sb.add_raw(pfx + ".weight", (m == 0) ? "F16" : "F32", {N, K}, sm.w_bytes);
                } else if (m == 99) {
                    auto sm = make_q4_mlx(N, K);
                    sb.add_raw(pfx + ".weight", "U32",  {N, K / 8}, sm.w_bytes);
                    sb.add_raw(pfx + ".scales", "BF16", {N, K / 64}, sm.s_bytes);
                    sb.add_raw(pfx + ".biases", "BF16", {N, K / 64}, sm.b_bytes);
                } else if (m == 2 || m == 3 || m == 4) {
                    const QuantKind qk = (m == 4) ? QuantKind::MLX_Q6_G64 : QuantKind::MLX_Q8_G64;
                    const uint32_t gs = (m == 3) ? 128u : 64u;
                    auto sm = make_synth_mlx_affine(qk, N, K, gs, 1u, rng, /*zero_mean=*/true);
                    const int64_t w1 = (qk == QuantKind::MLX_Q8_G64) ? (K / 4) : ((K * 6) / 32);
                    sb.add_raw(pfx + ".weight", "U32", {N, w1}, sm.w_bytes);
                    sb.add_raw(pfx + ".scales", "F16", {N, K / static_cast<int64_t>(gs)}, sm.s_bytes);
                    sb.add_raw(pfx + ".biases", "F16", {N, K / static_cast<int64_t>(gs)}, sm.b_bytes);
                } else if (m == 5) {
                    auto sm = make_synth_fp8(N, K, 2, 0u, 0u, 2u, rng);
                    sb.add_raw(pfx + ".weight", "F8_E4M3", {N, K}, sm.w_bytes);
                    sb.add_raw(pfx + ".weight_scale", "F32", {N}, sm.s_bytes);
                } else {
                    auto sm = make_synth_fp8(N, K, 3, 128u, 128u, 2u, rng);
                    sb.add_raw(pfx + ".weight", "F8_E4M3", {N, K}, sm.w_bytes);
                    sb.add_raw(pfx + ".weight_scale_inv", "F32", {(N + 127) / 128, (K + 127) / 128}, sm.s_bytes);
                }
            };
            add_m("model.embed_tokens", V, D, false);
            sb.add_bf16_1d("model.norm.weight", mk_norm(D));
            add_m("lm_head", V, D, false);
            for (int l = 0; l < NL; ++l) {
                const std::string p = "model.layers." + std::to_string(l) + ".";
                sb.add_bf16_1d(p + "input_layernorm.weight", mk_norm(D));
                sb.add_bf16_1d(p + "post_attention_layernorm.weight", mk_norm(D));
                add_m(p + "self_attn.q_proj", Hq * Dh, D, false);
                add_m(p + "self_attn.k_proj", Hkv * Dh, D, false);
                add_m(p + "self_attn.v_proj", Hkv * Dh, D, false);
                add_m(p + "self_attn.o_proj", D, Hq * Dh, false);
                add_m(p + "mlp.gate_proj", I, D, false);
                add_m(p + "mlp.up_proj",   I, D, false);
                add_m(p + "mlp.down_proj", D, I, true);
            }
            sb.write(dir + "/model.safetensors");
            if (!check_ane_pair(sp.name, dir, V, 320, 128, 2u * NL, true)) return false;
        }
    }

    // 5C. GeGLU + SANDWICH_NORM (Gemma 3) on BF16 and MLX-Q4 (Tile288 down + raw Q4 GeGLU) at 1-half AND 2-half!
    {
        constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
        for (bool is_q4 : {false, true}) {
            const std::string dir = tmp_root + (is_q4 ? "/gemma3_q4_geglu" : "/gemma3_bf16_geglu");
            fs::create_directories(dir);
            {
                std::ofstream cf(dir + "/config.json");
                cf << "{\"model_type\":\"gemma3_text\",\"hidden_size\":" << D
                   << ",\"intermediate_size\":" << I
                   << ",\"num_hidden_layers\":" << NL
                   << ",\"num_attention_heads\":" << Hq
                   << ",\"num_key_value_heads\":" << Hkv
                   << ",\"head_dim\":" << Dh
                   << ",\"vocab_size\":" << V
                   << ",\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"rope_local_base_freq\":10000.0"
                   << ",\"sliding_window\":128,\"sliding_window_pattern\":2,\"query_pre_attn_scalar\":64"
                   << ",\"hidden_activation\":\"gelu_pytorch_tanh\""
                   << ",\"max_position_embeddings\":1024,\"tie_word_embeddings\":true}";
            }
            SimpleSafetensorsWriter sb;
            auto add_w = [&](const std::string& pfx, int N, int K) {
                if (is_q4) {
                    auto sm = make_q4_mlx(N, K);
                    sb.add_raw(pfx + ".weight", "U32",  {N, K / 8}, sm.w_bytes);
                    sb.add_raw(pfx + ".scales", "BF16", {N, K / 64}, sm.s_bytes);
                    sb.add_raw(pfx + ".biases", "BF16", {N, K / 64}, sm.b_bytes);
                } else {
                    auto sm = make_synth_dense(QuantKind::BF16, N, K, rng, 0.08f);
                    sb.add_raw(pfx + ".weight", "BF16", {N, K}, sm.w_bytes);
                }
            };
            auto mk_p1_norm = [&](int n) {
                std::vector<float> v(n);
                for (int i = 0; i < n; ++i) v[i] = bf16_bits_to_f32(f32_to_bf16_bits(rng.uniform(-0.15f, 0.15f)));
                return v;
            };
            add_w("model.embed_tokens", V, D);
            sb.add_bf16_1d("model.norm.weight", mk_p1_norm(D));
            for (int l = 0; l < NL; ++l) {
                const std::string p = "model.layers." + std::to_string(l) + ".";
                sb.add_bf16_1d(p + "input_layernorm.weight", mk_p1_norm(D));
                sb.add_bf16_1d(p + "post_attention_layernorm.weight", mk_p1_norm(D));
                sb.add_bf16_1d(p + "pre_feedforward_layernorm.weight", mk_p1_norm(D));
                sb.add_bf16_1d(p + "post_feedforward_layernorm.weight", mk_p1_norm(D));
                add_w(p + "self_attn.q_proj", Hq * Dh, D);
                add_w(p + "self_attn.k_proj", Hkv * Dh, D);
                add_w(p + "self_attn.v_proj", Hkv * Dh, D);
                add_w(p + "self_attn.o_proj", D, Hq * Dh);
                sb.add_bf16_1d(p + "self_attn.q_norm.weight", mk_p1_norm(Dh));
                sb.add_bf16_1d(p + "self_attn.k_norm.weight", mk_p1_norm(Dh));
                add_w(p + "mlp.gate_proj", I, D);
                add_w(p + "mlp.up_proj",   I, D);
                add_w(p + "mlp.down_proj", D, I);
            }
            sb.write(dir + "/model.safetensors");
            const std::string lbl = is_q4 ? "Gemma3-GeGLU-MLX_Q4" : "Gemma3-GeGLU-BF16";
            if (!check_ane_pair((lbl + " (1-half)").c_str(), dir, V, 256, 64, NL, true)) return false;
            if (!check_ane_pair((lbl + " (2-half)").c_str(), dir, V, 256, 128, 2u * NL, true)) return false;
        }
    }

    // 5D. LFM3 (SHORT_CONV + FULL_ATTENTION + SANDWICH_NORM) 2-half ping-pong M=128!
    {
        constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
        const std::string dir = tmp_root + "/lfm3_sandwich_2h";
        fs::create_directories(dir);
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{\"model_type\":\"lfm3\",\"hidden_size\":" << D
               << ",\"intermediate_size\":" << I
               << ",\"num_hidden_layers\":" << NL
               << ",\"num_attention_heads\":" << Hq
               << ",\"num_key_value_heads\":" << Hkv
               << ",\"head_dim\":" << Dh
               << ",\"vocab_size\":" << V
               << ",\"norm_eps\":1e-5,\"conv_L_cache\":4,\"conv_bias\":false,\"use_sandwich_norm\":true"
               << ",\"layer_types\":[\"conv\",\"full_attention\"]"
               << ",\"rope_parameters\":{\"full_attention\":{\"rope_type\":\"default\",\"rope_theta\":1000000.0,\"partial_rotary_factor\":0.5}}"
               << ",\"max_position_embeddings\":1024,\"tie_word_embeddings\":true}";
        }
        SimpleSafetensorsWriter sb;
        auto add_bf = [&](const std::string& pfx, int N, int K) {
            auto sm = make_synth_dense(QuantKind::BF16, N, K, rng, 0.08f);
            sb.add_raw(pfx + ".weight", "BF16", {N, K}, sm.w_bytes);
        };
        add_bf("model.embed_tokens", V, D);
        sb.add_bf16_1d("model.embedding_norm.weight", mk_norm(D));
        // Layer 0: SHORT_CONV + SANDWICH_NORM
        sb.add_bf16_1d("model.layers.0.operator_norm.weight", mk_norm(D));
        sb.add_bf16_1d("model.layers.0.post_operator_norm.weight", mk_norm(D));
        sb.add_bf16_1d("model.layers.0.ffn_norm.weight", mk_norm(D));
        sb.add_bf16_1d("model.layers.0.post_ffn_norm.weight", mk_norm(D));
        add_bf("model.layers.0.conv.in_proj", 3 * D, D);
        add_bf("model.layers.0.conv.out_proj", D, D);
        {
            auto cw = make_synth_dense(QuantKind::BF16, D, 4, rng, 0.15f);
            sb.add_raw("model.layers.0.conv.conv.weight", "BF16", {D, 1, 4}, cw.w_bytes);
        }
        add_bf("model.layers.0.feed_forward.w1", I, D);
        add_bf("model.layers.0.feed_forward.w3", I, D);
        add_bf("model.layers.0.feed_forward.w2", D, I);
        // Layer 1: FULL_ATTENTION + SANDWICH_NORM
        sb.add_bf16_1d("model.layers.1.operator_norm.weight", mk_norm(D));
        sb.add_bf16_1d("model.layers.1.post_operator_norm.weight", mk_norm(D));
        sb.add_bf16_1d("model.layers.1.ffn_norm.weight", mk_norm(D));
        sb.add_bf16_1d("model.layers.1.post_ffn_norm.weight", mk_norm(D));
        add_bf("model.layers.1.self_attn.q_proj", Hq * Dh, D);
        add_bf("model.layers.1.self_attn.k_proj", Hkv * Dh, D);
        add_bf("model.layers.1.self_attn.v_proj", Hkv * Dh, D);
        add_bf("model.layers.1.self_attn.o_proj", D, Hq * Dh);
        add_bf("model.layers.1.self_attn.gate_proj", Hq, D);
        sb.add_bf16_1d("model.layers.1.self_attn.q_norm.weight", mk_norm(Dh));
        sb.add_bf16_1d("model.layers.1.self_attn.k_norm.weight", mk_norm(Dh));
        add_bf("model.layers.1.feed_forward.w1", I, D);
        add_bf("model.layers.1.feed_forward.w3", I, D);
        add_bf("model.layers.1.feed_forward.w2", D, I);
        sb.write(dir + "/model.safetensors");
        if (!check_ane_pair("LFM3-SANDWICH_NORM (2-half M=128)",      dir, V, 256, 128, 2u * NL, true)) return false;
        // ANE-Split v2 partial/uneven/multi-chunk edge cases on SANDWICH_NORM:
        //   M=37  -> partial 1-half tail (32 <= 37 <= 64)
        //   M=96  -> partial 2-half (48 + 48)
        //   M=97  -> uneven odd 2-half (48 + 49)
        //   M=160 -> multi-chunk (2-half 128 + 1-half tail 32)
        if (!check_ane_pair("LFM3-SANDWICH_NORM (1-half tail M=37)",  dir, V, 256,  37,      NL, true)) return false;
        if (!check_ane_pair("LFM3-SANDWICH_NORM (2-half part M=96)",  dir, V, 256,  96, 2u * NL, true)) return false;
        if (!check_ane_pair("LFM3-SANDWICH_NORM (2-half odd  M=97)",  dir, V, 256,  97, 2u * NL, true)) return false;
        if (!check_ane_pair("LFM3-SANDWICH_NORM (multi 128+32 M=160)",dir, V, 256, 160, 3u * NL, true)) return false;
    }

    // 5E. MoE Shared-Expert ANE Offload (qwen3_5_moe with gated shared SwiGLU expert, GPU routed || ANE shared)!
    {
        constexpr int V = 256, D = 256, E = 4, K_top = 2, I_moe = 128, I_sh = 256, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
        const std::string dir = tmp_root + "/qwen35_moe_shared_ane";
        fs::create_directories(dir);
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{\"model_type\":\"qwen3_5_moe_text\",\"hidden_size\":" << D
               << ",\"intermediate_size\":0,\"moe_intermediate_size\":" << I_moe
               << ",\"shared_expert_intermediate_size\":" << I_sh
               << ",\"num_experts\":" << E << ",\"num_experts_per_tok\":" << K_top
               << ",\"num_hidden_layers\":" << NL
               << ",\"num_attention_heads\":" << Hq << ",\"num_key_value_heads\":" << Hkv
               << ",\"head_dim\":" << Dh << ",\"vocab_size\":" << V
               << ",\"layer_types\":[\"full_attention\",\"full_attention\"]"
               << ",\"rms_norm_eps\":1e-6,\"rope_theta\":10000000.0,\"partial_rotary_factor\":0.25"
               << ",\"max_position_embeddings\":1024,\"tie_word_embeddings\":false}";
        }
        SimpleSafetensorsWriter sb;
        auto add_bf = [&](const std::string& pfx, int N, int K) {
            auto sm = make_synth_dense(QuantKind::BF16, N, K, rng, 0.08f);
            sb.add_raw(pfx + ".weight", "BF16", {N, K}, sm.w_bytes);
        };
        add_bf("model.embed_tokens", V, D);
        sb.add_bf16_1d("model.norm.weight", mk_norm(D));
        add_bf("lm_head", V, D);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            sb.add_bf16_1d(p + "input_layernorm.weight", mk_norm(D));
            sb.add_bf16_1d(p + "post_attention_layernorm.weight", mk_norm(D));
            add_bf(p + "self_attn.q_proj", 2 * Hq * Dh, D);
            add_bf(p + "self_attn.k_proj", Hkv * Dh, D);
            add_bf(p + "self_attn.v_proj", Hkv * Dh, D);
            add_bf(p + "self_attn.o_proj", D, Hq * Dh);
            sb.add_bf16_1d(p + "self_attn.q_norm.weight", mk_norm(Dh));
            sb.add_bf16_1d(p + "self_attn.k_norm.weight", mk_norm(Dh));
            add_bf(p + "mlp.gate", E, D);
            for (int e = 0; e < E; ++e) {
                const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                add_bf(ep + "gate_proj", I_moe, D);
                add_bf(ep + "up_proj",   I_moe, D);
                add_bf(ep + "down_proj", D, I_moe);
            }
            add_bf(p + "mlp.shared_expert.gate_proj", I_sh, D);
            add_bf(p + "mlp.shared_expert.up_proj",   I_sh, D);
            add_bf(p + "mlp.shared_expert.down_proj", D, I_sh);
            add_bf(p + "mlp.shared_expert_gate",      1, D);
        }
        sb.write(dir + "/model.safetensors");
        if (!check_ane_pair("Qwen3.5-MoE Shared-Expert ANE (M=64)", dir, V, I_sh, 64, NL, false)) return false;
    }

    // 5F. P0-1 regression: Tile576 MLX-Q4 MoE with gated & ungated shared expert + M=320 (>256 kMaxChunkM).
    //     Verifies Tile576 shared expert is NOT dropped vs non-tiled raw reference on GPU-only (prefill + M=1),
    //     and matches under ANE-Split v2 for gated (M=64 & M=320) and ungated (M=64) shared experts.
    {
        constexpr int V = 256, D = 256, E = 4, K_top = 2, I_moe = 128, I_sh = 256, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
        auto make_q4_t576 = [&](uint32_t N, uint32_t K, float sc_lo, float sc_hi) -> SynthMat {
            SynthMat sm;
            sm.kind = QuantKind::Q4_G64_MLX;
            sm.N = N; sm.K = K; sm.group_size = 64u; sm.scale_dtype = 0u;
            sm.row_bytes = quant_kind_row_bytes(QuantKind::Q4_G64_MLX, K);
            sm.w_bytes.resize(static_cast<size_t>(N) * sm.row_bytes, 0u);
            const uint32_t gpr = K / 64u;
            for (uint32_t r = 0u; r < N; ++r) {
                uint32_t* rp = reinterpret_cast<uint32_t*>(sm.w_bytes.data() + static_cast<size_t>(r) * sm.row_bytes);
                for (uint32_t g = 0u; g < gpr; ++g) {
                    float sc = 0.0f, bi = 0.0f;
                    append_typed_scalar(sm.s_bytes, rng.uniform(sc_lo, sc_hi), 0u, sc);
                    // Fractional -7.5 * sc keeps weights zero-mean and forces TILE576 / TILE288 (not TILE544/272).
                    append_typed_scalar(sm.b_bytes, -7.5f * sc, 0u, bi);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        uint32_t pack = 0u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            pack |= (static_cast<uint32_t>(rng.next_u64() & 15u) << (j * 4u));
                        }
                        rp[g * 8u + w] = pack;
                    }
                }
            }
            return sm;
        };

        auto build_qwen35_moe_q4 = [&](const std::string& dir, bool with_shared_gate) {
            fs::create_directories(dir);
            {
                std::ofstream cf(dir + "/config.json");
                cf << "{\"model_type\":\"qwen3_5_moe_text\",\"hidden_size\":" << D
                   << ",\"intermediate_size\":0,\"moe_intermediate_size\":" << I_moe
                   << ",\"shared_expert_intermediate_size\":" << I_sh
                   << ",\"num_experts\":" << E << ",\"num_experts_per_tok\":" << K_top
                   << ",\"num_hidden_layers\":" << NL
                   << ",\"num_attention_heads\":" << Hq << ",\"num_key_value_heads\":" << Hkv
                   << ",\"head_dim\":" << Dh << ",\"vocab_size\":" << V
                   << ",\"layer_types\":[\"full_attention\",\"full_attention\"]"
                   << ",\"rms_norm_eps\":1e-6,\"rope_theta\":10000000.0,\"partial_rotary_factor\":0.25"
                   << ",\"max_position_embeddings\":1024,\"tie_word_embeddings\":false"
                   << ",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}";
            }
            SimpleSafetensorsWriter sb;
            auto add_q4 = [&](const std::string& pfx, int N, int K, float sc_lo, float sc_hi) {
                auto sm = make_q4_t576(static_cast<uint32_t>(N), static_cast<uint32_t>(K), sc_lo, sc_hi);
                sb.add_raw(pfx + ".weight", "U32",  {N, K / 8}, sm.w_bytes);
                sb.add_raw(pfx + ".scales", "BF16", {N, K / 64}, sm.s_bytes);
                sb.add_raw(pfx + ".biases", "BF16", {N, K / 64}, sm.b_bytes);
            };
            auto add_bf = [&](const std::string& pfx, int N, int K, float amp) {
                auto sm = make_synth_dense(QuantKind::BF16, static_cast<uint32_t>(N), static_cast<uint32_t>(K), rng, amp);
                sb.add_raw(pfx + ".weight", "BF16", {N, K}, sm.w_bytes);
            };
            add_q4("model.embed_tokens", V, D, 0.015f, 0.030f);
            sb.add_bf16_1d("model.norm.weight", mk_norm(D));
            add_q4("lm_head", V, D, 0.010f, 0.020f);
            for (int l = 0; l < NL; ++l) {
                const std::string p = "model.layers." + std::to_string(l) + ".";
                sb.add_bf16_1d(p + "input_layernorm.weight", mk_norm(D));
                sb.add_bf16_1d(p + "post_attention_layernorm.weight", mk_norm(D));
                add_q4(p + "self_attn.q_proj", 2 * Hq * Dh, D, 0.008f, 0.016f);
                add_q4(p + "self_attn.k_proj", Hkv * Dh, D, 0.008f, 0.016f);
                add_q4(p + "self_attn.v_proj", Hkv * Dh, D, 0.008f, 0.016f);
                add_q4(p + "self_attn.o_proj", D, Hq * Dh, 0.008f, 0.016f);
                sb.add_bf16_1d(p + "self_attn.q_norm.weight", mk_norm(Dh));
                sb.add_bf16_1d(p + "self_attn.k_norm.weight", mk_norm(Dh));
                add_bf(p + "mlp.gate", E, D, 0.08f);
                for (int e = 0; e < E; ++e) {
                    const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                    add_q4(ep + "gate_proj", I_moe, D, 0.006f, 0.012f);
                    add_q4(ep + "up_proj",   I_moe, D, 0.006f, 0.012f);
                    add_q4(ep + "down_proj", D, I_moe, 0.006f, 0.012f);
                }
                // Give shared expert strong amplitude so dropping it would visibly break parity.
                add_q4(p + "mlp.shared_expert.gate_proj", I_sh, D, 0.018f, 0.032f);
                add_q4(p + "mlp.shared_expert.up_proj",   I_sh, D, 0.018f, 0.032f);
                add_q4(p + "mlp.shared_expert.down_proj", D, I_sh, 0.018f, 0.032f);
                if (with_shared_gate) {
                    add_bf(p + "mlp.shared_expert_gate", 1, D, 0.12f);
                }
            }
            sb.write(dir + "/model.safetensors");
        };

        std::vector<int> p64(64);
        for (int i = 0; i < 64; ++i) p64[static_cast<size_t>(i)] = (i * 17 + 9) % V;
        const int dec_tok = 37;

        for (bool gated : {true, false}) {
            const std::string dir = tmp_root + (gated ? "/qwen35_moe_q4_t576_gated" : "/qwen35_moe_q4_t576_ungated");
            build_qwen35_moe_q4(dir, gated);

            ScopedEnv allow_tc("MOMETAL_NO_TILE_CACHE", nullptr);
            {
                TileQ4Cache tc_probe;
                std::vector<TileSpec> probe_specs = {
                    {"L0.moe.sh.gu", "model.layers.0.mlp.shared_expert.gate_proj",
                     "model.layers.0.mlp.shared_expert.up_proj",
                     static_cast<uint32_t>(I_sh), static_cast<uint32_t>(D), TileKind::TILE576},
                };
                CHECK(tc_probe.open_or_build(ctx.device(), dir, probe_specs, true, false, true) &&
                      tc_probe.has("L0.moe.sh.gu") &&
                      tc_probe.meta("L0.moe.sh.gu").kind == TileKind::TILE576,
                      "5F(%s): expected L0.moe.sh.gu packed as TILE576", gated ? "gated" : "ungated");
            }

            ModelLoadConfig gcfg{};
            gcfg.model_dir = dir;
            gcfg.kv_bits = 16; gcfg.kv_bits_explicit = true;
            gcfg.max_seq_len = 512; gcfg.max_seq_explicit = true;
            gcfg.allow_lossy_q4 = false;
            gcfg.ane_dir = "off";
            gcfg.ane_split_inter = 0;

            // Non-tiled raw Q4 GPU reference vs Tile576 Q4 GPU (proves shared expert is NOT dropped).
            std::vector<float> lg_raw_pf, lg_raw_m1;
            int am_raw_pf = -1, am_raw_m1 = -1;
            {
                ScopedEnv no_tc("MOMETAL_NO_TILE_CACHE", "1");
                auto m_raw = ModelRegistry::load(ctx, gcfg);
                CHECK(m_raw->info().quant_desc.find("TileQ4") == std::string::npos,
                      "5F(%s): expected non-tiled reference", gated ? "gated" : "ungated");
                const float* p = m_raw->forward(p64.data(), 64, &am_raw_pf);
                lg_raw_pf.assign(p, p + V);
                const float* p1 = m_raw->forward(&dec_tok, 1, &am_raw_m1);
                lg_raw_m1.assign(p1, p1 + V);
            }
            {
                auto m_tiled = ModelRegistry::load(ctx, gcfg);
                CHECK(m_tiled->info().quant_desc.find("TileQ4") != std::string::npos,
                      "5F(%s): expected TileQ4 enabled", gated ? "gated" : "ungated");
                int am_t_pf = -1, am_t_m1 = -1;
                const float* tp = m_tiled->forward(p64.data(), 64, &am_t_pf);
                for (int v = 0; v < V; ++v) CHECK(std::isfinite(tp[v]), "5F tiled pf non-finite[%d]", v);
                const double cos_pf = cosine_sim(lg_raw_pf.data(), tp, V);
                CHECK(am_t_pf == am_raw_pf && cos_pf > 0.999,
                      "5F(%s): Tile576 GPU prefill diverged from raw Q4 ref (cos=%.6f am=%d vs %d)",
                      gated ? "gated" : "ungated", cos_pf, am_t_pf, am_raw_pf);

                const float* tp1 = m_tiled->forward(&dec_tok, 1, &am_t_m1);
                for (int v = 0; v < V; ++v) CHECK(std::isfinite(tp1[v]), "5F tiled m1 non-finite[%d]", v);
                const double cos_m1 = cosine_sim(lg_raw_m1.data(), tp1, V);
                CHECK(am_t_m1 == am_raw_m1 && cos_m1 > 0.999,
                      "5F(%s): Tile576 GPU M=1 decode diverged from raw Q4 ref (cos=%.6f am=%d vs %d)",
                      gated ? "gated" : "ungated", cos_m1, am_t_m1, am_raw_m1);

                std::printf("    5F. Qwen3.5-MoE Tile576 %-7s GPU-vs-Raw: pf_cos=%.6f m1_cos=%.6f (am=%d/%d) OK\n",
                            gated ? "gated" : "ungated", cos_pf, cos_m1, am_t_pf, am_t_m1);
            }

            const std::string lbl64 = gated
                ? "Qwen3.5-MoE Tile576 Gated ANE (M=64)"
                : "Qwen3.5-MoE Tile576 Ungated ANE (M=64)";
            if (!check_ane_pair(lbl64.c_str(), dir, V, I_sh, 64, NL, false, 64)) return false;

            if (gated) {
                // M = 320 > kMaxChunkM (256): exercises chunking in MoeExec::encode & encode_add_gated_shared!
                if (!check_ane_pair("Qwen3.5-MoE Tile576 Gated ANE (M=320)", dir, V, I_sh, 320, NL, false, 320)) return false;
            }
        }
    }

    // 5G. P0-2 regression: Tile272 auto-upgraded MLX-Q4 Gemma3 (GeGLU) with FastLmHead (slc_q2 + slc_q4)
    //     and GeGLU ANE-Split (1-half & 2-half), verifying T272 > 0, 100% argmax/cosine parity, and zero OOB crashes.
    {
        constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
        const std::string dir = tmp_root + "/gemma3_q4_tile272_geglu";
        fs::create_directories(dir);
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{\"model_type\":\"gemma3_text\",\"hidden_size\":" << D
               << ",\"intermediate_size\":" << I
               << ",\"num_hidden_layers\":" << NL
               << ",\"num_attention_heads\":" << Hq
               << ",\"num_key_value_heads\":" << Hkv
               << ",\"head_dim\":" << Dh
               << ",\"vocab_size\":" << V
               << ",\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"rope_local_base_freq\":10000.0"
               << ",\"sliding_window\":128,\"sliding_window_pattern\":2,\"query_pre_attn_scalar\":64"
               << ",\"hidden_activation\":\"gelu_pytorch_tanh\""
               << ",\"max_position_embeddings\":1024,\"tie_word_embeddings\":false"
               << ",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}";
        }

        auto make_q4_t272 = [&](uint32_t N, uint32_t K, float sc_lo, float sc_hi) -> SynthMat {
            SynthMat sm;
            sm.kind = QuantKind::Q4_G64_MLX;
            sm.N = N; sm.K = K; sm.group_size = 64u; sm.scale_dtype = 0u;
            sm.row_bytes = quant_kind_row_bytes(QuantKind::Q4_G64_MLX, K);
            sm.w_bytes.resize(static_cast<size_t>(N) * sm.row_bytes, 0u);
            const uint32_t gpr = K / 64u;
            for (uint32_t r = 0u; r < N; ++r) {
                uint32_t* rp = reinterpret_cast<uint32_t*>(sm.w_bytes.data() + static_cast<size_t>(r) * sm.row_bytes);
                for (uint32_t g = 0u; g < gpr; ++g) {
                    float sc = 0.0f, bi = 0.0f;
                    // Power-of-2-bounded scale exponents (span <= 1) and exact integer bi = -8 * sc -> 100% TILE272!
                    append_typed_scalar(sm.s_bytes, rng.uniform(sc_lo, sc_hi), 0u, sc);
                    append_typed_scalar(sm.b_bytes, -8.0f * sc, 0u, bi);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        uint32_t pack = 0u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            pack |= (static_cast<uint32_t>(rng.next_u64() & 15u) << (j * 4u));
                        }
                        rp[g * 8u + w] = pack;
                    }
                }
            }
            return sm;
        };

        SimpleSafetensorsWriter sb;
        auto add_q4_t272 = [&](const std::string& pfx, int N, int K, float sc_lo = 0.008f, float sc_hi = 0.015f) -> bool {
            auto sm = make_q4_t272(static_cast<uint32_t>(N), static_cast<uint32_t>(K), sc_lo, sc_hi);
            uint16_t eb = 0u;
            CHECK(TileQ4Cache::check_tile272_eligible(sm.s_bytes.data(), sm.b_bytes.data(),
                                                      static_cast<uint32_t>(N), static_cast<uint32_t>(K), eb),
                  "5G: synthetic %s was not Tile272-eligible", pfx.c_str());
            sb.add_raw(pfx + ".weight", "U32",  {N, K / 8}, sm.w_bytes);
            sb.add_raw(pfx + ".scales", "BF16", {N, K / 64}, sm.s_bytes);
            sb.add_raw(pfx + ".biases", "BF16", {N, K / 64}, sm.b_bytes);
            return true;
        };
        auto mk_p1_norm = [&](int n) {
            std::vector<float> v(n);
            for (int i = 0; i < n; ++i) v[i] = bf16_bits_to_f32(f32_to_bf16_bits(rng.uniform(-0.15f, 0.15f)));
            return v;
        };
        if (!add_q4_t272("model.embed_tokens", V, D, 0.016f, 0.030f)) return false;
        sb.add_bf16_1d("model.norm.weight", mk_p1_norm(D));
        if (!add_q4_t272("lm_head", V, D, 0.008f, 0.015f)) return false;
        for (int l = 0; l < NL; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            sb.add_bf16_1d(p + "input_layernorm.weight", mk_p1_norm(D));
            sb.add_bf16_1d(p + "post_attention_layernorm.weight", mk_p1_norm(D));
            sb.add_bf16_1d(p + "pre_feedforward_layernorm.weight", mk_p1_norm(D));
            sb.add_bf16_1d(p + "post_feedforward_layernorm.weight", mk_p1_norm(D));
            if (!add_q4_t272(p + "self_attn.q_proj", Hq * Dh, D)) return false;
            if (!add_q4_t272(p + "self_attn.k_proj", Hkv * Dh, D)) return false;
            if (!add_q4_t272(p + "self_attn.v_proj", Hkv * Dh, D)) return false;
            if (!add_q4_t272(p + "self_attn.o_proj", D, Hq * Dh)) return false;
            sb.add_bf16_1d(p + "self_attn.q_norm.weight", mk_p1_norm(Dh));
            sb.add_bf16_1d(p + "self_attn.k_norm.weight", mk_p1_norm(Dh));
            if (!add_q4_t272(p + "mlp.gate_proj", I, D)) return false;
            if (!add_q4_t272(p + "mlp.up_proj",   I, D)) return false;
            if (!add_q4_t272(p + "mlp.down_proj", D, I)) return false;
        }
        sb.write(dir + "/model.safetensors");

        ScopedEnv allow_tc("MOMETAL_NO_TILE_CACHE", nullptr);
        // Verify TileQ4Cache auto-upgrades o_proj & mlp_down (and GeGLU gate/up) to TILE272 (T272 > 0).
        {
            TileQ4Cache tc_probe;
            std::vector<TileSpec> probe_specs = {
                {"L0.attn.o", "model.layers.0.self_attn.o_proj", "", static_cast<uint32_t>(D), static_cast<uint32_t>(Hq * Dh), TileKind::TILE288},
                {"L0.mlp.dn", "model.layers.0.mlp.down_proj",    "", static_cast<uint32_t>(D), static_cast<uint32_t>(I),       TileKind::TILE288},
                {"L1.attn.o", "model.layers.1.self_attn.o_proj", "", static_cast<uint32_t>(D), static_cast<uint32_t>(Hq * Dh), TileKind::TILE288},
                {"L1.mlp.dn", "model.layers.1.mlp.down_proj",    "", static_cast<uint32_t>(D), static_cast<uint32_t>(I),       TileKind::TILE288},
            };
            CHECK(tc_probe.open_or_build(ctx.device(), dir, probe_specs, true, false, true),
                  "5G: Tile272 probe open_or_build failed");
            size_t t272_cnt = 0u;
            for (const auto& sp : probe_specs) {
                if (tc_probe.has(sp.key) && tc_probe.meta(sp.key).kind == TileKind::TILE272) ++t272_cnt;
            }
            CHECK(t272_cnt == probe_specs.size() && t272_cnt > 0u,
                  "5G: expected T272=%zu on o_proj & mlp_down, got %zu", probe_specs.size(), t272_cnt);
        }

        const Json cfg_j = parse_json(read_file_to_string(dir + "/config.json"));
        const BlockPlan plan = build_block_plan_from_hf(cfg_j, dir);

        BlockGraphConfig ref_cfg{};
        ref_cfg.max_seq_len = 512;
        ref_cfg.kv_bits = 16;
        ref_cfg.fast_lmhead_mode = "off";
        ref_cfg.ane_dir = "off";
        ref_cfg.ane_split_inter = 0;

        const std::vector<int> prompt16 = {3, 19, 44, 71, 102, 137, 155, 201, 12, 88, 63, 240, 5, 177, 99, 28};

        // Reference BlockGraphModel (Tile272 active, FastLmHead off) + non-tiled parity check.
        int ref_tok = -1;
        std::vector<float> ref_logits(V);
        std::vector<int> ref_greedy;
        int ref_bam[3] = {-1, -1, -1};
        const int btoks[3] = {7, 41, 113};
        {
            BlockGraphModel m_ref(ctx, dir, plan, ref_cfg);
            CHECK(m_ref.info().quant_desc.find("TileQ4") != std::string::npos,
                  "5G: expected TileQ4 active on m_ref");
            const float* lg = m_ref.forward(prompt16.data(), static_cast<int>(prompt16.size()), &ref_tok);
            ref_logits.assign(lg, lg + V);

            {
                ScopedEnv no_tc("MOMETAL_NO_TILE_CACHE", "1");
                BlockGraphModel m_raw(ctx, dir, plan, ref_cfg);
                int raw_tok = -1;
                const float* raw_lg = m_raw.forward(prompt16.data(), static_cast<int>(prompt16.size()), &raw_tok);
                const double cos_rt = cosine_sim(raw_lg, ref_logits.data(), V);
                CHECK(raw_tok == ref_tok && cos_rt > 0.9999,
                      "5G: Tile272 GPU diverged from raw Q4 ref (cos=%.6f am=%d vs %d)", cos_rt, ref_tok, raw_tok);
            }

            int cur = ref_tok;
            for (int s = 0; s < 6; ++s) {
                cur = m_ref.forward_greedy(cur);
                ref_greedy.push_back(cur);
            }

            m_ref.reset();
            m_ref.forward(prompt16.data(), static_cast<int>(prompt16.size()));
            const Model::SeqId rs1 = m_ref.fork_seq(Model::kDefaultSeq);
            const Model::SeqId rs2 = m_ref.fork_seq(Model::kDefaultSeq);
            const Model::SeqId rseqs[3] = {Model::kDefaultSeq, rs1, rs2};
            m_ref.forward_batch_decode(rseqs, btoks, 3, /*want_logits=*/false, ref_bam);
            m_ref.free_seq(rs1);
            m_ref.free_seq(rs2);
        }

        // FastLmHead (slc_q2 + slc_q4) on Tile272 model: exercises Tile272 dequant in init_fast_lmhead!
        for (const char* mode : {"slc_q2", "slc_q4"}) {
            BlockGraphConfig fl_cfg = ref_cfg;
            fl_cfg.fast_lmhead_mode = mode;
            fl_cfg.fast_lmhead_cache_dir = tmp_root + "/t272_fl_" + std::string(mode);
            BlockGraphModel m_fl(ctx, dir, plan, fl_cfg);
            CHECK(m_fl.has_fast_lmhead(), "5G Tile272 FastLmHead(%s): has_fast_lmhead() was false", mode);

            int fl_tok = -1;
            const float* fl_lg = m_fl.forward(prompt16.data(), static_cast<int>(prompt16.size()), &fl_tok);
            const double cos_fl = cosine_sim(ref_logits.data(), fl_lg, V);
            CHECK(fl_tok == ref_tok && cos_fl > 0.9999,
                  "5G Tile272 FastLmHead(%s): prefill parity failed (cos=%.6f am=%d vs %d)",
                  mode, cos_fl, fl_tok, ref_tok);

            m_fl.reset_fast_lmhead_calls();
            int fcur = fl_tok;
            for (int s = 0; s < 6; ++s) {
                fcur = m_fl.forward_greedy(fcur);
                CHECK(fcur == ref_greedy[static_cast<size_t>(s)],
                      "5G Tile272 FastLmHead(%s): greedy step %d mismatch (%d vs %d)",
                      mode, s, fcur, ref_greedy[static_cast<size_t>(s)]);
            }
            CHECK(m_fl.fast_lmhead_calls() >= 6u,
                  "5G Tile272 FastLmHead(%s): expected >=6 calls, got %llu",
                  mode, static_cast<unsigned long long>(m_fl.fast_lmhead_calls()));

            m_fl.reset();
            m_fl.forward(prompt16.data(), static_cast<int>(prompt16.size()));
            const Model::SeqId fs1 = m_fl.fork_seq(Model::kDefaultSeq);
            const Model::SeqId fs2 = m_fl.fork_seq(Model::kDefaultSeq);
            const Model::SeqId fseqs[3] = {Model::kDefaultSeq, fs1, fs2};
            int fl_bam[3] = {-1, -1, -1};
            const uint64_t before_b = m_fl.fast_lmhead_calls();
            m_fl.forward_batch_decode(fseqs, btoks, 3, /*want_logits=*/false, fl_bam);
            CHECK(m_fl.fast_lmhead_calls() > before_b,
                  "5G Tile272 FastLmHead(%s): batch decode did not call FastLmHead", mode);
            for (int b = 0; b < 3; ++b) {
                CHECK(fl_bam[b] == ref_bam[b],
                      "5G Tile272 FastLmHead(%s): batch[%d] mismatch (%d vs %d)", mode, b, fl_bam[b], ref_bam[b]);
            }
            m_fl.free_seq(fs1);
            m_fl.free_seq(fs2);
            std::printf("    5G. Gemma3-Tile272 FastLmHead(%s): cos=%.6f + M=1x6 + B=3 100%% argmax parity OK\n",
                        mode, cos_fl);
        }

        // GeGLU ANE-Split on the same Tile272 Gemma3 model (1-half M=64 & 2-half M=128).
        if (!check_ane_pair("Gemma3-Tile272-GeGLU (1-half M=64)",  dir, V, 256,  64,      NL, true)) return false;
        if (!check_ane_pair("Gemma3-Tile272-GeGLU (2-half M=128)", dir, V, 256, 128, 2u * NL, true)) return false;
    }

    return true;
}

} // namespace

int main() {
    ScopedTestCacheDirs cache_guard("mometal_univ_cache");
    std::printf("=== Universal Multi-Quant Linear Engine Verification & SOL Suite ===\n");
    TempDirGuard tmp;
    std::string tmpl = (fs::temp_directory_path() / "mometal_univ_XXXXXX").string();
    char* created = ::mkdtemp(tmpl.data());
    if (!created) { std::fprintf(stderr, "mkdtemp failed\n"); return 1; }
    tmp.path = created;

    auto run_test = [&](const char* name, std::function<bool()> fn) {
        std::printf("[RUN ] %s\n", name);
        std::fflush(stdout);
        try {
            if (fn()) { std::printf("[PASS] %s\n", name); ++g_passed; }
            else      { std::printf("[FAIL] %s\n", name); ++g_failed; }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "  [FAIL] Exception in %s: %s\n", name, ex.what());
            ++g_failed;
        }
    };

    @autoreleasepool {
        MetalContext ctx;
        std::printf("Device: %s\n", ctx.device_name().c_str());

        run_test("1. All 19 Native QuantKind Linear Kernels (M=1..129, add_res, odd N/K, FP64 ref)", [&]() {
            return test_all_19_linear_kernels(ctx);
        });
        run_test("2. Split-K (K=6144), Fused & Hetero SwiGLU, and LM-Head Argmax + Softcap", [&]() {
            return test_splitk_swiglu_head(ctx);
        });
        run_test("3. E2E BlockGraphModel Native Multi-Quant (Mixed GGUF + F16/F32/MLX-Q8/Q6/FP8 + Batch)", [&]() {
            return test_e2e_multiquant_models(ctx, tmp.path);
        });
        run_test("4. M4 Max Cold-DRAM & MMA SOL Roofline Microbenchmark", [&]() {
            return bench_sol_roofline(ctx);
        });
        run_test("5. Universal Move 1 ANE-Split v2 (All 20 Quants, 2-Half, Mixed-Prec, GeGLU, Sandwich, MoE-Shared)", [&]() {
            return test_universal_ane_split_v2(ctx, tmp.path);
        });
    }

    std::printf("=== Universal Linear Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
