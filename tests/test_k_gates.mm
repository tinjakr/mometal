// Dedicated GPU kernel verification suites for K-ACC, K-BOUNDS, and K-ROWS.
// Tests shipped offline metallibs against FP64 references across Defects #1, #2, #3, #4, #5, and #48.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "blocks/linear_exec.hpp"
#include "core/linear_roles.hpp"
#include "core/metal_bind.hpp"
#include "core/metal_ctx.hpp"
#include "core/state_bank.hpp"
#include "core/tile_cache.hpp"
#include "mometal_fc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct ScopedTestCacheDirs {
    std::string root;
    struct SavedEnv {
        const char* name = nullptr;
        bool had = false;
        std::string prev;
    };
    std::vector<SavedEnv> saved;

    explicit ScopedTestCacheDirs(const char* prefix) {
        std::string tmpl = (std::filesystem::temp_directory_path() / (std::string(prefix) + "_XXXXXX")).string();
        char* p = ::mkdtemp(tmpl.data());
        if (!p) throw std::runtime_error("mkdtemp failed for cache isolation");
        root = p;
        const std::string tile_dir = root + "/tile";
        const std::string ane_dir  = root + "/ane";
        const std::string pso_dir  = root + "/pso";
        const std::string df_dir   = root + "/dflash";
        std::error_code ec;
        std::filesystem::create_directories(tile_dir, ec);
        std::filesystem::create_directories(ane_dir, ec);
        std::filesystem::create_directories(pso_dir, ec);
        std::filesystem::create_directories(df_dir, ec);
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
            std::filesystem::remove_all(root, ec);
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

struct QmmP   { uint32_t M, N, K, add_residual; };
struct ArgOut { uint32_t idx; float val; };
struct BlkHP  { uint32_t M, N, K, skip_store; float softcap; uint32_t pad[3]; };

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u; std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32(uint16_t h) noexcept { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline uint16_t f32_to_f16(float f) noexcept { __fp16 h = static_cast<__fp16>(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
inline float f16_to_f32(uint16_t u) noexcept { __fp16 h; std::memcpy(&h, &u, 2); return static_cast<float>(h); }

struct Q4Mat {
    uint32_t N, K, KW, KG;
    std::vector<uint32_t> W;
    std::vector<uint16_t> S, B;
    std::vector<double>   W_f64;
};

Q4Mat make_q4(uint32_t N, uint32_t K, uint64_t seed, bool extreme_bf16 = false) {
    Q4Mat m{};
    m.N = N; m.K = K; m.KW = (K + 7u) >> 3; m.KG = (K + 63u) >> 6;
    m.W.assign(static_cast<size_t>(N) * m.KW, 0u);
    m.S.assign(static_cast<size_t>(N) * m.KG, 0u);
    m.B.assign(static_cast<size_t>(N) * m.KG, 0u);
    m.W_f64.assign(static_cast<size_t>(N) * K, 0.0);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> qd(0u, 15u);
    std::uniform_real_distribution<float> bd(-1.0f, 1.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < m.KG; ++g) {
            float sc = 0.0f, bi = 0.0f;
            if (extreme_bf16 && (n % 3u == 0u)) {
                sc = 100000.0f;
                bi = -750000.0f;
            } else if (g % 2u == 0u) {
                sc = 0.002f + 0.001f * (n % 5u);
                bi = -7.5f * sc + 0.0005f * bd(rng);
            } else {
                sc = 0.12f + 0.04f * (n % 3u);
                bi = -7.5f * sc + 0.04f * bd(rng);
            }
            const uint16_t sb = f32_to_bf16(sc), bb = f32_to_bf16(bi);
            m.S[static_cast<size_t>(n) * m.KG + g] = sb;
            m.B[static_cast<size_t>(n) * m.KG + g] = bb;
            const double sd = static_cast<double>(bf16_to_f32(sb));
            const double bd_val = static_cast<double>(bf16_to_f32(bb));
            for (uint32_t l = 0; l < 64u && g * 64u + l < K; ++l) {
                const uint32_t k = g * 64u + l;
                const uint32_t q = qd(rng);
                m.W[static_cast<size_t>(n) * m.KW + (k >> 3)] |= (q << ((k & 7u) * 4u));
                m.W_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(q) * sd + bd_val;
            }
        }
    }
    return m;
}

Q4Mat make_q4_t272(uint32_t N, uint32_t K, uint64_t seed, uint32_t exp_base,
                   bool include_gauge_flip = false, bool symmetric_k = false) {
    Q4Mat m{};
    m.N = N; m.K = K; m.KW = (K + 7u) >> 3; m.KG = (K + 63u) >> 6;
    m.W.assign(static_cast<size_t>(N) * m.KW, 0u);
    m.S.assign(static_cast<size_t>(N) * m.KG, 0u);
    m.B.assign(static_cast<size_t>(N) * m.KG, 0u);
    m.W_f64.assign(static_cast<size_t>(N) * K, 0.0);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> qd(0u, 15u);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < m.KG; ++g) {
            const size_t idx = static_cast<size_t>(n) * m.KG + g;
            const uint32_t sign = static_cast<uint32_t>(rng() & 1u);
            const uint32_t eo   = static_cast<uint32_t>(idx & 7u);
            const bool do_flip  = include_gauge_flip && ((idx % 11u) == 0u);
            const uint32_t mant = do_flip ? static_cast<uint32_t>((idx & 7u) * 16u)
                                          : static_cast<uint32_t>(rng() & 0x7Fu);
            const uint16_t sb   = static_cast<uint16_t>((sign << 15u) | ((exp_base + eo) << 7u) | mant);
            uint16_t bb = 0u;
            if (do_flip) {
                bb = 0x0000u; // exact k=0 with mant%16==0 -> triggers bit-exact ~w gauge flip
            } else if (symmetric_k) {
                const uint32_t k = 8u;
                bb = f32_to_bf16(-static_cast<float>(k) * bf16_to_f32(sb));
            } else {
                const uint32_t k = 7u + static_cast<uint32_t>((idx / 8u) % 9u);
                const int ulp    = static_cast<int>(rng() % 3u) - 1;
                const uint16_t brne = f32_to_bf16(-static_cast<float>(k) * bf16_to_f32(sb));
                bb = static_cast<uint16_t>(static_cast<uint32_t>(brne) + static_cast<uint32_t>(ulp));
            }
            m.S[idx] = sb;
            m.B[idx] = bb;
            const double sd = static_cast<double>(bf16_to_f32(sb));
            const double bd_val = static_cast<double>(bf16_to_f32(bb));
            for (uint32_t l = 0; l < 64u && g * 64u + l < K; ++l) {
                const uint32_t k = g * 64u + l;
                const uint32_t q = qd(rng);
                m.W[static_cast<size_t>(n) * m.KW + (k >> 3)] |= (q << ((k & 7u) * 4u));
                m.W_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(q) * sd + bd_val;
            }
        }
    }
    return m;
}

std::vector<double> matmul_f64(const std::vector<double>& X, const Q4Mat& W, uint32_t M) {
    std::vector<double> Y(static_cast<size_t>(M) * W.N, 0.0);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t n = 0; n < W.N; ++n) {
            double a = 0.0;
            for (uint32_t k = 0; k < W.K; ++k)
                a += X[static_cast<size_t>(m) * W.K + k] * W.W_f64[static_cast<size_t>(n) * W.K + k];
            Y[static_cast<size_t>(m) * W.N + n] = a;
        }
    return Y;
}

double rel_rmse(const float* got, const std::vector<double>& ref, uint32_t count, bool& all_finite) {
    double se = 0.0, sr = 0.0;
    all_finite = true;
    for (uint32_t i = 0; i < count; ++i) {
        if (!std::isfinite(got[i])) { all_finite = false; return 1e30; }
        const double d = static_cast<double>(got[i]) - ref[i];
        se += d * d;
        sr += ref[i] * ref[i];
    }
    return std::sqrt(se / std::max(sr, 1e-18));
}

double rel_rmse_f16(const uint16_t* got, const std::vector<double>& ref, uint32_t count, bool& all_finite) {
    double se = 0.0, sr = 0.0;
    all_finite = true;
    for (uint32_t i = 0; i < count; ++i) {
        const float v = f16_to_f32(got[i]);
        if (!std::isfinite(v)) { all_finite = false; return 1e30; }
        const double d = static_cast<double>(v) - ref[i];
        se += d * d;
        sr += ref[i] * ref[i];
    }
    return std::sqrt(se / std::max(sr, 1e-18));
}

double eff_bits(double r) { return (r <= 1e-12) ? 40.0 : -std::log2(r); }

struct Env {
    mi::MetalContext ctx;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib_lin = nil;
    id<MTLLibrary> lib_head = nil;
    id<MTLLibrary> lib_blk = nil;
    bool use_runtime_lib = false;

    static id<MTLLibrary> compile_file(id<MTLDevice> dev, const std::string& path) {
        std::function<std::string(const std::string&, int)> expand = [&](const std::string& p, int depth) -> std::string {
            if (depth > 8) return "";
            std::FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) throw std::runtime_error("test_k_gates: cannot open " + p);
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::string body(static_cast<size_t>(std::max<long>(0, sz)), '\0');
            if (sz > 0) std::fread(body.data(), 1, static_cast<size_t>(sz), f);
            std::fclose(f);
            const std::string cur_dir = p.substr(0, p.find_last_of('/'));
            std::string out;
            out.reserve(body.size() + 4096);
            size_t pos = 0;
            while (pos < body.size()) {
                const size_t nl = body.find('\n', pos);
                const size_t end = (nl == std::string::npos) ? body.size() : (nl + 1);
                const std::string line = body.substr(pos, end - pos);
                const size_t inc = line.find("#include \"");
                if (inc != std::string::npos && line.find_first_not_of(" \t") == inc) {
                    const size_t q1 = inc + 10, q2 = line.find('"', q1);
                    if (q2 != std::string::npos) {
                        out += expand(cur_dir + "/" + line.substr(q1, q2 - q1), depth + 1) + "\n";
                        pos = end;
                        continue;
                    }
                }
                out += line;
                pos = end;
            }
            return out;
        };
        const std::string expanded = expand(path, 0);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_0;
        opts.mathMode = MTLMathModeRelaxed;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:expanded.c_str()] options:opts error:&err];
        if (!lib) throw std::runtime_error("test_k_gates: compile failed for " + path + ": " + (err ? [[err localizedDescription] UTF8String] : "unknown"));
        return lib;
    }

    explicit Env(const std::string& shader_dir = "") {
        dev = (id<MTLDevice>)ctx.device();
        q   = (id<MTLCommandQueue>)ctx.queue();
        if (!shader_dir.empty()) {
            use_runtime_lib = true;
            lib_lin  = compile_file(dev, shader_dir + "/tfc/tfc_linear.metal");
            lib_head = compile_file(dev, shader_dir + "/tfc/tfc_head.metal");
            lib_blk  = compile_file(dev, shader_dir + "/block_ops.metal");
        } else {
            lib_lin  = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
            lib_head = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
            lib_blk  = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "block_ops_m30.metallib");
        }
        if (!lib_lin || !lib_head || !lib_blk) {
            throw std::runtime_error("test_k_gates: missing metallibs");
        }
    }

    id<MTLBuffer> mkbuf(const void* data, size_t bytes) const {
        const size_t sz = std::max<size_t>(bytes, 16u);
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        std::memset([b contents], 0, sz);
        if (data && bytes) std::memcpy([b contents], data, bytes);
        return b;
    }

    id<MTLComputePipelineState> pso(id<MTLLibrary> lib, const char* fn,
                                    const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                                    const std::vector<std::pair<uint32_t, bool>>& bs = {}) const {
        return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
            dev, "k_gates", lib, fn, u32s, bs, mi::PipelineHints{});
    }

    id<MTLBuffer> mk_tile288(const Q4Mat& m) const {
        const size_t bytes = static_cast<size_t>((m.N + 31u) >> 5) * m.KG * 4u * 288u;
        std::vector<uint8_t> raw(bytes, 0u);
        mi::TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(m.W.data()),
            reinterpret_cast<const uint8_t*>(m.S.data()), reinterpret_cast<const uint8_t*>(m.B.data()), m.N, m.K, raw.data());
        return mkbuf(raw.data(), bytes);
    }

    id<MTLBuffer> mk_tile576(const Q4Mat& g, const Q4Mat& u) const {
        const size_t bytes = static_cast<size_t>(g.N >> 5) * g.KG * 4u * 576u;
        std::vector<uint8_t> raw(bytes, 0u);
        mi::TileQ4Cache::repack_tile576(reinterpret_cast<const uint8_t*>(g.W.data()),
            reinterpret_cast<const uint8_t*>(g.S.data()), reinterpret_cast<const uint8_t*>(g.B.data()),
            reinterpret_cast<const uint8_t*>(u.W.data()), reinterpret_cast<const uint8_t*>(u.S.data()),
            reinterpret_cast<const uint8_t*>(u.B.data()), g.N, g.K, raw.data());
        return mkbuf(raw.data(), bytes);
    }

    id<MTLBuffer> mk_tile272(const Q4Mat& m, uint16_t exp_base) const {
        const size_t bytes = mi::TileQ4Cache::tile_nbytes(m.N, m.K, mi::TileKind::TILE272);
        std::vector<uint8_t> raw(bytes, 0u);
        if (!mi::TileQ4Cache::repack_tile272(reinterpret_cast<const uint8_t*>(m.W.data()),
                reinterpret_cast<const uint8_t*>(m.S.data()), reinterpret_cast<const uint8_t*>(m.B.data()),
                m.N, m.K, exp_base, raw.data())) {
            throw std::runtime_error("test_k_gates: repack_tile272 failed on eligible matrix");
        }
        return mkbuf(raw.data(), bytes);
    }

    id<MTLBuffer> mk_tile544(const Q4Mat& g, uint16_t eb0, const Q4Mat& u, uint16_t eb1) const {
        const size_t bytes = mi::TileQ4Cache::tile_nbytes(g.N, g.K, mi::TileKind::TILE544);
        std::vector<uint8_t> raw(bytes, 0u);
        if (!mi::TileQ4Cache::repack_tile544(
                reinterpret_cast<const uint8_t*>(g.W.data()), reinterpret_cast<const uint8_t*>(g.S.data()),
                reinterpret_cast<const uint8_t*>(g.B.data()), eb0,
                reinterpret_cast<const uint8_t*>(u.W.data()), reinterpret_cast<const uint8_t*>(u.S.data()),
                reinterpret_cast<const uint8_t*>(u.B.data()), eb1,
                g.N, g.K, raw.data())) {
            throw std::runtime_error("test_k_gates: repack_tile544 failed on eligible pair");
        }
        return mkbuf(raw.data(), bytes);
    }
};

struct AccStats {
    double min_linear_bits = 99.0;
    double min_head_bits = 99.0;
    double min_swiglu_bits = 99.0;
    double sw4_large_act_rel = 0.0;
    double extreme_bf16_rel = 0.0;
    int failures = 0;
    std::vector<std::string> errors;

    void fail(const std::string& msg) {
        ++failures;
        errors.push_back(msg);
    }
};

AccStats run_k_acc(const Env& env) {
    AccStats st;
    const uint32_t N = 128u, K = 256u, MMAX = 73u;
    std::mt19937_64 rng(20260401);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<uint16_t> Xh(MMAX * K);
    std::vector<double> Xd(MMAX * K);
    for (size_t i = 0; i < Xh.size(); ++i) {
        Xh[i] = f32_to_f16(xd(rng) * 0.35f);
        Xd[i] = static_cast<double>(f16_to_f32(Xh[i]));
    }
    const Q4Mat W1 = make_q4(N, K, 11u);
    const Q4Mat W2 = make_q4(N, K, 22u);
    const auto Y1_ref = matmul_f64(Xd, W1, MMAX);
    const auto Y2_ref = matmul_f64(Xd, W2, MMAX);
    std::vector<double> Sw_ref(Y1_ref.size());
    for (size_t i = 0; i < Sw_ref.size(); ++i) {
        Sw_ref[i] = (Y1_ref[i] / (1.0 + std::exp(-Y1_ref[i]))) * Y2_ref[i];
    }

    id<MTLBuffer> bX = env.mkbuf(Xh.data(), Xh.size() * 2u);
    id<MTLBuffer> bW1 = env.mkbuf(W1.W.data(), W1.W.size() * 4u);
    id<MTLBuffer> bS1 = env.mkbuf(W1.S.data(), W1.S.size() * 2u);
    id<MTLBuffer> bB1 = env.mkbuf(W1.B.data(), W1.B.size() * 2u);
    id<MTLBuffer> bW2 = env.mkbuf(W2.W.data(), W2.W.size() * 4u);
    id<MTLBuffer> bS2 = env.mkbuf(W2.S.data(), W2.S.size() * 2u);
    id<MTLBuffer> bB2 = env.mkbuf(W2.B.data(), W2.B.size() * 2u);
    id<MTLBuffer> bT288 = env.mk_tile288(W1);
    id<MTLBuffer> bT576 = env.mk_tile576(W1, W2);

    // 1. Class A Linear family (raw + Tile288)
    auto check_lin = [&](const char* label, id<MTLComputePipelineState> p, bool is_tile, uint32_t M,
                         MTLSize grid, MTLSize tg, bool is_head = false) {
        id<MTLBuffer> bY = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 4u);
        id<MTLBuffer> bParts = env.mkbuf(nullptr, static_cast<size_t>(M) * ceil_div(N, 8u) * sizeof(ArgOut));
        QmmP qp{M, N, K, 0u};
        BlkHP bhp{M, N, K, 0u, 0.0f, {0u, 0u, 0u}};
        id<MTLCommandBuffer> cb = [env.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        if (is_head && std::strstr(label, "block_head")) {
            bind_buffers(enc, {bT288, bX, bY, bParts});
            [enc setBytes:&bhp length:sizeof(bhp) atIndex:4];
        } else if (is_head && is_tile) {
            bind_buffers(enc, {bT288, bX, bY, bParts});
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        } else if (is_head) {
            bind_buffers(enc, {bW1, bS1, bB1, bX, bY, bParts});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        } else if (is_tile) {
            bind_buffers(enc, {bT288, bX, bY});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        } else {
            bind_buffers(enc, {bW1, bS1, bB1, bX, bY});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        }
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { st.fail(std::string(label) + " CB error"); return; }
        bool fin = true;
        const double r = rel_rmse(static_cast<const float*>([bY contents]), Y1_ref, M * N, fin);
        const double bits = eff_bits(r);
        if (is_head) st.min_head_bits = std::min(st.min_head_bits, bits);
        else         st.min_linear_bits = std::min(st.min_linear_bits, bits);
        if (!fin || bits < 19.5) {
            st.fail(std::string(label) + " M=" + std::to_string(M) +
                    " fin=" + (fin ? "1" : "0") + " bits=" + std::to_string(bits) + " < 19.5");
        }
    };

    const std::vector<std::pair<uint32_t, uint32_t>> nk = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}};
    const std::vector<std::pair<uint32_t, bool>> a16 = {{mi::fc::FC_ALIGNED16, true}};
    check_lin("tfc_lin_gemv1_store", env.pso(env.lib_lin, "tfc_lin_gemv1_store", nk), false, 1, MTLSizeMake(ceil_div(N,8),1,1), MTLSizeMake(32,4,1));
    check_lin("tfc_lin_gemv2_store", env.pso(env.lib_lin, "tfc_lin_gemv2_store", nk), false, 2, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(128,1,1));
    check_lin("tfc_lin_gemv3_store", env.pso(env.lib_lin, "tfc_lin_gemv3_store", nk), false, 3, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(128,1,1));
    check_lin("tfc_lin_nb1_store",   env.pso(env.lib_lin, "tfc_lin_nb1_store", nk, a16), false, 8, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_nb2_store",   env.pso(env.lib_lin, "tfc_lin_nb2_store", nk, a16), false, 16, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_nb3_store",   env.pso(env.lib_lin, "tfc_lin_nb3_store", nk, a16), false, 24, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_tiled_store", env.pso(env.lib_lin, "tfc_lin_tiled_store", nk, a16), false, 73, MTLSizeMake(ceil_div(N,64),2,1), MTLSizeMake(128,1,1));
    check_lin("tfc_lin_t288_gemv1",  env.pso(env.lib_lin, "tfc_lin_t288_gemv1", nk), true, 1, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_t288_nb1",    env.pso(env.lib_lin, "tfc_lin_t288_nb1", nk), true, 8, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_t288_m9",     env.pso(env.lib_lin, "tfc_lin_t288_m9", nk), true, 9, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_t288_m10",    env.pso(env.lib_lin, "tfc_lin_t288_m10", nk), true, 10, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_t288_nb2",    env.pso(env.lib_lin, "tfc_lin_t288_nb2", nk), true, 16, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_t288_nb3",    env.pso(env.lib_lin, "tfc_lin_t288_nb3", nk), true, 24, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1));
    check_lin("tfc_lin_t288_tiled",  env.pso(env.lib_lin, "tfc_lin_t288_tiled", nk), true, 64, MTLSizeMake(ceil_div(N,64),1,1), MTLSizeMake(128,1,1));

    // 2. Class A Head family
    check_lin("tfc_lin_gemv1_argmax", env.pso(env.lib_lin, "tfc_lin_gemv1_argmax", nk), false, 1, MTLSizeMake(ceil_div(N,8),1,1), MTLSizeMake(32,4,1), true);
    check_lin("tfc_head_mma_max",     env.pso(env.lib_head, "tfc_head_mma_max", nk, a16), false, 8, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
    check_lin("tfc_head_t288_max",    env.pso(env.lib_head, "tfc_head_t288_max", nk), true, 8, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
    check_lin("tfc_head_t288_max_m16",env.pso(env.lib_head, "tfc_head_t288_max_m16", nk), true, 12, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
    check_lin("block_head_t288_gemv1_argmax", env.pso(env.lib_blk, "block_head_t288_gemv1_argmax", nk), true, 1, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
    check_lin("block_head_t288_batch_argmax", env.pso(env.lib_blk, "block_head_t288_batch_argmax", nk), true, 6, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);

    // 3. Class H SwiGLU family
    auto check_sw = [&](const char* label, id<MTLComputePipelineState> p, bool is_tile, uint32_t M,
                        MTLSize grid, MTLSize tg, bool has_params = true) {
        id<MTLBuffer> bY = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 2u);
        QmmP qp{M, N, K, 0u};
        id<MTLCommandBuffer> cb = [env.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        if (is_tile) {
            bind_buffers(enc, {bT576, bX, bY});
            if (has_params) [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        } else {
            bind_buffers(enc, {bW1, bS1, bB1, bW2, bS2, bB2, bX, bY});
            if (has_params) [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        }
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { st.fail(std::string(label) + " CB error"); return; }
        bool fin = true;
        const double r = rel_rmse_f16(static_cast<const uint16_t*>([bY contents]), Sw_ref, M * N, fin);
        const double bits = eff_bits(r);
        st.min_swiglu_bits = std::min(st.min_swiglu_bits, bits);
        if (!fin || bits < 11.5) {
            st.fail(std::string(label) + " M=" + std::to_string(M) +
                    " fin=" + (fin ? "1" : "0") + " bits=" + std::to_string(bits) + " < 11.5");
        }
    };
    check_sw("tfc_sw_gemv1", env.pso(env.lib_lin, "tfc_sw_gemv1", nk), false, 1, MTLSizeMake(ceil_div(N,8),1,1), MTLSizeMake(32,4,1), false);
    check_sw("tfc_sw_gemv2", env.pso(env.lib_lin, "tfc_sw_gemv2", nk), false, 2, MTLSizeMake(ceil_div(N,4),1,1), MTLSizeMake(128,1,1), false);
    check_sw("tfc_sw_gemv4", env.pso(env.lib_lin, "tfc_sw_gemv4", nk), false, 4, MTLSizeMake(ceil_div(N,8),1,1), MTLSizeMake(128,1,1), true);
    check_sw("tfc_sw_nb1",   env.pso(env.lib_lin, "tfc_sw_nb1", nk, a16), false, 8, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1), true);
    check_sw("tfc_sw_tiled", env.pso(env.lib_lin, "tfc_sw_tiled", nk, a16), false, 64, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(128,1,1), true);
    check_sw("tfc_sw_t576_gemv1", env.pso(env.lib_lin, "tfc_sw_t576_gemv1", nk), true, 1, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), false);
    check_sw("tfc_sw_t576_nb1",   env.pso(env.lib_lin, "tfc_sw_t576_nb1", nk), true, 8, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
    check_sw("tfc_sw_t576_m9",    env.pso(env.lib_lin, "tfc_sw_t576_m9", nk), true, 9, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1), true);
    check_sw("tfc_sw_t576_tiled", env.pso(env.lib_lin, "tfc_sw_t576_tiled", nk), true, 64, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(128,1,1), true);

    // 4. Defect #48: tfc_sw_gemv4 with activation=5000 (15*5000=75000 > FP16 max 65504)
    {
        const uint32_t M4 = 4u, N4 = 64u, K4 = 64u;
        std::vector<uint16_t> X4(M4 * K4, f32_to_f16(5000.0f));
        std::vector<double> X4d(M4 * K4, static_cast<double>(f16_to_f32(f32_to_f16(5000.0f))));
        Q4Mat G4{}; G4.N = N4; G4.K = K4; G4.KW = K4 >> 3; G4.KG = K4 >> 6;
        G4.W.assign(N4 * G4.KW, 0xFFFFFFFFu); // all nibbles = 15
        G4.S.assign(N4 * G4.KG, f32_to_bf16(2e-6f));
        G4.B.assign(N4 * G4.KG, f32_to_bf16(0.0f));
        G4.W_f64.assign(N4 * K4, 15.0 * static_cast<double>(bf16_to_f32(G4.S[0])));
        const auto r4 = matmul_f64(X4d, G4, M4);
        std::vector<double> sw4_ref(r4.size());
        for (size_t i = 0; i < r4.size(); ++i) sw4_ref[i] = (r4[i] / (1.0 + std::exp(-r4[i]))) * r4[i];
        id<MTLBuffer> bX4 = env.mkbuf(X4.data(), X4.size() * 2u);
        id<MTLBuffer> bW4 = env.mkbuf(G4.W.data(), G4.W.size() * 4u);
        id<MTLBuffer> bS4 = env.mkbuf(G4.S.data(), G4.S.size() * 2u);
        id<MTLBuffer> bB4 = env.mkbuf(G4.B.data(), G4.B.size() * 2u);
        id<MTLBuffer> bY4 = env.mkbuf(nullptr, M4 * N4 * 2u);
        QmmP qp{M4, N4, K4, 0u};
        id<MTLComputePipelineState> p4 = env.pso(env.lib_lin, "tfc_sw_gemv4", {{mi::fc::FC_DIM_N, N4}, {mi::fc::FC_DIM_K, K4}});
        id<MTLCommandBuffer> cb = [env.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p4];
        bind_buffers(enc, {bW4, bS4, bB4, bW4, bS4, bB4, bX4, bY4});
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N4, 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        bool fin = true;
        st.sw4_large_act_rel = rel_rmse_f16(static_cast<const uint16_t*>([bY4 contents]), sw4_ref, M4 * N4, fin);
        if (!fin || st.sw4_large_act_rel >= 2e-3) {
            st.fail("Defect #48 tfc_sw_gemv4 large-activation relRMSE=" + std::to_string(st.sw4_large_act_rel));
        }
    }

    // 5. Defect #3: Out-of-range BF16 scales (100000.0) in all 4 64-row tiled kernels
    {
        const uint32_t M64 = 64u, N64 = 64u, K64 = 128u;
        std::vector<uint16_t> Xe(M64 * K64);
        std::vector<double> Xed(M64 * K64);
        for (size_t i = 0; i < Xe.size(); ++i) {
            Xe[i] = f32_to_f16(xd(rng) * 1e-5f);
            Xed[i] = static_cast<double>(f16_to_f32(Xe[i]));
        }
        const Q4Mat We1 = make_q4(N64, K64, 303u, /*extreme_bf16=*/true);
        const Q4Mat We2 = make_q4(N64, K64, 404u, /*extreme_bf16=*/true);
        const auto ye1 = matmul_f64(Xed, We1, M64);
        const auto ye2 = matmul_f64(Xed, We2, M64);
        std::vector<double> swe(ye1.size());
        for (size_t i = 0; i < swe.size(); ++i) swe[i] = (ye1[i] / (1.0 + std::exp(-ye1[i]))) * ye2[i];

        id<MTLBuffer> bXe = env.mkbuf(Xe.data(), Xe.size() * 2u);
        id<MTLBuffer> bWe1 = env.mkbuf(We1.W.data(), We1.W.size() * 4u);
        id<MTLBuffer> bSe1 = env.mkbuf(We1.S.data(), We1.S.size() * 2u);
        id<MTLBuffer> bBe1 = env.mkbuf(We1.B.data(), We1.B.size() * 2u);
        id<MTLBuffer> bWe2 = env.mkbuf(We2.W.data(), We2.W.size() * 4u);
        id<MTLBuffer> bSe2 = env.mkbuf(We2.S.data(), We2.S.size() * 2u);
        id<MTLBuffer> bBe2 = env.mkbuf(We2.B.data(), We2.B.size() * 2u);
        id<MTLBuffer> bTe288 = env.mk_tile288(We1);
        id<MTLBuffer> bTe576 = env.mk_tile576(We1, We2);
        const std::vector<std::pair<uint32_t, uint32_t>> nk64 = {{mi::fc::FC_DIM_N, N64}, {mi::fc::FC_DIM_K, K64}};
        const std::vector<std::pair<uint32_t, bool>> ovf_only = {{mi::fc::FC_HAS_SCALE_OVF, true}};
        const std::vector<std::pair<uint32_t, bool>> a16_ovf  = {{mi::fc::FC_ALIGNED16, true}, {mi::fc::FC_HAS_SCALE_OVF, true}};
        QmmP qp{M64, N64, K64, 0u};

        auto run_ext_lin = [&](const char* nm, bool is_tile) {
            id<MTLBuffer> bY = env.mkbuf(nullptr, M64 * N64 * 4u);
            id<MTLComputePipelineState> p = is_tile
                ? env.pso(env.lib_lin, nm, nk64, ovf_only)
                : env.pso(env.lib_lin, nm, nk64, a16_ovf);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            if (is_tile) { bind_buffers(enc, {bTe288, bXe, bY}); [enc setBytes:&qp length:sizeof(qp) atIndex:3]; }
            else         { bind_buffers(enc, {bWe1, bSe1, bBe1, bXe, bY}); [enc setBytes:&qp length:sizeof(qp) atIndex:5]; }
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            bool fin = true;
            const double r = rel_rmse(static_cast<const float*>([bY contents]), ye1, M64 * N64, fin);
            st.extreme_bf16_rel = std::max(st.extreme_bf16_rel, r);
            if (!fin || r >= 2e-3) st.fail(std::string("Defect #3 ") + nm + " fin=" + (fin?"1":"0") + " rel=" + std::to_string(r));
        };
        auto run_ext_sw = [&](const char* nm, bool is_tile) {
            id<MTLBuffer> bY = env.mkbuf(nullptr, M64 * N64 * 2u);
            id<MTLComputePipelineState> p = is_tile
                ? env.pso(env.lib_lin, nm, nk64, ovf_only)
                : env.pso(env.lib_lin, nm, nk64, a16_ovf);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            if (is_tile) { bind_buffers(enc, {bTe576, bXe, bY}); [enc setBytes:&qp length:sizeof(qp) atIndex:3]; }
            else         { bind_buffers(enc, {bWe1, bSe1, bBe1, bWe2, bSe2, bBe2, bXe, bY}); [enc setBytes:&qp length:sizeof(qp) atIndex:8]; }
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N64, 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            bool fin = true;
            const double r = rel_rmse_f16(static_cast<const uint16_t*>([bY contents]), swe, M64 * N64, fin);
            st.extreme_bf16_rel = std::max(st.extreme_bf16_rel, r);
            if (!fin || r >= 5e-3) st.fail(std::string("Defect #3 ") + nm + " fin=" + (fin?"1":"0") + " rel=" + std::to_string(r));
        };
        run_ext_lin("tfc_lin_tiled_store", false);
        run_ext_lin("tfc_lin_t288_tiled",  true);
        run_ext_sw("tfc_sw_tiled",         false);
        run_ext_sw("tfc_sw_t576_tiled",    true);

        // Defect #3 + Tile272 / Tile544 extreme BF16 scale (exp_base=135/136 -> s_exp in 135..143, scales up to 130,560 >> 2048)
        const uint16_t eb_ext0 = 135u, eb_ext1 = 136u;
        std::vector<uint16_t> Xe2(M64 * K64);
        std::vector<double> Xe2d(M64 * K64);
        for (size_t i = 0; i < Xe2.size(); ++i) {
            Xe2[i] = f32_to_f16(xd(rng) * 1e-6f);
            Xe2d[i] = static_cast<double>(f16_to_f32(Xe2[i]));
        }
        id<MTLBuffer> bXe2 = env.mkbuf(Xe2.data(), Xe2.size() * 2u);
        const Q4Mat Wt1 = make_q4_t272(N64, K64, 505u, eb_ext0, false);
        const Q4Mat Wt2 = make_q4_t272(N64, K64, 606u, eb_ext1, false);
        const auto yt1 = matmul_f64(Xe2d, Wt1, M64);
        const auto yt2 = matmul_f64(Xe2d, Wt2, M64);
        std::vector<double> swt(yt1.size());
        for (size_t i = 0; i < swt.size(); ++i) swt[i] = (yt1[i] / (1.0 + std::exp(-yt1[i]))) * yt2[i];
        id<MTLBuffer> bTe288_e = env.mk_tile288(Wt1);
        id<MTLBuffer> bTe272   = env.mk_tile272(Wt1, eb_ext0);
        id<MTLBuffer> bTe576_e = env.mk_tile576(Wt1, Wt2);
        id<MTLBuffer> bTe544   = env.mk_tile544(Wt1, eb_ext0, Wt2, eb_ext1);
        mi::blocks::Q4MatRef ref272_ext{};
        ref272_ext.out_dim = N64; ref272_ext.in_dim = K64;
        ref272_ext.tile.buffer = bTe272; ref272_ext.tile.nbytes = [bTe272 length];
        ref272_ext.tile_kind = mi::TileKind::TILE272; ref272_ext.tile_exp_base0 = eb_ext0;
        mi::blocks::Q4MatRef ref544_ext{};
        ref544_ext.out_dim = N64; ref544_ext.in_dim = K64;
        ref544_ext.tile.buffer = bTe544; ref544_ext.tile.nbytes = [bTe544 length];
        ref544_ext.tile_kind = mi::TileKind::TILE544;
        ref544_ext.tile_exp_base0 = eb_ext0; ref544_ext.tile_exp_base1 = eb_ext1;
        if (!mi::blocks::LinearExec::check_tile272_scale_overflow(ref272_ext)) {
            st.fail("Defect #3 check_tile272_scale_overflow missed extreme scale");
        }
        if (!mi::blocks::LinearExec::check_tile544_scale_overflow(ref544_ext)) {
            st.fail("Defect #3 check_tile544_scale_overflow missed extreme scale");
        }
        const std::vector<std::pair<uint32_t, uint32_t>> nk64_p = {{mi::fc::FC_DIM_N, N64}, {mi::fc::FC_DIM_K, K64}, {mi::fc::FC_QUANT_SCHEME, 1u}};
        {
            const uint32_t exp_u = eb_ext0;
            id<MTLBuffer> bY0 = env.mkbuf(nullptr, M64 * N64 * 4u);
            id<MTLBuffer> bY1 = env.mkbuf(nullptr, M64 * N64 * 4u);
            id<MTLComputePipelineState> p0 = env.pso(env.lib_lin, "tfc_lin_t288_tiled", nk64, ovf_only);
            id<MTLComputePipelineState> p1 = env.pso(env.lib_lin, "tfc_lin_t288_tiled", nk64_p, ovf_only);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p0];
            bind_buffers(enc, {bTe288_e, bXe2, bY0});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p1];
            bind_buffers(enc, {bTe272, bXe2, bY1});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc setBytes:&exp_u length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (std::memcmp([bY0 contents], [bY1 contents], M64 * N64 * 4u) != 0) {
                st.fail("Defect #3 tfc_lin_t288_tiled (t272 vs t288) NOT bit-exact!");
            }
            bool fin = true;
            const double r = rel_rmse(static_cast<const float*>([bY1 contents]), yt1, M64 * N64, fin);
            st.extreme_bf16_rel = std::max(st.extreme_bf16_rel, r);
            if (!fin || r >= 2e-3) st.fail("Defect #3 tfc_lin_t272_tiled fin=" + std::string(fin?"1":"0") + " rel=" + std::to_string(r));
        }
        {
            const uint32_t exp_pk = static_cast<uint32_t>(eb_ext0) | (static_cast<uint32_t>(eb_ext1) << 8u);
            id<MTLBuffer> bY0 = env.mkbuf(nullptr, M64 * N64 * 2u);
            id<MTLBuffer> bY1 = env.mkbuf(nullptr, M64 * N64 * 2u);
            id<MTLComputePipelineState> p0 = env.pso(env.lib_lin, "tfc_sw_t576_tiled", nk64, ovf_only);
            id<MTLComputePipelineState> p1 = env.pso(env.lib_lin, "tfc_sw_t576_tiled", nk64_p, ovf_only);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p0];
            bind_buffers(enc, {bTe576_e, bXe2, bY0});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N64, 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p1];
            bind_buffers(enc, {bTe544, bXe2, bY1});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc setBytes:&exp_pk length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N64, 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (std::memcmp([bY0 contents], [bY1 contents], M64 * N64 * 2u) != 0) {
                st.fail("Defect #3 tfc_sw_t576_tiled (t544 vs t576) NOT bit-exact!");
            }
            bool fin = true;
            const double r = rel_rmse_f16(static_cast<const uint16_t*>([bY1 contents]), swt, M64 * N64, fin);
            st.extreme_bf16_rel = std::max(st.extreme_bf16_rel, r);
            if (!fin || r >= 5e-3) st.fail("Defect #3 tfc_sw_t544_tiled fin=" + std::string(fin?"1":"0") + " rel=" + std::to_string(r));
        }
    }

    // 6. Bit-exact Tile272 / Tile544 / head_t272 vs Tile288 / Tile576 / head_t288 (0 bit diffs + Class A/H accuracy)
    {
        const uint16_t eb0 = 117u, eb1 = 121u;
        const Q4Mat P1 = make_q4_t272(N, K, 811u, eb0, false);
        const Q4Mat P2 = make_q4_t272(N, K, 822u, eb1, false);
        const auto Yp1_ref = matmul_f64(Xd, P1, MMAX);
        const auto Yp2_ref = matmul_f64(Xd, P2, MMAX);
        std::vector<double> Swp_ref(Yp1_ref.size());
        for (size_t i = 0; i < Swp_ref.size(); ++i) {
            Swp_ref[i] = (Yp1_ref[i] / (1.0 + std::exp(-Yp1_ref[i]))) * Yp2_ref[i];
        }
        id<MTLBuffer> bP288 = env.mk_tile288(P1);
        id<MTLBuffer> bP272 = env.mk_tile272(P1, eb0);
        id<MTLBuffer> bP576 = env.mk_tile576(P1, P2);
        id<MTLBuffer> bP544 = env.mk_tile544(P1, eb0, P2, eb1);
        const uint32_t exp_u = eb0;
        const uint32_t exp_pk = static_cast<uint32_t>(eb0) | (static_cast<uint32_t>(eb1) << 8u);

        // Verify O(1) safe fast path for exp_base <= 130.
        mi::blocks::Q4MatRef ref272_ok{};
        ref272_ok.out_dim = N; ref272_ok.in_dim = K;
        ref272_ok.tile.buffer = bP272; ref272_ok.tile.nbytes = [bP272 length];
        ref272_ok.tile_kind = mi::TileKind::TILE272; ref272_ok.tile_exp_base0 = eb0;
        mi::blocks::Q4MatRef ref544_ok{};
        ref544_ok.out_dim = N; ref544_ok.in_dim = K;
        ref544_ok.tile.buffer = bP544; ref544_ok.tile.nbytes = [bP544 length];
        ref544_ok.tile_kind = mi::TileKind::TILE544; ref544_ok.tile_exp_base0 = eb0; ref544_ok.tile_exp_base1 = eb1;
        if (mi::blocks::LinearExec::check_tile272_scale_overflow(ref272_ok)) st.fail("check_tile272_scale_overflow false positive");
        if (mi::blocks::LinearExec::check_tile544_scale_overflow(ref544_ok)) st.fail("check_tile544_scale_overflow false positive");

        const std::vector<std::pair<uint32_t, uint32_t>> nk_p = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_QUANT_SCHEME, 1u}};
        auto check_t272 = [&](const char* fn, id<MTLLibrary> lib, uint32_t M,
                              MTLSize grid, MTLSize tg, bool is_head = false, double min_bits = 19.5) {
            id<MTLBuffer> bY0 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 4u);
            id<MTLBuffer> bY1 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 4u);
            id<MTLBuffer> bA0 = env.mkbuf(nullptr, static_cast<size_t>(M) * ceil_div(N, 32u) * sizeof(ArgOut));
            id<MTLBuffer> bA1 = env.mkbuf(nullptr, static_cast<size_t>(M) * ceil_div(N, 32u) * sizeof(ArgOut));
            QmmP qp{M, N, K, 0u};
            id<MTLComputePipelineState> p0 = env.pso(lib, fn, nk);
            id<MTLComputePipelineState> p1 = env.pso(lib, fn, nk_p);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p0];
            if (is_head) { bind_buffers(enc, {bP288, bX, bY0, bA0}); [enc setBytes:&qp length:sizeof(qp) atIndex:4]; }
            else         { bind_buffers(enc, {bP288, bX, bY0});      [enc setBytes:&qp length:sizeof(qp) atIndex:3]; }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc setComputePipelineState:p1];
            if (is_head) {
                bind_buffers(enc, {bP272, bX, bY1, bA1});
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc setBytes:&exp_u length:4 atIndex:5];
            } else {
                bind_buffers(enc, {bP272, bX, bY1});
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc setBytes:&exp_u length:4 atIndex:4];
            }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (std::memcmp([bY0 contents], [bY1 contents], static_cast<size_t>(M) * N * 4u) != 0) {
                st.fail(std::string(fn) + " (t272 vs t288) NOT bit-exact!");
            }
            if (is_head && std::memcmp([bA0 contents], [bA1 contents], static_cast<size_t>(M) * ceil_div(N, 32u) * sizeof(ArgOut)) != 0) {
                st.fail(std::string(fn) + " (t272 vs t288) argmax parts NOT bit-exact!");
            }
            bool fin = true;
            const double bits = eff_bits(rel_rmse(static_cast<const float*>([bY1 contents]), Yp1_ref, M * N, fin));
            if (min_bits >= 19.5) {
                if (is_head) st.min_head_bits = std::min(st.min_head_bits, bits);
                else         st.min_linear_bits = std::min(st.min_linear_bits, bits);
            }
            if (!fin || bits < min_bits) st.fail(std::string(fn) + " (t272) bits=" + std::to_string(bits) + " < " + std::to_string(min_bits));
        };
        check_t272("tfc_lin_t288_gemv1", env.lib_lin, 1,  MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
        check_t272("tfc_lin_t288_nb1",   env.lib_lin, 8,  MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
        check_t272("tfc_lin_t288_m9",    env.lib_lin, 9,  MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
        check_t272("tfc_lin_t288_m10",   env.lib_lin, 10, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
        check_t272("tfc_lin_t288_nb2",   env.lib_lin, 16, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
        check_t272("tfc_lin_t288_nb3",   env.lib_lin, 24, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1));
        // On skewed k=15 groups, 64-row FP16 tiled dequant rounds 12-bit (q*S+B) to 11-bit FP16 identically
        // on both t288 and t272 (memcmp==0 verified above; ~13 bits). Also check Class A (>= 19.5b) on symmetric k=8 below.
        check_t272("tfc_lin_t288_tiled",    env.lib_lin,  64, MTLSizeMake(ceil_div(N,64),1,1), MTLSizeMake(128,1,1), false, 12.0);
        check_t272("tfc_head_t288_max",     env.lib_head, 8,  MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
        check_t272("tfc_head_t288_max_m16", env.lib_head, 12, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
        {
            const Q4Mat Psym = make_q4_t272(N, K, 833u, eb0, false, /*symmetric_k=*/true);
            const auto Ysym_ref = matmul_f64(Xd, Psym, 64u);
            id<MTLBuffer> bS288 = env.mk_tile288(Psym);
            id<MTLBuffer> bS272 = env.mk_tile272(Psym, eb0);
            id<MTLBuffer> bY0 = env.mkbuf(nullptr, 64u * N * 4u);
            id<MTLBuffer> bY1 = env.mkbuf(nullptr, 64u * N * 4u);
            QmmP qp{64u, N, K, 0u};
            id<MTLComputePipelineState> p0 = env.pso(env.lib_lin, "tfc_lin_t288_tiled", nk);
            id<MTLComputePipelineState> p1 = env.pso(env.lib_lin, "tfc_lin_t288_tiled", nk_p);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p0];
            bind_buffers(enc, {bS288, bX, bY0}); [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N,64),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc setComputePipelineState:p1];
            bind_buffers(enc, {bS272, bX, bY1}); [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc setBytes:&exp_u length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N,64),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (std::memcmp([bY0 contents], [bY1 contents], 64u * N * 4u) != 0) {
                st.fail("tfc_lin_t288_tiled (t272 symmetric vs t288) NOT bit-exact!");
            }
            bool fin = true;
            const double bits = eff_bits(rel_rmse(static_cast<const float*>([bY1 contents]), Ysym_ref, 64u * N, fin));
            st.min_linear_bits = std::min(st.min_linear_bits, bits);
            if (!fin || bits < 19.5) st.fail("tfc_lin_t288_tiled (t272 symmetric) bits=" + std::to_string(bits) + " < 19.5");
        }

        auto check_t544 = [&](const char* fn, uint32_t M, MTLSize grid, MTLSize tg, bool has_p) {
            id<MTLBuffer> bY0 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 2u);
            id<MTLBuffer> bY1 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 2u);
            QmmP qp{M, N, K, 0u};
            id<MTLComputePipelineState> p0 = env.pso(env.lib_lin, fn, nk);
            id<MTLComputePipelineState> p1 = env.pso(env.lib_lin, fn, nk_p);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p0];
            bind_buffers(enc, {bP576, bX, bY0});
            if (has_p) [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc setComputePipelineState:p1];
            bind_buffers(enc, {bP544, bX, bY1});
            if (has_p) {
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc setBytes:&exp_pk length:4 atIndex:4];
            } else {
                [enc setBytes:&exp_pk length:4 atIndex:3];
            }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (std::memcmp([bY0 contents], [bY1 contents], static_cast<size_t>(M) * N * 2u) != 0) {
                st.fail(std::string(fn) + " (t544 vs t576) NOT bit-exact!");
            }
            bool fin = true;
            const double bits = eff_bits(rel_rmse_f16(static_cast<const uint16_t*>([bY1 contents]), Swp_ref, M * N, fin));
            st.min_swiglu_bits = std::min(st.min_swiglu_bits, bits);
            if (!fin || bits < 11.5) st.fail(std::string(fn) + " (t544) bits=" + std::to_string(bits) + " < 11.5");
        };
        check_t544("tfc_sw_t576_gemv1", 1,  MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), false);
        check_t544("tfc_sw_t576_nb1",   8,  MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
        check_t544("tfc_sw_t576_m9",    9,  MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1), true);
        check_t544("tfc_sw_t576_m10",   10, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1), true);
        check_t544("tfc_sw_t576_nb2",   16, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1), true);
        check_t544("tfc_sw_t576_nb3",   24, MTLSizeMake(ceil_div(N,8),1,1),  MTLSizeMake(256,1,1), true);
        check_t544("tfc_sw_t576_tiled", 64, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(128,1,1), true);
    }
    return st;
}

struct BoundsStats {
    int cases_checked = 0;
    int canary_corruptions = 0;
    int value_failures = 0;
    int cap_checks = 0;
    int failures = 0;
    std::vector<std::string> errors;
    void fail(const std::string& msg) { ++failures; errors.push_back(msg); }
};

BoundsStats run_k_bounds(const Env& env) {
    BoundsStats st;
    constexpr float kCanaryF32 = -98765.4321f;
    constexpr uint16_t kCanaryF16 = 0xBC00u; // -1.0h sentinel distinct from small random outputs? Use -12345.0h = 0xF20Eu
    const uint16_t canary16 = f32_to_f16(-12345.0f);
    (void)kCanaryF16;
    const uint32_t K = 128u;
    const std::vector<std::pair<uint32_t, bool>> a16 = {{mi::fc::FC_ALIGNED16, true}};
    std::mt19937_64 rng(20260402);
    std::uniform_real_distribution<float> xd(-0.5f, 0.5f);

    for (uint32_t N : {37u, 65u, 101u, 131u}) {
        const uint32_t MMAX = 64u;
        std::vector<uint16_t> Xh(MMAX * K);
        std::vector<double> Xd(MMAX * K);
        for (size_t i = 0; i < Xh.size(); ++i) {
            Xh[i] = f32_to_f16(xd(rng));
            Xd[i] = static_cast<double>(f16_to_f32(Xh[i]));
        }
        const Q4Mat W1 = make_q4(N, K, 1000u + N);
        const Q4Mat W2 = make_q4(N, K, 2000u + N);
        const auto Y1_ref = matmul_f64(Xd, W1, MMAX);
        const auto Y2_ref = matmul_f64(Xd, W2, MMAX);
        std::vector<double> Sw_ref(Y1_ref.size());
        for (size_t i = 0; i < Sw_ref.size(); ++i) Sw_ref[i] = (Y1_ref[i] / (1.0 + std::exp(-Y1_ref[i]))) * Y2_ref[i];

        id<MTLBuffer> bX = env.mkbuf(Xh.data(), Xh.size() * 2u);
        id<MTLBuffer> bW1 = env.mkbuf(W1.W.data(), W1.W.size() * 4u);
        id<MTLBuffer> bS1 = env.mkbuf(W1.S.data(), W1.S.size() * 2u);
        id<MTLBuffer> bB1 = env.mkbuf(W1.B.data(), W1.B.size() * 2u);
        id<MTLBuffer> bW2 = env.mkbuf(W2.W.data(), W2.W.size() * 4u);
        id<MTLBuffer> bS2 = env.mkbuf(W2.S.data(), W2.S.size() * 2u);
        id<MTLBuffer> bB2 = env.mkbuf(W2.B.data(), W2.B.size() * 2u);
        id<MTLBuffer> bT288 = env.mk_tile288(W1);
        const std::vector<std::pair<uint32_t, uint32_t>> nk = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}};

        auto run_lin_bounds = [&](const char* fn, uint32_t M, MTLSize grid, MTLSize tg, bool with_a16) {
            ++st.cases_checked;
            const size_t total = static_cast<size_t>(M + 2u) * N + 64u;
            std::vector<float> init(total, kCanaryF32);
            id<MTLBuffer> bY = env.mkbuf(init.data(), total * 4u);
            QmmP qp{M, N, K, 0u};
            id<MTLComputePipelineState> p = with_a16 ? env.pso(env.lib_lin, fn, nk, a16) : env.pso(env.lib_lin, fn, nk);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            bind_buffers(enc, {bW1, bS1, bB1, bX, bY});
            if (with_a16) [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* y = static_cast<const float*>([bY contents]);
            bool fin = true;
            const double r = rel_rmse(y, Y1_ref, M * N, fin);
            if (!fin || r >= 1e-4) {
                ++st.value_failures;
                st.fail(std::string(fn) + " N=" + std::to_string(N) + " M=" + std::to_string(M) + " rel=" + std::to_string(r));
            }
            for (size_t i = static_cast<size_t>(M) * N; i < total; ++i) {
                if (y[i] != kCanaryF32) {
                    ++st.canary_corruptions;
                    st.fail(std::string(fn) + " N=" + std::to_string(N) + " M=" + std::to_string(M) + " canary corrupted at " + std::to_string(i));
                    break;
                }
            }
        };
        run_lin_bounds("tfc_lin_gemv1_store", 1,  MTLSizeMake(ceil_div(N,8),1,1),  MTLSizeMake(32,4,1), false);
        run_lin_bounds("tfc_lin_gemv2_store", 2,  MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(128,1,1), false);
        run_lin_bounds("tfc_lin_gemv3_store", 3,  MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(128,1,1), false);
        run_lin_bounds("tfc_lin_nb1_store",   6,  MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
        run_lin_bounds("tfc_lin_nb2_store",   12, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1), true);
        run_lin_bounds("tfc_lin_nb3_store",   20, MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1), true);
        run_lin_bounds("tfc_lin_tiled_store", 64, MTLSizeMake(ceil_div(N,64),1,1), MTLSizeMake(128,1,1), true);

        auto run_sw_bounds = [&](const char* fn, uint32_t M, MTLSize grid, MTLSize tg, bool with_a16, bool has_p) {
            ++st.cases_checked;
            const size_t total = static_cast<size_t>(M + 2u) * N + 64u;
            std::vector<uint16_t> init(total, canary16);
            id<MTLBuffer> bY = env.mkbuf(init.data(), total * 2u);
            QmmP qp{M, N, K, 0u};
            id<MTLComputePipelineState> p = with_a16 ? env.pso(env.lib_lin, fn, nk, a16) : env.pso(env.lib_lin, fn, nk);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            bind_buffers(enc, {bW1, bS1, bB1, bW2, bS2, bB2, bX, bY});
            if (has_p) [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const uint16_t* y = static_cast<const uint16_t*>([bY contents]);
            bool fin = true;
            const double r = rel_rmse_f16(y, Sw_ref, M * N, fin);
            if (!fin || r >= 2e-3) {
                ++st.value_failures;
                st.fail(std::string(fn) + " N=" + std::to_string(N) + " M=" + std::to_string(M) + " rel=" + std::to_string(r));
            }
            for (size_t i = static_cast<size_t>(M) * N; i < total; ++i) {
                if (y[i] != canary16) {
                    ++st.canary_corruptions;
                    st.fail(std::string(fn) + " N=" + std::to_string(N) + " M=" + std::to_string(M) + " canary corrupted at " + std::to_string(i));
                    break;
                }
            }
        };
        run_sw_bounds("tfc_sw_gemv1", 1,  MTLSizeMake(ceil_div(N,8),1,1),  MTLSizeMake(32,4,1),  false, false);
        run_sw_bounds("tfc_sw_gemv2", 2,  MTLSizeMake(ceil_div(N,4),1,1),  MTLSizeMake(128,1,1), false, false);
        run_sw_bounds("tfc_sw_gemv4", 4,  MTLSizeMake(ceil_div(N,8),1,1),  MTLSizeMake(128,1,1), false, true);
        run_sw_bounds("tfc_sw_nb1",   6,  MTLSizeMake(ceil_div(N,16),1,1), MTLSizeMake(256,1,1), true,  true);
        run_sw_bounds("tfc_sw_tiled", 64, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(128,1,1), true,  true);

        // Defect #4: Non-multiple-of-32 vocab head (both Tile288 and raw fallback)
        auto run_head_bounds = [&](const char* fn, id<MTLLibrary> lib, bool is_tile, bool is_blk, uint32_t M,
                                   MTLSize grid, MTLSize tg) {
            ++st.cases_checked;
            const size_t total = static_cast<size_t>(M + 2u) * N + 64u;
            std::vector<float> init(total, kCanaryF32);
            id<MTLBuffer> bY = env.mkbuf(init.data(), total * 4u);
            const uint32_t n_parts = static_cast<uint32_t>(grid.width);
            id<MTLBuffer> bParts = env.mkbuf(nullptr, static_cast<size_t>(M) * n_parts * sizeof(ArgOut));
            QmmP qp{M, N, K, 0u};
            BlkHP bhp{M, N, K, 0u, 0.0f, {0u, 0u, 0u}};
            id<MTLComputePipelineState> p = (is_tile || is_blk || std::strstr(fn, "gemv1"))
                ? env.pso(lib, fn, nk)
                : env.pso(lib, fn, nk, a16);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            if (is_blk) {
                bind_buffers(enc, {bT288, bX, bY, bParts});
                [enc setBytes:&bhp length:sizeof(bhp) atIndex:4];
            } else if (is_tile) {
                bind_buffers(enc, {bT288, bX, bY, bParts});
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            } else {
                bind_buffers(enc, {bW1, bS1, bB1, bX, bY, bParts});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* y = static_cast<const float*>([bY contents]);
            bool fin = true;
            const double r = rel_rmse(y, Y1_ref, M * N, fin);
            if (!fin || r >= 1e-4) {
                ++st.value_failures;
                st.fail(std::string(fn) + " V=" + std::to_string(N) + " rel=" + std::to_string(r));
            }
            for (size_t i = static_cast<size_t>(M) * N; i < total; ++i) {
                if (y[i] != kCanaryF32) {
                    ++st.canary_corruptions;
                    st.fail(std::string(fn) + " V=" + std::to_string(N) + " canary corrupted");
                    break;
                }
            }
            // Verify argmax parts stay strictly < N and find the exact argmax for row 0
            const ArgOut* parts = static_cast<const ArgOut*>([bParts contents]);
            uint32_t best_i = 0u; float best_v = -std::numeric_limits<float>::infinity();
            for (uint32_t pi = 0; pi < n_parts; ++pi) {
                if (parts[pi].idx >= N) st.fail(std::string(fn) + " V=" + std::to_string(N) + " OOB argmax idx");
                if (parts[pi].val > best_v || (parts[pi].val == best_v && parts[pi].idx < best_i)) {
                    best_v = parts[pi].val; best_i = parts[pi].idx;
                }
            }
            uint32_t ref_i = 0u;
            for (uint32_t n = 1; n < N; ++n) if (Y1_ref[n] > Y1_ref[ref_i]) ref_i = n;
            if (best_i != ref_i) {
                st.fail(std::string(fn) + " V=" + std::to_string(N) + " argmax=" + std::to_string(best_i) + " != " + std::to_string(ref_i));
            }
        };
        run_head_bounds("block_head_t288_gemv1_argmax", env.lib_blk,  true,  true,  1, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
        run_head_bounds("block_head_t288_batch_argmax", env.lib_blk,  true,  true,  5, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
        run_head_bounds("tfc_lin_gemv1_argmax",         env.lib_lin,  false, false, 1, MTLSizeMake(ceil_div(N,8),1,1),  MTLSizeMake(32,4,1));
        run_head_bounds("tfc_head_mma_max",             env.lib_head, false, false, 5, MTLSizeMake(ceil_div(N,32),1,1), MTLSizeMake(256,1,1));
    }

    // Defect #5: Position cap enforcement (<= 1,048,576 allowed, > 1,048,576 refused)
    {
        mi::validate_max_seq_len(1, "k_bounds");
        mi::validate_max_seq_len(static_cast<int>(mi::kMaxRopePosition), "k_bounds");
        st.cap_checks += 2;
        for (int bad : {0, -1, static_cast<int>(mi::kMaxRopePosition) + 1, 2000000}) {
            bool threw = false;
            try { mi::validate_max_seq_len(bad, "k_bounds"); } catch (const std::invalid_argument&) { threw = true; }
            ++st.cap_checks;
            if (!threw) st.fail("Defect #5 validate_max_seq_len accepted invalid cap " + std::to_string(bad));
        }
    }
    return st;
}

struct RowsStats {
    double max_abs_2_17 = 0.0;
    double max_abs_all = 0.0;
    int perm_mismatches = 0;
    int dup_mismatches = 0;
    int failures = 0;
    std::vector<std::string> errors;
    void fail(const std::string& msg) { ++failures; errors.push_back(msg); }
};

RowsStats run_k_rows(const Env& env, double max_gap_limit) {
    RowsStats st;
    const uint32_t N = 128u, K = 256u, MMAX = 73u;
    std::mt19937_64 rng(20260403);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<uint16_t> Xh(MMAX * K);
    for (size_t i = 0; i < Xh.size(); ++i) Xh[i] = f32_to_f16(xd(rng) * 0.4f);
    const Q4Mat W = make_q4(N, K, 777u);

    mi::blocks::LinearExec le;
    const uint32_t all_roles =
        (1u << mi::LIN1_ST) | (1u << mi::LIN2_ST) | (1u << mi::LIN3_ST) |
        (1u << mi::LIN8_ST) | (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    mi::blocks::LinearExecConfig lcfg;
    lcfg.cache_tag = "k_rows";
    lcfg.enable_tile_q4 = true;
    le.init(env.dev, {{N, K, true, all_roles}}, {}, lcfg);

    id<MTLBuffer> bW = env.mkbuf(W.W.data(), W.W.size() * 4u);
    id<MTLBuffer> bS = env.mkbuf(W.S.data(), W.S.size() * 2u);
    id<MTLBuffer> bB = env.mkbuf(W.B.data(), W.B.size() * 2u);
    id<MTLBuffer> bT = env.mk_tile288(W);

    mi::blocks::Q4MatRef w_raw{};
    w_raw.w.buffer = bW; w_raw.w.offset = 0; w_raw.w.dtype = mi::DType::U32;
    w_raw.s.buffer = bS; w_raw.s.offset = 0; w_raw.s.dtype = mi::DType::BF16;
    w_raw.b.buffer = bB; w_raw.b.offset = 0; w_raw.b.dtype = mi::DType::BF16;
    w_raw.out_dim = N; w_raw.in_dim = K;

    mi::blocks::Q4MatRef w_tile = w_raw;
    w_tile.tile.buffer = bT; w_tile.tile.offset = 0; w_tile.tile.dtype = mi::DType::U8;

    auto eval_rows = [&](const mi::blocks::Q4MatRef& wr, const std::vector<uint16_t>& Xin, uint32_t M) {
        id<MTLBuffer> bX = env.mkbuf(Xin.data(), static_cast<size_t>(M) * K * 2u);
        id<MTLBuffer> bY = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 4u);
        id<MTLCommandBuffer> cb = [env.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (env.use_runtime_lib && !wr.has_tile288()) {
            const std::vector<std::pair<uint32_t, uint32_t>> nk = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}};
            const std::vector<std::pair<uint32_t, bool>> a16 = {{mi::fc::FC_ALIGNED16, true}};
            QmmP qp{M, N, K, 0u};
            const char* fn = "tfc_lin_tiled_store";
            MTLSize grid = MTLSizeMake(ceil_div(N, 64), ceil_div(M, 64), 1), tg = MTLSizeMake(128, 1, 1);
            bool need_a16 = true;
            if (M == 1u) { fn = "tfc_lin_gemv1_store"; grid = MTLSizeMake(ceil_div(N, 8), 1, 1); tg = MTLSizeMake(32, 4, 1); need_a16 = false; }
            else if (M == 2u) { fn = "tfc_lin_gemv2_store"; grid = MTLSizeMake(ceil_div(N, 16), 1, 1); tg = MTLSizeMake(128, 1, 1); need_a16 = false; }
            else if (M == 3u) { fn = "tfc_lin_gemv3_store"; grid = MTLSizeMake(ceil_div(N, 16), 1, 1); tg = MTLSizeMake(128, 1, 1); need_a16 = false; }
            else if (M <= 8u) { fn = "tfc_lin_nb1_store"; grid = MTLSizeMake(ceil_div(N, 32), 1, 1); tg = MTLSizeMake(256, 1, 1); }
            else if (M <= 16u || (M >= 25u && M <= 32u)) { fn = "tfc_lin_nb2_store"; grid = MTLSizeMake(ceil_div(N, 32), ceil_div(M, 16), 1); tg = MTLSizeMake(256, 1, 1); }
            else if (M <= 48u) { fn = "tfc_lin_nb3_store"; grid = MTLSizeMake(ceil_div(N, 16), ceil_div(M, 24), 1); tg = MTLSizeMake(256, 1, 1); }
            id<MTLComputePipelineState> p = need_a16 ? env.pso(env.lib_lin, fn, nk, a16) : env.pso(env.lib_lin, fn, nk);
            [enc setComputePipelineState:p];
            bind_buffers(enc, {bW, bS, bB, bX, bY});
            if (need_a16) [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        } else {
            le.encode_linear(enc, wr, bX, 0, bY, 0, M, false);
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        std::vector<float> out(static_cast<size_t>(M) * N);
        std::memcpy(out.data(), [bY contents], out.size() * 4u);
        return out;
    };

    for (bool tiled : {false, true}) {
        const auto& wr = tiled ? w_tile : w_raw;
        const std::vector<float> y1 = eval_rows(wr, Xh, 1u);
        std::vector<uint32_t> ms;
        for (uint32_t m = 2; m <= 17; ++m) ms.push_back(m);
        for (uint32_t m : {24u, 32u, 48u, 64u, 73u}) ms.push_back(m);
        for (uint32_t M : ms) {
            const auto ym = eval_rows(wr, Xh, M);
            double md = 0.0;
            for (uint32_t n = 0; n < N; ++n) md = std::max(md, std::fabs(static_cast<double>(ym[n]) - static_cast<double>(y1[n])));
            if (M <= 17u) st.max_abs_2_17 = std::max(st.max_abs_2_17, md);
            st.max_abs_all = std::max(st.max_abs_all, md);
            if (M <= 17u && md > max_gap_limit) {
                st.fail(std::string(tiled ? "tile" : "raw") + " M=" + std::to_string(M) +
                        " gap=" + std::to_string(md) + " > " + std::to_string(max_gap_limit));
            }
        }

        // Permutation & duplication bitwise invariance within declared row classes (M=8, M=16)
        for (uint32_t M : {8u, 16u}) {
            const auto base = eval_rows(wr, Xh, M);
            std::vector<uint16_t> Xperm(M * K);
            const uint32_t target_slot = M - 3u;
            for (uint32_t r = 0; r < M; ++r) {
                const uint32_t src = (r == target_slot) ? 0u : ((r == 0u) ? target_slot : r);
                std::memcpy(Xperm.data() + static_cast<size_t>(r) * K, Xh.data() + static_cast<size_t>(src) * K, K * 2u);
            }
            const auto perm = eval_rows(wr, Xperm, M);
            if (std::memcmp(base.data(), perm.data() + static_cast<size_t>(target_slot) * N, N * 4u) != 0) {
                ++st.perm_mismatches;
                st.fail(std::string(tiled ? "tile" : "raw") + " M=" + std::to_string(M) + " permutation mismatch");
            }
            std::vector<uint16_t> Xdup(M * K);
            for (uint32_t r = 0; r < M; ++r) std::memcpy(Xdup.data() + static_cast<size_t>(r) * K, Xh.data(), K * 2u);
            const auto dup = eval_rows(wr, Xdup, M);
            for (uint32_t r = 0; r < M; ++r) {
                if (std::memcmp(base.data(), dup.data() + static_cast<size_t>(r) * N, N * 4u) != 0) {
                    ++st.dup_mismatches;
                    st.fail(std::string(tiled ? "tile" : "raw") + " M=" + std::to_string(M) + " duplication mismatch");
                    break;
                }
            }
        }
    }

    // End-to-end LinearExec auto-dispatch parity: Tile272 vs Tile288 (all M + split-K partials) & Tile544 vs Tile576 (memcmp == 0!)
    {
        const uint16_t eb0 = 117u, eb1 = 122u;
        const Q4Mat P1 = make_q4_t272(N, K, 9101u, eb0, false);
        const Q4Mat P2 = make_q4_t272(N, K, 9202u, eb1, false);
        mi::blocks::LinearExec le272;
        mi::blocks::LinearExecConfig cfg272;
        cfg272.cache_tag = "k_rows_272";
        cfg272.enable_tile_q4 = true;
        const uint32_t lin_roles = all_roles | (1u << mi::LIN1_P) | (1u << mi::LIN8_P) | (1u << mi::LIN_RED1) | (1u << mi::LIN_RED);
        le272.init(env.dev, {{N, K, true, lin_roles}}, {{N, K}}, cfg272);

        id<MTLBuffer> bT288 = env.mk_tile288(P1);
        id<MTLBuffer> bT272 = env.mk_tile272(P1, eb0);
        id<MTLBuffer> bT576 = env.mk_tile576(P1, P2);
        id<MTLBuffer> bT544 = env.mk_tile544(P1, eb0, P2, eb1);

        mi::blocks::Q4MatRef r288{};
        r288.out_dim = N; r288.in_dim = K;
        r288.tile.buffer = bT288; r288.tile.nbytes = [bT288 length]; r288.tile.dtype = mi::DType::U8;

        mi::blocks::Q4MatRef r272{};
        r272.out_dim = N; r272.in_dim = K;
        r272.tile.buffer = bT272; r272.tile.nbytes = [bT272 length]; r272.tile.dtype = mi::DType::U8;
        r272.tile_kind = mi::TileKind::TILE272; r272.tile_exp_base0 = eb0;

        mi::blocks::Q4MatRef r576{};
        r576.out_dim = N; r576.in_dim = K;
        r576.tile.buffer = bT576; r576.tile.nbytes = [bT576 length]; r576.tile.dtype = mi::DType::U8;

        mi::blocks::Q4MatRef r544{};
        r544.out_dim = N; r544.in_dim = K;
        r544.tile.buffer = bT544; r544.tile.nbytes = [bT544 length]; r544.tile.dtype = mi::DType::U8;
        r544.tile_kind = mi::TileKind::TILE544; r544.tile_exp_base0 = eb0; r544.tile_exp_base1 = eb1;

        mi::blocks::Q4MatRef r_dummy{};
        r_dummy.out_dim = N; r_dummy.in_dim = K;

        std::vector<uint32_t> check_ms;
        for (uint32_t m = 1; m <= 17; ++m) check_ms.push_back(m);
        for (uint32_t m : {24u, 32u, 48u, 64u, 73u}) check_ms.push_back(m);
        for (uint32_t M : check_ms) {
            id<MTLBuffer> bX  = env.mkbuf(Xh.data(), static_cast<size_t>(M) * K * 2u);
            id<MTLBuffer> bY0 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 4u);
            id<MTLBuffer> bY1 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 4u);
            id<MTLBuffer> bS0 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 2u);
            id<MTLBuffer> bS1 = env.mkbuf(nullptr, static_cast<size_t>(M) * N * 2u);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            le272.encode_linear(enc, r288, bX, 0, bY0, 0, M, false);
            le272.encode_linear(enc, r272, bX, 0, bY1, 0, M, false);
            le272.encode_swiglu(enc, r576, r_dummy, bX, 0, bS0, M, false);
            le272.encode_swiglu(enc, r544, r_dummy, bX, 0, bS1, M, false);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (std::memcmp([bY0 contents], [bY1 contents], static_cast<size_t>(M) * N * 4u) != 0) {
                st.fail("LinearExec encode_linear Tile272 vs Tile288 M=" + std::to_string(M) + " NOT bit-exact!");
            }
            if (std::memcmp([bS0 contents], [bS1 contents], static_cast<size_t>(M) * N * 2u) != 0) {
                st.fail("LinearExec encode_swiglu Tile544 vs Tile576 M=" + std::to_string(M) + " NOT bit-exact!");
            }
        }
        // Split-K encode_partials parity across M in {1, 5, 9, 10, 14}
        for (uint32_t M : {1u, 5u, 9u, 10u, 14u}) {
            const uint32_t sk = 2u;
            id<MTLBuffer> bX  = env.mkbuf(Xh.data(), static_cast<size_t>(M) * K * 2u);
            id<MTLBuffer> bP0 = env.mkbuf(nullptr, static_cast<size_t>(sk) * M * N * 4u);
            id<MTLBuffer> bP1 = env.mkbuf(nullptr, static_cast<size_t>(sk) * M * N * 4u);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            le272.encode_partials(enc, r288, bX, 0, bP0, M, sk);
            le272.encode_partials(enc, r272, bX, 0, bP1, M, sk);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (std::memcmp([bP0 contents], [bP1 contents], static_cast<size_t>(sk) * M * N * 4u) != 0) {
                st.fail("LinearExec encode_partials Tile272 vs Tile288 M=" + std::to_string(M) + " NOT bit-exact!");
            }
        }
    }
    return st;
}

struct DeqStats {
    int formats_checked = 0;
    int elements_checked = 0;
    uint32_t max_ulp = 0;
    int failures = 0;
    std::vector<std::string> errors;
    void fail(const std::string& msg) { ++failures; errors.push_back(msg); }
};

// Gate K-DEQ: verifies GPU dequantization in FP32 is bitwise equal (0 ULP)
// to the exact CPU reference decoder across Q4_G64 raw, Tile288 Q4_G64, and extreme-BF16 scales.
DeqStats run_k_deq(const Env& env) {
    DeqStats st;
    const uint32_t N = 64u, K = 128u;
    const std::vector<std::pair<uint32_t, uint32_t>> nk = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}};
    const std::vector<std::pair<uint32_t, bool>> a16 = {{mi::fc::FC_ALIGNED16, true}};
    const uint16_t one_h = f32_to_f16(1.0f);
    std::vector<uint16_t> X_eye(K * K, 0u);
    for (uint32_t k = 0; k < K; ++k) X_eye[k * K + k] = one_h;
    id<MTLBuffer> bX = env.mkbuf(X_eye.data(), X_eye.size() * 2u);

    auto run_format = [&](const char* label, const Q4Mat& mat, bool tiled) {
        ++st.formats_checked;
        id<MTLBuffer> bW = env.mkbuf(mat.W.data(), mat.W.size() * 4u);
        id<MTLBuffer> bS = env.mkbuf(mat.S.data(), mat.S.size() * 2u);
        id<MTLBuffer> bB = env.mkbuf(mat.B.data(), mat.B.size() * 2u);
        id<MTLBuffer> bT = tiled ? env.mk_tile288(mat) : nil;
        id<MTLBuffer> bY = [env.dev newBufferWithLength:static_cast<size_t>(K) * N * 4u options:MTLResourceStorageModeShared];
        QmmP qp{K, N, K, 0u};
        id<MTLComputePipelineState> p = tiled
            ? env.pso(env.lib_lin, "tfc_lin_t288_tiled", nk)
            : env.pso(env.lib_lin, "tfc_lin_tiled_store", nk, a16);
        id<MTLCommandBuffer> cb = [env.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        if (tiled) {
            bind_buffers(enc, {bT, bX, bY});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        } else {
            bind_buffers(enc, {bW, bS, bB, bX, bY});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64), ceil_div(K, 32), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const float* y = static_cast<const float*>([bY contents]);
        uint32_t worst_ulp = 0u;
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t n = 0; n < N; ++n) {
                ++st.elements_checked;
                const uint32_t g = k / 64u;
                const uint32_t word = mat.W[n * mat.KW + (k / 8u)];
                const uint32_t nib = (word >> ((k & 7u) * 4u)) & 0xFu;
                const float ref_f = std::fmaf(bf16_to_f32(mat.S[n * mat.KG + g]), static_cast<float>(nib), bf16_to_f32(mat.B[n * mat.KG + g]));
                const float got_f = y[k * N + n];
                uint32_t ru = 0u, gu = 0u;
                std::memcpy(&ru, &ref_f, 4);
                std::memcpy(&gu, &got_f, 4);
                if (ref_f == 0.0f && got_f == 0.0f) continue;
                const uint32_t ulp = (ru >= gu) ? (ru - gu) : (gu - ru);
                if (ulp > worst_ulp) worst_ulp = ulp;
            }
        }
        if (worst_ulp > st.max_ulp) st.max_ulp = worst_ulp;
        if (worst_ulp > 0u) {
            st.fail(std::string(label) + ": bitwise FP32 dequant mismatch (max_ulp=" + std::to_string(worst_ulp) + ")");
        }
    };

    auto run_gemv1 = [&](const char* label, const Q4Mat& mat, bool tiled) {
        ++st.formats_checked;
        id<MTLBuffer> bW = env.mkbuf(mat.W.data(), mat.W.size() * 4u);
        id<MTLBuffer> bS = env.mkbuf(mat.S.data(), mat.S.size() * 2u);
        id<MTLBuffer> bB = env.mkbuf(mat.B.data(), mat.B.size() * 2u);
        id<MTLBuffer> bT = tiled ? env.mk_tile288(mat) : nil;
        id<MTLBuffer> bY = [env.dev newBufferWithLength:static_cast<size_t>(N) * 4u options:MTLResourceStorageModeShared];
        id<MTLComputePipelineState> p = env.pso(env.lib_lin, tiled ? "tfc_lin_t288_gemv1" : "tfc_lin_gemv1_store", nk);
        QmmP qp{1u, N, K, 0u};
        uint32_t worst_ulp = 0u;
        for (uint32_t k = 0; k < K; k += 8u) {
            std::vector<uint16_t> x1(K, 0u);
            x1[k] = one_h;
            id<MTLBuffer> bx1 = env.mkbuf(x1.data(), K * 2u);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            if (tiled) {
                bind_buffers(enc, {bT, bx1, bY});
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                bind_buffers(enc, {bW, bS, bB, bx1, bY});
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* y = static_cast<const float*>([bY contents]);
            for (uint32_t n = 0; n < N; ++n) {
                ++st.elements_checked;
                const uint32_t g = k / 64u;
                const uint32_t nib = (mat.W[n * mat.KW + (k / 8u)] >> ((k & 7u) * 4u)) & 0xFu;
                const float ref_f = std::fmaf(bf16_to_f32(mat.S[n * mat.KG + g]), static_cast<float>(nib), bf16_to_f32(mat.B[n * mat.KG + g]));
                const float got_f = y[n];
                if (ref_f == 0.0f && got_f == 0.0f) continue;
                uint32_t ru = 0u, gu = 0u;
                std::memcpy(&ru, &ref_f, 4);
                std::memcpy(&gu, &got_f, 4);
                const uint32_t ulp = (ru >= gu) ? (ru - gu) : (gu - ru);
                if (ulp > worst_ulp) worst_ulp = ulp;
            }
        }
        if (worst_ulp > st.max_ulp) st.max_ulp = worst_ulp;
        if (worst_ulp > 0u) {
            st.fail(std::string(label) + ": bitwise FP32 dequant mismatch (max_ulp=" + std::to_string(worst_ulp) + ")");
        }
    };

    const Q4Mat std_mat = make_q4(N, K, 20260901u, false);
    const Q4Mat ext_mat = make_q4(N, K, 20260902u, true);
    run_format("q4_g64_tiled_raw", std_mat, false);
    run_format("q4_g64_tiled_tile288", std_mat, true);
    run_gemv1("q4_g64_gemv1_raw_extreme_bf16", ext_mat, false);
    run_gemv1("q4_g64_gemv1_tile288_extreme_bf16", ext_mat, true);

    // Tile272 bitwise FP32 dequant parity (0 ULP): tiled, extreme-BF16 gemv1, and ~w gauge-flip gemv1.
    const std::vector<std::pair<uint32_t, uint32_t>> nk_p = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_QUANT_SCHEME, 1u}};
    auto run_t272_tiled = [&](const char* label, const Q4Mat& mat, uint16_t eb) {
        ++st.formats_checked;
        id<MTLBuffer> bT = env.mk_tile272(mat, eb);
        id<MTLBuffer> bY = [env.dev newBufferWithLength:static_cast<size_t>(K) * N * 4u options:MTLResourceStorageModeShared];
        QmmP qp{K, N, K, 0u};
        const uint32_t exp_u = eb;
        id<MTLComputePipelineState> p = env.pso(env.lib_lin, "tfc_lin_t288_tiled", nk_p);
        id<MTLCommandBuffer> cb = [env.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        bind_buffers(enc, {bT, bX, bY});
        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        [enc setBytes:&exp_u length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64), ceil_div(K, 64), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const float* y = static_cast<const float*>([bY contents]);
        uint32_t worst_ulp = 0u;
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t n = 0; n < N; ++n) {
                ++st.elements_checked;
                const uint32_t g = k / 64u;
                const uint32_t nib = (mat.W[n * mat.KW + (k / 8u)] >> ((k & 7u) * 4u)) & 0xFu;
                const float ref_f = std::fmaf(bf16_to_f32(mat.S[n * mat.KG + g]), static_cast<float>(nib), bf16_to_f32(mat.B[n * mat.KG + g]));
                const float got_f = y[k * N + n];
                if (ref_f == 0.0f && got_f == 0.0f) continue;
                uint32_t ru = 0u, gu = 0u;
                std::memcpy(&ru, &ref_f, 4);
                std::memcpy(&gu, &got_f, 4);
                const uint32_t ulp = (ru >= gu) ? (ru - gu) : (gu - ru);
                if (ulp > worst_ulp) worst_ulp = ulp;
            }
        }
        if (worst_ulp > st.max_ulp) st.max_ulp = worst_ulp;
        if (worst_ulp > 0u) {
            st.fail(std::string(label) + ": bitwise FP32 dequant mismatch (max_ulp=" + std::to_string(worst_ulp) + ")");
        }
    };
    auto run_t272_gemv1 = [&](const char* label, const Q4Mat& mat, uint16_t eb) {
        ++st.formats_checked;
        id<MTLBuffer> bT = env.mk_tile272(mat, eb);
        id<MTLBuffer> bY = [env.dev newBufferWithLength:static_cast<size_t>(N) * 4u options:MTLResourceStorageModeShared];
        QmmP qp{1u, N, K, 0u};
        const uint32_t exp_u = eb;
        id<MTLComputePipelineState> p = env.pso(env.lib_lin, "tfc_lin_t288_gemv1", nk_p);
        uint32_t worst_ulp = 0u;
        for (uint32_t k = 0; k < K; k += 8u) {
            std::vector<uint16_t> x1(K, 0u);
            x1[k] = one_h;
            id<MTLBuffer> bx1 = env.mkbuf(x1.data(), K * 2u);
            id<MTLCommandBuffer> cb = [env.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            bind_buffers(enc, {bT, bx1, bY});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc setBytes:&exp_u length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* y = static_cast<const float*>([bY contents]);
            for (uint32_t n = 0; n < N; ++n) {
                ++st.elements_checked;
                const uint32_t g = k / 64u;
                const uint32_t nib = (mat.W[n * mat.KW + (k / 8u)] >> ((k & 7u) * 4u)) & 0xFu;
                const float ref_f = std::fmaf(bf16_to_f32(mat.S[n * mat.KG + g]), static_cast<float>(nib), bf16_to_f32(mat.B[n * mat.KG + g]));
                const float got_f = y[n];
                if (ref_f == 0.0f && got_f == 0.0f) continue;
                uint32_t ru = 0u, gu = 0u;
                std::memcpy(&ru, &ref_f, 4);
                std::memcpy(&gu, &got_f, 4);
                const uint32_t ulp = (ru >= gu) ? (ru - gu) : (gu - ru);
                if (ulp > worst_ulp) worst_ulp = ulp;
            }
        }
        if (worst_ulp > st.max_ulp) st.max_ulp = worst_ulp;
        if (worst_ulp > 0u) {
            st.fail(std::string(label) + ": bitwise FP32 dequant mismatch (max_ulp=" + std::to_string(worst_ulp) + ")");
        }
    };
    const Q4Mat t272_sym  = make_q4_t272(N, K, 20260903u, 117u, false, /*symmetric_k=*/true);
    const Q4Mat t272_wide = make_q4_t272(N, K, 20260906u, 117u, false, false);
    const Q4Mat t272_ext  = make_q4_t272(N, K, 20260904u, 138u, false, false);
    const Q4Mat t272_flip = make_q4_t272(N, K, 20260905u, 119u, true,  false);
    run_t272_tiled("q4_g64_tiled_tile272", t272_sym, 117u);
    run_t272_gemv1("q4_g64_gemv1_tile272_wide_k", t272_wide, 117u);
    run_t272_gemv1("q4_g64_gemv1_tile272_extreme_bf16", t272_ext, 138u);
    run_t272_gemv1("q4_g64_gemv1_tile272_gauge_flip", t272_flip, 119u);
    return st;
}

} // namespace

int main(int argc, char** argv) {
    ScopedTestCacheDirs cache_guard("mometal_kgates_cache");
    @autoreleasepool {
        std::string suite = "all";
        std::string shader_dir;
        bool json_out = false;
        double max_gap_limit = 5e-5;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) suite = argv[++i];
            else if (std::strcmp(argv[i], "--shader-dir") == 0 && i + 1 < argc) shader_dir = argv[++i];
            else if (std::strcmp(argv[i], "--json") == 0) json_out = true;
            else if (std::strcmp(argv[i], "--max-gap") == 0 && i + 1 < argc) max_gap_limit = std::stod(argv[++i]);
        }

        Env env(shader_dir);
        int total_fail = 0;
        if (suite == "k-acc") {
            const auto s = run_k_acc(env); total_fail = s.failures;
            if (json_out) std::printf("{\"gate\":\"K-ACC\",\"ok\":%s,\"violations\":%d,\"metrics\":{\"violations\":%d,\"min_linear_bits\":%.3f,\"min_head_bits\":%.3f,\"min_swiglu_bits\":%.3f,\"sw4_large_act_rel\":%.6e,\"extreme_bf16_rel\":%.6e}}\n", s.failures==0?"true":"false", s.failures, s.failures, s.min_linear_bits, s.min_head_bits, s.min_swiglu_bits, s.sw4_large_act_rel, s.extreme_bf16_rel);
            else std::printf("K-ACC: %s (linear=%.2f bits, head=%.2f bits, swiglu=%.2f bits, sw4_5000=%.2e, bf16_1e5=%.2e)\n", s.failures==0?"PASS":"FAIL", s.min_linear_bits, s.min_head_bits, s.min_swiglu_bits, s.sw4_large_act_rel, s.extreme_bf16_rel);
            for (const auto& e : s.errors) std::fprintf(stderr, "  [K-ACC] %s\n", e.c_str());
        } else if (suite == "k-bounds") {
            const auto s = run_k_bounds(env); total_fail = s.failures;
            if (json_out) std::printf("{\"gate\":\"K-BOUNDS\",\"ok\":%s,\"violations\":%d,\"metrics\":{\"violations\":%d,\"cases_checked\":%d,\"canary_corruptions\":%d,\"value_failures\":%d,\"cap_checks\":%d}}\n", s.failures==0?"true":"false", s.failures, s.failures, s.cases_checked, s.canary_corruptions, s.value_failures, s.cap_checks);
            else std::printf("K-BOUNDS: %s (cases=%d, canary_corruptions=%d, value_failures=%d, cap_checks=%d)\n", s.failures==0?"PASS":"FAIL", s.cases_checked, s.canary_corruptions, s.value_failures, s.cap_checks);
            for (const auto& e : s.errors) std::fprintf(stderr, "  [K-BOUNDS] %s\n", e.c_str());
        } else if (suite == "k-rows") {
            const auto s = run_k_rows(env, max_gap_limit); total_fail = s.failures;
            if (json_out) std::printf("{\"gate\":\"K-ROWS\",\"ok\":%s,\"violations\":%d,\"metrics\":{\"violations\":%d,\"max_abs_2_17\":%.6e,\"max_abs_all\":%.6e,\"perm_mismatches\":%d,\"dup_mismatches\":%d}}\n", s.failures==0?"true":"false", s.failures, s.failures, s.max_abs_2_17, s.max_abs_all, s.perm_mismatches, s.dup_mismatches);
            else std::printf("K-ROWS: %s (max_abs_2_17=%.3e, max_abs_all=%.3e, perm_mismatches=%d, dup_mismatches=%d)\n", s.failures==0?"PASS":"FAIL", s.max_abs_2_17, s.max_abs_all, s.perm_mismatches, s.dup_mismatches);
            for (const auto& e : s.errors) std::fprintf(stderr, "  [K-ROWS] %s\n", e.c_str());
        } else if (suite == "k-deq") {
            const auto s = run_k_deq(env); total_fail = s.failures;
            if (json_out) std::printf("{\"gate\":\"K-DEQ\",\"ok\":%s,\"violations\":%d,\"metrics\":{\"violations\":%d,\"formats_checked\":%d,\"elements_checked\":%d,\"max_ulp\":%u}}\n", s.failures==0?"true":"false", s.failures, s.failures, s.formats_checked, s.elements_checked, s.max_ulp);
            else std::printf("K-DEQ: %s (formats=%d, elements=%d, max_ulp=%u)\n", s.failures==0?"PASS":"FAIL", s.formats_checked, s.elements_checked, s.max_ulp);
            for (const auto& e : s.errors) std::fprintf(stderr, "  [K-DEQ] %s\n", e.c_str());
        } else {
            const auto a = run_k_acc(env); const auto b = run_k_bounds(env); const auto r = run_k_rows(env, max_gap_limit); const auto d = run_k_deq(env);
            total_fail = a.failures + b.failures + r.failures + d.failures;
            std::printf("K-ACC:    %s (lin=%.2fb head=%.2fb sw=%.2fb sw4=%.2e bf16=%.2e)\n", a.failures==0?"PASS":"FAIL", a.min_linear_bits, a.min_head_bits, a.min_swiglu_bits, a.sw4_large_act_rel, a.extreme_bf16_rel);
            std::printf("K-BOUNDS: %s (cases=%d canary=%d val=%d cap=%d)\n", b.failures==0?"PASS":"FAIL", b.cases_checked, b.canary_corruptions, b.value_failures, b.cap_checks);
            std::printf("K-ROWS:   %s (max_2_17=%.3e max_all=%.3e perm=%d dup=%d)\n", r.failures==0?"PASS":"FAIL", r.max_abs_2_17, r.max_abs_all, r.perm_mismatches, r.dup_mismatches);
            std::printf("K-DEQ:    %s (formats=%d elements=%d max_ulp=%u)\n", d.failures==0?"PASS":"FAIL", d.formats_checked, d.elements_checked, d.max_ulp);
            for (const auto& e : a.errors) std::fprintf(stderr, "  [K-ACC] %s\n", e.c_str());
            for (const auto& e : b.errors) std::fprintf(stderr, "  [K-BOUNDS] %s\n", e.c_str());
            for (const auto& e : r.errors) std::fprintf(stderr, "  [K-ROWS] %s\n", e.c_str());
            for (const auto& e : d.errors) std::fprintf(stderr, "  [K-DEQ] %s\n", e.c_str());
        }
        return (total_fail == 0) ? 0 : 1;
    }
}
