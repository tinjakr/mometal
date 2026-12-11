// Synthetic Metal 4.0 NAX (mpp::tensor_ops::matmul2d) dynamic-quantization parity test.
// Compares Metal 4.0 NAX outputs vs Metal 3.0 TFC reference AND FP64 CPU reference across all 15 MLX affine
// schemes (bits in {3,4,5,6,8} x group_size in {32,64,128}) plus unquantized BF16/F16 for:
//   1. Dense tiled linear prefill (LinearExec::encode_linear)
//   2. Fused gate/up SwiGLU prefill (LinearExec::encode_swiglu, matching & mixed per-matrix schemes)
//   3. LM head tiled argmax (LinearExec::pso_m4_lmhead / qmm_dyn_tiled_lmhead_max_f16x_m4)
//   4. Routed + shared MoE prefill (direct m4_moe_{gut,dnt}{32,64} + full q4m::Moe encode & encode_routed)
//
// Designed to be lightweight (<25 MB peak VRAM, finishes in ~1-2 s, zero model weights on disk).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "blocks/linear_exec.hpp"
#include "core/embedded_metallib.hpp"
#include "core/metal_bind.hpp"
#include "core/metal_ctx.hpp"
#include "core/quant_spec.hpp"
#include "models/qwen4/qwen4_parts.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                       \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);     \
            ++g_fail;                                                                               \
            return false;                                                                           \
        }                                                                                           \
    } while (0)

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16(float f) noexcept {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_to_f32(uint16_t u) noexcept {
    _Float16 h = 0;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

inline float clamp_f16_f32(float v) noexcept {
    return f16_to_f32(f32_to_f16(std::clamp(v, -65504.0f, 65504.0f)));
}

inline double silu_f64(double x) noexcept {
    return (x > -80.0) ? (x / (1.0 + std::exp(-x))) : 0.0;
}

struct ScopedM4Env {
    bool had_force = false, had_disable = false;
    std::string old_force, old_disable;

    ScopedM4Env(bool enable_m4) {
        if (const char* p = std::getenv("MOMETAL_FORCE_METAL4")) { had_force = true; old_force = p; }
        if (const char* p = std::getenv("MOMETAL_DISABLE_METAL4")) { had_disable = true; old_disable = p; }
        if (enable_m4) {
            unsetenv("MOMETAL_DISABLE_METAL4");
            setenv("MOMETAL_FORCE_METAL4", "1", 1);
        } else {
            unsetenv("MOMETAL_FORCE_METAL4");
            setenv("MOMETAL_DISABLE_METAL4", "1", 1);
        }
    }
    ~ScopedM4Env() {
        if (had_force) setenv("MOMETAL_FORCE_METAL4", old_force.c_str(), 1);
        else unsetenv("MOMETAL_FORCE_METAL4");
        if (had_disable) setenv("MOMETAL_DISABLE_METAL4", old_disable.c_str(), 1);
        else unsetenv("MOMETAL_DISABLE_METAL4");
    }
};

struct DynHostMat {
    uint32_t experts = 0;
    uint32_t N = 0, K = 0;
    mi::QuantSpec spec = mi::QuantSpec::q4_g64();
    std::vector<uint8_t>  W;
    std::vector<uint16_t> S;
    std::vector<uint16_t> B;
    std::vector<double>   W_f64;
};

DynHostMat make_dyn_mat(uint32_t experts, uint32_t N, uint32_t K, const mi::QuantSpec& spec,
                        uint64_t seed, bool tiny_scales = false, bool huge_scales = false) {
    DynHostMat m;
    m.experts = experts;
    m.N = N;
    m.K = K;
    m.spec = spec;
    const uint32_t total_rows = (experts > 0u ? experts : 1u) * N;
    const size_t rb = spec.row_bytes(K);
    const size_t ng = spec.groups(K);
    m.W.assign(static_cast<size_t>(total_rows) * rb, 0u);
    m.S.assign(static_cast<size_t>(total_rows) * ng, 0u);
    m.B.assign(static_cast<size_t>(total_rows) * ng, 0u);
    m.W_f64.assign(static_cast<size_t>(total_rows) * K, 0.0);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    if (spec.is_bf16()) {
        for (uint32_t r = 0; r < total_rows; ++r) {
            uint8_t* row_p = m.W.data() + static_cast<size_t>(r) * rb;
            for (uint32_t k = 0; k < K; ++k) {
                const uint16_t bf = f32_to_bf16(0.35f * udist(rng));
                std::memcpy(row_p + static_cast<size_t>(k) * 2u, &bf, 2u);
                m.W_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(bf16_to_f32(bf));
            }
        }
        return m;
    }
    if (spec.is_f16()) {
        for (uint32_t r = 0; r < total_rows; ++r) {
            uint8_t* row_p = m.W.data() + static_cast<size_t>(r) * rb;
            for (uint32_t k = 0; k < K; ++k) {
                const uint16_t hf = f32_to_f16(0.35f * udist(rng));
                std::memcpy(row_p + static_cast<size_t>(k) * 2u, &hf, 2u);
                m.W_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(f16_to_f32(hf));
            }
        }
        return m;
    }

    const uint32_t max_q = (1u << spec.bits) - 1u;
    std::uniform_int_distribution<uint32_t> qdist(0u, max_q);
    std::vector<uint8_t> codes(K);
    std::vector<float> row_f32(K);
    const float q_half = 0.5f * static_cast<float>(max_q);

    for (uint32_t r = 0; r < total_rows; ++r) {
        for (uint32_t g = 0; g < ng; ++g) {
            float sc = 0.0f, bi = 0.0f;
            if (huge_scales && (g == ng - 1u) && (r % 4u == 0u)) {
                sc = 80.0f;
                bi = -q_half * sc;
            } else if (tiny_scales) {
                sc = 2.0e-5f + 1.0e-5f * static_cast<float>(r % 3u);
                bi = -q_half * sc + 1.0e-5f * udist(rng);
            } else {
                const float base_sc = 0.4f / static_cast<float>(max_q);
                sc = base_sc * (0.5f + 0.5f * static_cast<float>((r + g) % 4u));
                bi = -q_half * sc + 0.02f * udist(rng);
            }
            m.S[static_cast<size_t>(r) * ng + g] = f32_to_bf16(sc);
            m.B[static_cast<size_t>(r) * ng + g] = f32_to_bf16(bi);
        }
        for (uint32_t k = 0; k < K; ++k) codes[k] = static_cast<uint8_t>(qdist(rng));
        mi::pack_mlx_affine_codes_u8(codes.data(), K, spec.bits, m.W.data() + static_cast<size_t>(r) * rb);
        mi::dequant_mlx_row_f32(m.W.data() + static_cast<size_t>(r) * rb,
                                m.S.data() + static_cast<size_t>(r) * ng,
                                m.B.data() + static_cast<size_t>(r) * ng,
                                K, spec, row_f32.data());
        for (uint32_t k = 0; k < K; ++k) {
            m.W_f64[static_cast<size_t>(r) * K + k] = static_cast<double>(row_f32[k]);
        }
    }
    return m;
}

struct GpuMatBufs {
    id<MTLBuffer> bw = nil, bs = nil, bb = nil;
    mi::blocks::Q4MatRef lin_ref{};
    q4m::Q4W q4w{};
};

GpuMatBufs upload_mat(id<MTLDevice> dev, const DynHostMat& m, size_t byte_pad = 0u) {
    GpuMatBufs g;
    auto mk = [&](const void* data, size_t nbytes, size_t pad) -> id<MTLBuffer> {
        const size_t total = std::max<size_t>(16u, nbytes + pad);
        id<MTLBuffer> buf = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
        std::memset([buf contents], 0, total);
        if (nbytes > 0u) std::memcpy(static_cast<uint8_t*>([buf contents]) + pad, data, nbytes);
        return buf;
    };
    g.bw = mk(m.W.data(), m.W.size(), byte_pad);
    const size_t sb_pad = (byte_pad > 0u) ? 2u : 0u;
    if (m.spec.is_unquantized()) {
        g.bs = g.bw;
        g.bb = g.bw;
    } else {
        g.bs = mk(m.S.data(), m.S.size() * sizeof(uint16_t), sb_pad);
        g.bb = mk(m.B.data(), m.B.size() * sizeof(uint16_t), sb_pad);
    }

    mi::TensorView tw, ts, tb;
    tw.buffer = g.bw;
    tw.offset = byte_pad;
    tw.nbytes = m.W.size();
    tw.dtype  = m.spec.is_bf16() ? mi::DType::BF16 : (m.spec.is_f16() ? mi::DType::F16 : mi::DType::U32);
    if (m.experts > 0u) tw.shape = {m.experts, m.N, static_cast<int64_t>(m.spec.is_unquantized() ? m.K : m.spec.row_bytes(m.K) / 4u)};
    else                tw.shape = {m.N, static_cast<int64_t>(m.spec.is_unquantized() ? m.K : m.spec.row_bytes(m.K) / 4u)};

    if (m.spec.is_unquantized()) {
        ts = tw;
        tb = tw;
    } else {
        ts.buffer = g.bs; ts.offset = sb_pad; ts.nbytes = m.S.size() * 2u; ts.dtype = mi::DType::BF16;
        tb.buffer = g.bb; tb.offset = sb_pad; tb.nbytes = m.B.size() * 2u; tb.dtype = mi::DType::BF16;
        if (m.experts > 0u) { ts.shape = {m.experts, m.N, static_cast<int64_t>(m.spec.groups(m.K))}; tb.shape = ts.shape; }
        else                { ts.shape = {m.N, static_cast<int64_t>(m.spec.groups(m.K))}; tb.shape = ts.shape; }
    }

    g.lin_ref.w = tw; g.lin_ref.s = ts; g.lin_ref.b = tb;
    g.lin_ref.out_dim = m.N;
    g.lin_ref.in_dim  = m.K;
    g.lin_ref.qscheme = m.spec.scheme_code();

    g.q4w.w = tw; g.q4w.s = ts; g.q4w.b = tb;
    g.q4w.out = m.N; g.q4w.in = m.K; g.q4w.experts = m.experts;
    g.q4w.qspec = m.spec;
    return g;
}

std::vector<mi::QuantSpec> all_test_specs() {
    std::vector<mi::QuantSpec> out;
    for (uint8_t bits : {uint8_t(3), uint8_t(4), uint8_t(5), uint8_t(6), uint8_t(8)}) {
        for (uint16_t gs : {uint16_t(32), uint16_t(64), uint16_t(128)}) {
            out.push_back(mi::QuantSpec{bits, gs, 0u});
        }
    }
    out.push_back(mi::QuantSpec::bf16());
    out.push_back(mi::QuantSpec::f16());
    return out;
}

struct ParityStats {
    double max_abs_m4_vs_m3 = 0.0;
    double rel_rmse_m4_cpu  = 0.0;
    double rel_rmse_m3_cpu  = 0.0;
};

// ============================================================================
// Suite 1: Dense Linear Prefill (LinearExec::encode_linear) M4 NAX vs Metal 3.0 & CPU
// ============================================================================
bool test_dense_linear_nax(mi::MetalContext& ctx) {
    std::printf("\n[1/4] Dense Linear Prefill (LinearExec::encode_linear): M4 NAX vs Metal 3.0\n");
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();

    const auto specs = all_test_specs();
    struct ShapeCase { uint32_t M, N, K; bool add_res; size_t pad; const char* tag; };
    const ShapeCase cases[] = {
        {64u,  128u, 128u, false, 0u, "M64_N128_K128_a16"},
        {128u, 256u, 256u, true,  0u, "M128_N256_K256_res"},
        {75u,  128u, 256u, false, 4u, "M75_N128_K256_unaligned"},
    };

    double worst_m4_vs_m3 = 0.0;
    double worst_normal_m4_vs_m3 = 0.0;
    double worst_m4_vs_cpu = 0.0;
    uint32_t cases_checked = 0u;

    for (const auto& sc : cases) {
        double shape_worst_normal = 0.0;
        std::vector<mi::LinearShape> shapes;
        for (const auto& sp : specs) {
            const uint32_t qs = sp.scheme_code();
            const bool a16 = (sc.pad == 0u) && ((sp.row_bytes(sc.K) & 15u) == 0u);
            const uint32_t roles = (1u << mi::LIN8_ST) | (1u << mi::LIN8_RES) |
                                   (1u << mi::LIN16_ST) | (1u << mi::LIN16_RES) |
                                   (1u << mi::LIN24_ST) | (1u << mi::LIN24_RES) |
                                   (1u << mi::LINT_ST) | (1u << mi::LINT_RES);
            shapes.push_back(mi::LinearShape{sc.N, sc.K, a16, roles, qs});
        }

        mi::blocks::LinearExec exec_m3, exec_m4;
        {
            ScopedM4Env env(false);
            mi::blocks::LinearExecConfig cfg;
            cfg.cache_tag = "test_m4_lin_m3";
            cfg.enable_metal4_nax = false;
            exec_m3.init(ctx, shapes, {}, cfg);
            CHECK(!exec_m3.metal4_nax_active(), "Metal 3.0 reference unexpectedly activated NAX");
        }
        {
            ScopedM4Env env(true);
            mi::blocks::LinearExecConfig cfg;
            cfg.cache_tag = "test_m4_lin_m4";
            cfg.enable_metal4_nax = true;
            exec_m4.init(ctx, shapes, {}, cfg);
            CHECK(exec_m4.metal4_nax_active(), "Metal 4.0 NAX failed to activate in LinearExec (%s)", sc.tag);
        }

        std::mt19937_64 rng(400100ull + sc.M * 13u + sc.pad);
        std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
        std::vector<uint16_t> X_h(static_cast<size_t>(sc.M) * sc.K);
        std::vector<double>   X_f64(static_cast<size_t>(sc.M) * sc.K);
        for (size_t i = 0; i < X_h.size(); ++i) {
            X_h[i] = f32_to_f16(xdist(rng));
            X_f64[i] = static_cast<double>(f16_to_f32(X_h[i]));
        }
        std::vector<float> Y_init(static_cast<size_t>(sc.M) * sc.N, 0.0f);
        if (sc.add_res) {
            for (float& v : Y_init) v = 0.25f * xdist(rng);
        }

        @autoreleasepool {
            id<MTLBuffer> bX  = [dev newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY3 = [dev newBufferWithLength:static_cast<size_t>(sc.M) * sc.N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY4 = [dev newBufferWithLength:static_cast<size_t>(sc.M) * sc.N * 4u options:MTLResourceStorageModeShared];

            for (size_t si = 0; si < specs.size(); ++si) {
                const auto& sp = specs[si];
                const bool tiny_q8 = ((sc.M == 64u || sc.M == 128u) && sp.bits == 8u && sp.group_size == 64u);
                const bool huge_q4 = (sc.M == 64u && sp.bits == 4u && sp.group_size == 64u);
                const DynHostMat W = make_dyn_mat(0u, sc.N, sc.K, sp, 10000ull + si * 97ull + sc.M, tiny_q8, huge_q4);
                const GpuMatBufs gw = upload_mat(dev, W, sc.pad);
                id m4_pso = exec_m4.pso_m4_tiled(gw.lin_ref.raw_aligned16(), sp.scheme_code());
                id m3_pso = exec_m3.pso_linear(gw.lin_ref, sc.add_res ? mi::LINT_RES : mi::LINT_ST);
                CHECK(m4_pso != nil && m4_pso != m3_pso,
                      "Missing or non-distinct M4 tiled PSO (%s %s)", sc.tag, sp.describe().c_str());

                if (sc.add_res) {
                    std::memcpy([bY3 contents], Y_init.data(), Y_init.size() * 4u);
                    std::memcpy([bY4 contents], Y_init.data(), Y_init.size() * 4u);
                } else {
                    std::fill_n(static_cast<float*>([bY3 contents]), Y_init.size(), std::numeric_limits<float>::quiet_NaN());
                    std::fill_n(static_cast<float*>([bY4 contents]), Y_init.size(), std::numeric_limits<float>::quiet_NaN());
                }

                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                exec_m3.encode_linear(enc, gw.lin_ref, bX, 0u, bY3, 0u, sc.M, sc.add_res);
                exec_m4.encode_linear(enc, gw.lin_ref, bX, 0u, bY4, 0u, sc.M, sc.add_res);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                      "Dense linear CB failed (%s %s)", sc.tag, sp.describe().c_str());

                const float* y3 = static_cast<const float*>([bY3 contents]);
                const float* y4 = static_cast<const float*>([bY4 contents]);
                double max_diff = 0.0, sq_e4 = 0.0, sq_ref = 0.0;
                for (uint32_t m = 0; m < sc.M; ++m) {
                    for (uint32_t n = 0; n < sc.N; ++n) {
                        double ref = sc.add_res ? static_cast<double>(Y_init[static_cast<size_t>(m) * sc.N + n]) : 0.0;
                        for (uint32_t k = 0; k < sc.K; ++k) {
                            ref += X_f64[static_cast<size_t>(m) * sc.K + k] * W.W_f64[static_cast<size_t>(n) * sc.K + k];
                        }
                        const size_t idx = static_cast<size_t>(m) * sc.N + n;
                        CHECK(std::isfinite(y3[idx]) && std::isfinite(y4[idx]),
                              "NaN/Inf in dense linear (%s %s at %zu)", sc.tag, sp.describe().c_str(), idx);
                        max_diff = std::max(max_diff, std::fabs(static_cast<double>(y4[idx]) - static_cast<double>(y3[idx])));
                        const double d4 = static_cast<double>(y4[idx]) - ref;
                        sq_e4 += d4 * d4;
                        sq_ref += ref * ref;
                    }
                }
                const double rel_rmse = std::sqrt(sq_e4 / std::max(sq_ref, 1e-18));
                worst_m4_vs_m3 = std::max(worst_m4_vs_m3, max_diff);
                if (!huge_q4) {
                    worst_normal_m4_vs_m3 = std::max(worst_normal_m4_vs_m3, max_diff);
                    shape_worst_normal = std::max(shape_worst_normal, max_diff);
                }
                worst_m4_vs_cpu = std::max(worst_m4_vs_cpu, rel_rmse);
                ++cases_checked;

                // Huge-scale Q4 has large magnitude (~100s), so check relative tolerance alongside abs tolerance.
                const double abs_lim = huge_q4 ? 0.5 : 5e-3;
                CHECK(max_diff <= abs_lim && rel_rmse < 2e-3,
                      "Dense linear parity failure (%s %s): max_abs_m4_vs_m3=%.3e rel_rmse_cpu=%.3e",
                      sc.tag, sp.describe().c_str(), max_diff, rel_rmse);
                if (sc.M == 64u) {
                    std::printf("    %-8s (%s): max_abs(M4 vs M3)=%.3e  relRMSE(M4 vs FP64)=%.3e%s\n",
                                sp.describe().c_str(), sc.tag, max_diff, rel_rmse,
                                huge_q4 ? " [huge_sc=80]" : (tiny_q8 ? " [tiny_sc=2e-5]" : ""));
                }
            }
        }
        if (sc.M != 64u) {
            std::printf("    [all 17 schemes] (%s): worst max_abs(M4 vs M3)=%.3e\n", sc.tag, shape_worst_normal);
        }
    }
    std::printf("  Dense Linear OK: %u scheme x shape cases checked (worst normal max_abs=%.3e, huge_sc80 max_abs=%.3e, worst relRMSE=%.3e)\n",
                cases_checked, worst_normal_m4_vs_m3, worst_m4_vs_m3, worst_m4_vs_cpu);
    return true;
}

// ============================================================================
// Suite 2: Fused SwiGLU Prefill (LinearExec::encode_swiglu) M4 NAX vs Metal 3.0 & CPU
// ============================================================================
bool test_swiglu_nax(mi::MetalContext& ctx) {
    std::printf("\n[2/4] Fused SwiGLU Prefill (LinearExec::encode_swiglu): M4 NAX vs Metal 3.0\n");
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();

    constexpr uint32_t M = 64u, N = 128u, K = 128u;
    const std::vector<std::pair<uint32_t, uint32_t>> sw_shapes = {{N, K}};

    mi::blocks::LinearExec exec_m3, exec_m4;
    {
        ScopedM4Env env(false);
        mi::blocks::LinearExecConfig cfg;
        cfg.cache_tag = "test_m4_sw_m3";
        cfg.enable_metal4_nax = false;
        exec_m3.init(ctx, {}, sw_shapes, cfg);
    }
    {
        ScopedM4Env env(true);
        mi::blocks::LinearExecConfig cfg;
        cfg.cache_tag = "test_m4_sw_m4";
        cfg.enable_metal4_nax = true;
        exec_m4.init(ctx, {}, sw_shapes, cfg);
        CHECK(exec_m4.metal4_nax_active(), "Metal 4.0 NAX failed to activate for SwiGLU");
    }

    struct SwCase { mi::QuantSpec sg, su; size_t pad; const char* label; };
    std::vector<SwCase> cases;
    for (const auto& sp : all_test_specs()) {
        cases.push_back({sp, sp, 0u, nullptr});
    }
    cases.push_back({mi::QuantSpec{4, 64, 0}, mi::QuantSpec{5, 64, 0}, 0u, "mixed_q4g64_q5g64"});
    cases.push_back({mi::QuantSpec{3, 64, 0}, mi::QuantSpec{6, 64, 0}, 0u, "mixed_q3g64_q6g64"});
    cases.push_back({mi::QuantSpec{8, 128, 0}, mi::QuantSpec{4, 32, 0}, 0u, "mixed_q8g128_q4g32"});
    cases.push_back({mi::QuantSpec{8, 64, 0}, mi::QuantSpec{8, 64, 0}, 4u, "unaligned_q8g64"});

    std::mt19937_64 rng(500200ull);
    std::uniform_real_distribution<float> xdist(-0.4f, 0.4f);
    std::vector<uint16_t> X_h(static_cast<size_t>(M) * K);
    std::vector<double>   X_f64(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < X_h.size(); ++i) {
        X_h[i] = f32_to_f16(xdist(rng));
        X_f64[i] = static_cast<double>(f16_to_f32(X_h[i]));
    }

    double worst_m4_vs_m3 = 0.0, worst_rel = 0.0;
    @autoreleasepool {
        id<MTLBuffer> bX  = [dev newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY3 = [dev newBufferWithLength:static_cast<size_t>(M) * N * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY4 = [dev newBufferWithLength:static_cast<size_t>(M) * N * 2u options:MTLResourceStorageModeShared];

        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& c = cases[ci];
            const std::string tag = c.label ? std::string(c.label) : c.sg.describe();
            const DynHostMat Wg = make_dyn_mat(0u, N, K, c.sg, 20000ull + ci * 31u);
            const DynHostMat Wu = make_dyn_mat(0u, N, K, c.su, 30000ull + ci * 37u);
            const GpuMatBufs gg = upload_mat(dev, Wg, c.pad);
            const GpuMatBufs gu = upload_mat(dev, Wu, c.pad);
            const bool sw_a16 = gg.lin_ref.raw_aligned16() && gu.lin_ref.raw_aligned16();
            id m4_sw = exec_m4.pso_m4_swiglu(sw_a16, c.sg.scheme_code(), c.su.scheme_code());
            id m3_sw = exec_m3.pso_swiglu(N, K, sw_a16 ? mi::SWT_A16 : mi::SWT_U);
            CHECK(m4_sw != nil && m4_sw != m3_sw,
                  "Missing or non-distinct M4 SwiGLU PSO (%s)", tag.c_str());

            std::fill_n(static_cast<uint16_t*>([bY3 contents]), static_cast<size_t>(M) * N, static_cast<uint16_t>(0x7E00u));
            std::fill_n(static_cast<uint16_t*>([bY4 contents]), static_cast<size_t>(M) * N, static_cast<uint16_t>(0x7E00u));

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            exec_m3.encode_swiglu(enc, gg.lin_ref, gu.lin_ref, bX, 0u, bY3, M);
            exec_m4.encode_swiglu(enc, gg.lin_ref, gu.lin_ref, bX, 0u, bY4, M);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                  "SwiGLU CB failed (%s)", tag.c_str());

            const uint16_t* y3 = static_cast<const uint16_t*>([bY3 contents]);
            const uint16_t* y4 = static_cast<const uint16_t*>([bY4 contents]);
            double max_diff = 0.0, sq_e4 = 0.0, sq_ref = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        const double xv = X_f64[static_cast<size_t>(m) * K + k];
                        ag += xv * Wg.W_f64[static_cast<size_t>(n) * K + k];
                        au += xv * Wu.W_f64[static_cast<size_t>(n) * K + k];
                    }
                    const double ref = silu_f64(ag) * au;
                    const size_t idx = static_cast<size_t>(m) * N + n;
                    const float v3 = f16_to_f32(y3[idx]);
                    const float v4 = f16_to_f32(y4[idx]);
                    CHECK(std::isfinite(v3) && std::isfinite(v4), "NaN/Inf in SwiGLU (%s)", tag.c_str());
                    max_diff = std::max(max_diff, std::fabs(static_cast<double>(v4) - static_cast<double>(v3)));
                    const double d4 = static_cast<double>(v4) - ref;
                    sq_e4 += d4 * d4;
                    sq_ref += ref * ref;
                }
            }
            const double rel_rmse = std::sqrt(sq_e4 / std::max(sq_ref, 1e-18));
            worst_m4_vs_m3 = std::max(worst_m4_vs_m3, max_diff);
            worst_rel = std::max(worst_rel, rel_rmse);
            CHECK(max_diff <= 2e-2 && rel_rmse < 3e-3,
                  "SwiGLU parity failure (%s): max_abs_m4_vs_m3=%.3e rel_rmse=%.3e",
                  tag.c_str(), max_diff, rel_rmse);
            std::printf("    %-20s: max_abs(M4 vs M3)=%.3e  relRMSE(M4 vs FP64)=%.3e\n",
                        tag.c_str(), max_diff, rel_rmse);
        }
    }
    std::printf("  SwiGLU OK: %zu cases checked (worst max_abs=%.3e, worst relRMSE=%.3e)\n",
                cases.size(), worst_m4_vs_m3, worst_rel);
    return true;
}

// ============================================================================
// Suite 3: LM Head Tiled Argmax (qmm_dyn_tiled_lmhead_max_f16x_m4) across all schemes
// ============================================================================
bool test_lmhead_nax(mi::MetalContext& ctx) {
    std::printf("\n[3/4] LM Head Tiled Argmax (M4 NAX dynamic schemes): M4 NAX vs FP64 CPU\n");
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();

    mi::blocks::LinearExec exec_m4;
    {
        ScopedM4Env env(true);
        mi::blocks::LinearExecConfig cfg;
        cfg.cache_tag = "test_m4_lmh";
        cfg.enable_metal4_nax = true;
        cfg.want_m4_lmhead_base = true;
        cfg.want_m4_lmhead_a16  = true;
        cfg.m4_lmhead_qscheme   = mi::QuantSpec{8, 64, 0}.scheme_code(); // Q8_G64 (Unsloth lm_head)
        exec_m4.init(ctx, {}, {}, cfg);
        CHECK(exec_m4.metal4_nax_active(), "Metal 4.0 NAX failed to activate for LM head");
    }

    constexpr uint32_t M = 68u, N = 256u, K = 128u;
    const uint32_t n_tiles = ceil_div(N, 64u);
    std::mt19937_64 rng(600300ull);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::vector<uint16_t> X_h(static_cast<size_t>(M) * K);
    std::vector<double>   X_f64(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < X_h.size(); ++i) {
        X_h[i] = f32_to_f16(xdist(rng));
        X_f64[i] = static_cast<double>(f16_to_f32(X_h[i]));
    }

    double worst_abs = 0.0, worst_rel = 0.0;
    const auto specs = all_test_specs();
    @autoreleasepool {
        id<MTLBuffer> bX     = [dev newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bParts = [dev newBufferWithLength:static_cast<size_t>(M) * n_tiles * sizeof(mi::ArgmaxOut)
                                                options:MTLResourceStorageModeShared];

        for (size_t si = 0; si < specs.size(); ++si) {
            const auto& sp = specs[si];
            const size_t pad = (si % 3u == 1u) ? 4u : 0u;
            const DynHostMat W = make_dyn_mat(0u, N, K, sp, 40000ull + si * 43u);
            const GpuMatBufs gw = upload_mat(dev, W, pad);
            id pso = exec_m4.pso_m4_lmhead(gw.lin_ref.raw_aligned16(), sp.scheme_code());
            CHECK(pso != nil, "Missing M4 lmhead PSO for %s", sp.describe().c_str());

            std::memset([bParts contents], 0xFF, static_cast<size_t>(M) * n_tiles * sizeof(mi::ArgmaxOut));
            const mi::QmmParams qp{M, N, K, 0u};
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {gw.lin_ref.w, gw.lin_ref.s, gw.lin_ref.b, bX, bParts});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tiles, ceil_div(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                  "LM head CB failed (%s)", sp.describe().c_str());

            const mi::ArgmaxOut* parts = static_cast<const mi::ArgmaxOut*>([bParts contents]);
            double max_abs = 0.0, sq_e = 0.0, sq_r = 0.0;
            uint32_t idx_ok = 0u;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t nt = 0; nt < n_tiles; ++nt) {
                    uint32_t ref_i = nt * 64u;
                    double ref_v = -1e300;
                    for (uint32_t n = nt * 64u; n < std::min<uint32_t>(N, (nt + 1u) * 64u); ++n) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            acc += X_f64[static_cast<size_t>(m) * K + k] * W.W_f64[static_cast<size_t>(n) * K + k];
                        }
                        if (acc > ref_v) { ref_v = acc; ref_i = n; }
                    }
                    const mi::ArgmaxOut got = parts[static_cast<size_t>(m) * n_tiles + nt];
                    CHECK(std::isfinite(got.val), "LM head NaN/Inf (%s)", sp.describe().c_str());
                    const double d = static_cast<double>(got.val) - ref_v;
                    max_abs = std::max(max_abs, std::fabs(d));
                    sq_e += d * d;
                    sq_r += ref_v * ref_v;
                    if (got.idx == ref_i) ++idx_ok;
                }
            }
            const double rel = std::sqrt(sq_e / std::max(sq_r, 1e-18));
            worst_abs = std::max(worst_abs, max_abs);
            worst_rel = std::max(worst_rel, rel);
            CHECK(idx_ok == M * n_tiles && rel < 2e-3,
                  "LM head mismatch (%s): idx %u/%u max_abs=%.3e rel=%.3e",
                  sp.describe().c_str(), idx_ok, M * n_tiles, max_abs, rel);
        }
    }
    std::printf("  LM Head Argmax OK: %zu schemes checked (100%% argmax match, worst max_abs=%.3e, worst relRMSE=%.3e)\n",
                specs.size(), worst_abs, worst_rel);
    return true;
}

// ============================================================================
// Suite 4: Routed + Shared MoE Prefill (Direct m4_moe_{gut,dnt}{32,64} + End-to-End q4m::Moe)
// ============================================================================
bool test_moe_direct_all_schemes(mi::MetalContext& ctx) {
    std::printf("\n[4a/4] Direct Routed/Shared MoE NAX Kernels (m4_moe_{gut,dnt}{32,64}) across all 17 schemes\n");
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();

    ScopedM4Env env(true);
    id<MTLLibrary> m4_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_metal4_library(dev, "m4_matmul_m40.metallib");
    CHECK(m4_lib != nil, "Failed to load embedded m4_matmul_m40.metallib");

    // Tiny synthetic MoE geometry: E=4, K_top=2, D=128, I=128, M=64 (< 300 KB total VRAM!).
    constexpr uint32_t E = 4u, KT = 2u, D = 128u, I = 128u, M = 64u;
    constexpr uint32_t S_tot = M * KT;        // 128 routed slots
    constexpr uint32_t SLOTS = M * (KT + 1u); // 192 total slots (128 routed + 64 shared)

    // Deterministic sorted slot permutation:
    //   e=0: 47 rows at p0=0..46
    //   e=1: 64 rows at p0=47..110 (full 64-row item!)
    //   e=2: 17 rows at p0=111..127 (small 32-row item!)
    //   e=3: 0 rows
    //   shared (e=4): 64 rows at p0=128..191
    std::vector<uint32_t> sorted(SLOTS);
    for (uint32_t i = 0; i < S_tot; ++i) sorted[i] = (i * 37u + 11u) % S_tot; // bijective since gcd(37, 128)=1
    for (uint32_t i = 0; i < M; ++i) sorted[S_tot + i] = S_tot + i;

    // 64-row items (for gut64 / dnt64): 47-row routed, 64-row routed, 64-row shared
    struct Uint4Host { uint32_t x, y, z, w; };
    const std::vector<Uint4Host> items64 = {
        {0u, 0u,   47u, 0u},
        {1u, 47u,  64u, 0u},
        {E,  128u, 64u, 0u},
    };
    const uint32_t nit64 = static_cast<uint32_t>(items64.size());
    // 32-row items (for gut32 / dnt32): 17-row routed, 32-row routed (split from e=0), 32-row shared
    const std::vector<Uint4Host> items32 = {
        {2u, 111u, 17u, 0u},
        {0u, 0u,   32u, 0u},
        {E,  128u, 32u, 0u},
    };
    const uint32_t nit32 = static_cast<uint32_t>(items32.size());

    std::mt19937_64 rng(700400ull);
    std::uniform_real_distribution<float> xdist(-0.4f, 0.4f);
    std::vector<uint16_t> X_h(static_cast<size_t>(M) * D);
    std::vector<double>   X_f64(static_cast<size_t>(M) * D);
    for (size_t i = 0; i < X_h.size(); ++i) {
        X_h[i] = f32_to_f16(xdist(rng));
        X_f64[i] = static_cast<double>(f16_to_f32(X_h[i]));
    }

    const auto specs = all_test_specs();
    double worst_rel64 = 0.0, worst_rel32 = 0.0;

    @autoreleasepool {
        id<MTLBuffer> bX      = [dev newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSorted = [dev newBufferWithBytes:sorted.data() length:sorted.size() * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIt64   = [dev newBufferWithBytes:items64.data() length:items64.size() * 16u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNit64  = [dev newBufferWithBytes:&nit64 length:16u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIt32   = [dev newBufferWithBytes:items32.data() length:items32.size() * 16u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNit32  = [dev newBufferWithBytes:&nit32 length:16u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMid64  = [dev newBufferWithLength:static_cast<size_t>(SLOTS) * I * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSo64   = [dev newBufferWithLength:static_cast<size_t>(SLOTS) * D * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMid32  = [dev newBufferWithLength:static_cast<size_t>(SLOTS) * I * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSo32   = [dev newBufferWithLength:static_cast<size_t>(SLOTS) * D * 2u options:MTLResourceStorageModeShared];

        for (size_t si = 0; si < specs.size(); ++si) {
            const auto& sp = specs[si];
            const size_t pad = (si % 2u == 1u) ? 4u : 0u;
            const bool a16 = (pad == 0u) && ((sp.row_bytes(D) & 15u) == 0u) && ((sp.row_bytes(I) & 15u) == 0u);
            const uint32_t sc = sp.scheme_code();
            const uint32_t qs_gu = mi::qscheme::qscheme_pack(sc, sc, sc, sc);
            const uint32_t qs_dn = mi::qscheme::qscheme_pack(sc, sc);

            const DynHostMat Wg  = make_dyn_mat(E,  I, D, sp, 50000ull + si * 11u);
            const DynHostMat Wu  = make_dyn_mat(E,  I, D, sp, 51000ull + si * 13u);
            const DynHostMat Wd  = make_dyn_mat(E,  D, I, sp, 52000ull + si * 17u);
            const DynHostMat Wsg = make_dyn_mat(0u, I, D, sp, 53000ull + si * 19u);
            const DynHostMat Wsu = make_dyn_mat(0u, I, D, sp, 54000ull + si * 23u);
            const DynHostMat Wsd = make_dyn_mat(0u, D, I, sp, 55000ull + si * 29u);
            const GpuMatBufs gg = upload_mat(dev, Wg, pad), gu = upload_mat(dev, Wu, pad), gd = upload_mat(dev, Wd, pad);
            const GpuMatBufs gsg = upload_mat(dev, Wsg, pad), gsu = upload_mat(dev, Wsu, pad), gsd = upload_mat(dev, Wsd, pad);

            auto mk_pso = [&](const char* fn, uint32_t qs, uint32_t imm) -> id<MTLComputePipelineState> {
                std::vector<std::pair<uint32_t, uint32_t>> u32c = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_NUM_EXPERTS, E}, {mi::fc::FC_TOP_K, KT}, {mi::fc::FC_DIM_INTER, I}
                };
                if (qs != 0u) u32c.emplace_back(mi::fc::FC_QUANT_SCHEME, qs);
                return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_m4_moe_dir", m4_lib, fn, u32c, {{mi::fc::FC_ALIGNED16, a16}},
                    mi::PipelineHints::immutable_buffers(imm, true));
            };

            id<MTLComputePipelineState> p_gut64 = mk_pso("m4_moe_gut64", qs_gu, 0x0FFFu);
            id<MTLComputePipelineState> p_dnt64 = mk_pso("m4_moe_dnt64", qs_dn, 0x003Fu);
            id<MTLComputePipelineState> p_gut32 = mk_pso("m4_moe_gut32", qs_gu, 0x0FFFu);
            id<MTLComputePipelineState> p_dnt32 = mk_pso("m4_moe_dnt32", qs_dn, 0x003Fu);
            CHECK(p_gut64.maxTotalThreadsPerThreadgroup >= 128u && p_dnt64.maxTotalThreadsPerThreadgroup >= 128u &&
                  p_gut32.maxTotalThreadsPerThreadgroup >= 128u && p_dnt32.maxTotalThreadsPerThreadgroup >= 128u,
                  "m4_moe PSO maxTotalThreads < 128 (%s)", sp.describe().c_str());

            std::memset([bMid64 contents], 0, static_cast<size_t>(SLOTS) * I * 2u);
            std::memset([bSo64 contents],  0, static_cast<size_t>(SLOTS) * D * 2u);
            std::memset([bMid32 contents], 0, static_cast<size_t>(SLOTS) * I * 2u);
            std::memset([bSo32 contents],  0, static_cast<size_t>(SLOTS) * D * 2u);

            const uint32_t rt_M = M;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 64-row path
            [enc setComputePipelineState:p_gut64];
            bind_buffers(enc, {gg.q4w.w, gg.q4w.s, gg.q4w.b, gu.q4w.w, gu.q4w.s, gu.q4w.b,
                                   gsg.q4w.w, gsg.q4w.s, gsg.q4w.b, gsu.q4w.w, gsu.q4w.s, gsu.q4w.b,
                                   bX, bSorted, bIt64, bNit64, bMid64});
            [enc setBytes:&rt_M length:4 atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(I / 32u, nit64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_dnt64];
            bind_buffers(enc, {gd.q4w.w, gd.q4w.s, gd.q4w.b, gsd.q4w.w, gsd.q4w.s, gsd.q4w.b,
                                   bMid64, bSorted, bIt64, bNit64, bSo64});
            [enc setBytes:&rt_M length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64u, nit64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // 32-row path
            [enc setComputePipelineState:p_gut32];
            bind_buffers(enc, {gg.q4w.w, gg.q4w.s, gg.q4w.b, gu.q4w.w, gu.q4w.s, gu.q4w.b,
                                   gsg.q4w.w, gsg.q4w.s, gsg.q4w.b, gsu.q4w.w, gsu.q4w.s, gsu.q4w.b,
                                   bX, bSorted, bIt32, bNit32, bMid32});
            [enc setBytes:&rt_M length:4 atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(I / 64u, nit32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_dnt32];
            bind_buffers(enc, {gd.q4w.w, gd.q4w.s, gd.q4w.b, gsd.q4w.w, gsd.q4w.s, gsd.q4w.b,
                                   bMid32, bSorted, bIt32, bNit32, bSo32});
            [enc setBytes:&rt_M length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(D / 128u, nit32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                  "Direct m4_moe CB failed (%s)", sp.describe().c_str());

            auto verify_items = [&](const std::vector<Uint4Host>& its, const uint16_t* got_so, double& out_rel) -> bool {
                double sq_e = 0.0, sq_r = 0.0;
                for (const auto& it : its) {
                    const uint32_t e = it.x, p0 = it.y, cnt = it.z;
                    const bool sh = (e >= E);
                    const double* wg_p = sh ? Wsg.W_f64.data() : (Wg.W_f64.data() + static_cast<size_t>(e) * I * D);
                    const double* wu_p = sh ? Wsu.W_f64.data() : (Wu.W_f64.data() + static_cast<size_t>(e) * I * D);
                    const double* wd_p = sh ? Wsd.W_f64.data() : (Wd.W_f64.data() + static_cast<size_t>(e) * D * I);
                    for (uint32_t r = 0; r < cnt; ++r) {
                        const uint32_t sl = sh ? (p0 + r) : sorted[p0 + r];
                        const uint32_t tok = (sl < S_tot) ? (sl / KT) : (sl - S_tot);
                        std::vector<double> mid_ref(I, 0.0);
                        for (uint32_t i = 0; i < I; ++i) {
                            double ag = 0.0, au = 0.0;
                            for (uint32_t k = 0; k < D; ++k) {
                                const double xv = X_f64[static_cast<size_t>(tok) * D + k];
                                ag += xv * wg_p[static_cast<size_t>(i) * D + k];
                                au += xv * wu_p[static_cast<size_t>(i) * D + k];
                            }
                            mid_ref[i] = static_cast<double>(clamp_f16_f32(static_cast<float>(silu_f64(ag) * au)));
                        }
                        for (uint32_t d = 0; d < D; ++d) {
                            double ref = 0.0;
                            for (uint32_t i = 0; i < I; ++i) ref += mid_ref[i] * wd_p[static_cast<size_t>(d) * I + i];
                            const float got = f16_to_f32(got_so[static_cast<size_t>(sl) * D + d]);
                            CHECK(std::isfinite(got), "Direct m4_moe NaN/Inf");
                            const double diff = static_cast<double>(got) - ref;
                            sq_e += diff * diff;
                            sq_r += ref * ref;
                        }
                    }
                }
                out_rel = std::sqrt(sq_e / std::max(sq_r, 1e-18));
                return true;
            };

            double rel64 = 0.0, rel32 = 0.0;
            CHECK(verify_items(items64, static_cast<const uint16_t*>([bSo64 contents]), rel64), "verify64 failed");
            CHECK(verify_items(items32, static_cast<const uint16_t*>([bSo32 contents]), rel32), "verify32 failed");
            worst_rel64 = std::max(worst_rel64, rel64);
            worst_rel32 = std::max(worst_rel32, rel32);
            CHECK(rel64 < 3e-3 && rel32 < 3e-3,
                  "Direct m4_moe parity failure (%s): rel64=%.3e rel32=%.3e",
                  sp.describe().c_str(), rel64, rel32);
        }
    }
    std::printf("  Direct MoE NAX OK: %zu schemes checked (worst relRMSE 64-row=%.3e, 32-row=%.3e)\n",
                specs.size(), worst_rel64, worst_rel32);
    return true;
}

bool test_moe_end_to_end_nax(mi::MetalContext& ctx) {
    std::printf("\n[4b/4] End-to-End q4m::Moe Prefill (M4 NAX vs Metal 3.0) across Qwen4 checkpoint profiles\n");
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();

    // Smallest valid offline-TFC MoE shape: D=1024, E=64, K=4, I=SI=128, max_rows=128 (~6-15 MB VRAM).
    q4m::Dims dims;
    dims.D = 1024u;
    dims.HC = 4u;
    dims.R = 128u;
    dims.E = 64u;
    dims.K = 4u;
    dims.I = 128u;
    dims.SI = 128u;
    dims.max_rows = 128u;

    q4m::Moe moe_m3, moe_m4;
    {
        ScopedM4Env env(false);
        moe_m3.init(dev, dims);
        CHECK(!moe_m3.metal4_nax_active(), "Metal 3.0 Moe unexpectedly activated NAX");
    }
    {
        ScopedM4Env env(true);
        moe_m4.init(dev, dims);
        CHECK(moe_m4.metal4_nax_active(), "Metal 4.0 NAX failed to activate in q4m::Moe");
    }

    struct MoeProfile {
        const char* name;
        mi::QuantSpec gate, up, down, sh_gate, sh_up, sh_down, sh_router;
        size_t pad;
    };
    const MoeProfile profiles[] = {
        {"uniform_q4_g64",
         {4,64,0}, {4,64,0}, {4,64,0}, {4,64,0}, {4,64,0}, {4,64,0}, {4,64,0}, 0u},
        {"unsloth_q4gu_q5dn_q8sh",
         {4,64,0}, {4,64,0}, {5,64,0}, {8,64,0}, {8,64,0}, {8,64,0}, {8,64,0}, 0u},
        {"oQ4e_q4gu_q4dn_q8g128sh",
         {4,64,0}, {4,64,0}, {4,64,0}, {8,128,0}, {8,128,0}, {8,128,0}, {8,64,0}, 0u},
        {"oQ3e_q3gu_q5dn_q6sh_q4g32sdn",
         {3,64,0}, {3,64,0}, {5,64,0}, {6,64,0}, {6,64,0}, {4,32,0}, {8,64,0}, 0u},
        {"mixed_unaligned_q6g32_q8g32_q3g128",
         {6,32,0}, {8,32,0}, {3,128,0}, {5,32,0}, {6,128,0}, {8,32,0}, {4,32,0}, 4u},
    };

    std::mt19937_64 rng(800500ull);
    std::uniform_real_distribution<float> xdist(-0.35f, 0.35f);
    std::vector<uint16_t> X_h(static_cast<size_t>(dims.max_rows) * dims.D);
    for (uint16_t& v : X_h) v = f32_to_f16(xdist(rng));

    // BF16 router [E, D]
    std::vector<uint16_t> router_bf16(static_cast<size_t>(dims.E) * dims.D);
    for (uint16_t& v : router_bf16) v = f32_to_bf16(0.25f * xdist(rng));

    double worst_max_abs = 0.0;
    uint32_t runs_checked = 0u;

    for (size_t pi = 0; pi < sizeof(profiles) / sizeof(profiles[0]); ++pi) {
        const auto& pr = profiles[pi];
        @autoreleasepool {
            id<MTLBuffer> bX      = [dev newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bRouter = [dev newBufferWithBytes:router_bf16.data() length:router_bf16.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY3     = [dev newBufferWithLength:static_cast<size_t>(dims.max_rows) * dims.D * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY4     = [dev newBufferWithLength:static_cast<size_t>(dims.max_rows) * dims.D * 4u options:MTLResourceStorageModeShared];

            const DynHostMat Wg   = make_dyn_mat(dims.E, dims.I,  dims.D, pr.gate,      60000ull + pi * 101u);
            const DynHostMat Wu   = make_dyn_mat(dims.E, dims.I,  dims.D, pr.up,        61000ull + pi * 103u);
            const DynHostMat Wd   = make_dyn_mat(dims.E, dims.D,  dims.I, pr.down,      62000ull + pi * 107u);
            const DynHostMat Wsg  = make_dyn_mat(0u,     dims.SI, dims.D, pr.sh_gate,   63000ull + pi * 109u);
            const DynHostMat Wsu  = make_dyn_mat(0u,     dims.SI, dims.D, pr.sh_up,     64000ull + pi * 113u);
            const DynHostMat Wsd  = make_dyn_mat(0u,     dims.D,  dims.SI, pr.sh_down,  65000ull + pi * 127u);
            const DynHostMat Wsr  = make_dyn_mat(0u,     1u,      dims.D, pr.sh_router, 66000ull + pi * 131u);

            const GpuMatBufs gg = upload_mat(dev, Wg, pr.pad), gu = upload_mat(dev, Wu, pr.pad), gd = upload_mat(dev, Wd, pr.pad);
            const GpuMatBufs gsg = upload_mat(dev, Wsg, pr.pad), gsu = upload_mat(dev, Wsu, pr.pad), gsd = upload_mat(dev, Wsd, pr.pad);
            const GpuMatBufs gsr = upload_mat(dev, Wsr, pr.pad);

            q4m::MoeWeights mw{};
            mw.router.buffer = bRouter;
            mw.router.offset = 0u;
            mw.router.nbytes = router_bf16.size() * 2u;
            mw.router.dtype  = mi::DType::BF16;
            mw.router.shape  = {dims.E, dims.D};
            mw.gate      = gg.q4w;
            mw.up        = gu.q4w;
            mw.down      = gd.q4w;
            mw.sh_gate   = gsg.q4w;
            mw.sh_up     = gsu.q4w;
            mw.sh_down   = gsd.q4w;
            mw.sh_router = gsr.q4w;

            // Test M=100 (path=2: 32-row tiled NAX) and M=128 (path=4: 64-row + 32-row tiled NAX) + encode_routed(128).
            for (const uint32_t M : {100u, 128u}) {
                std::fill_n(static_cast<float*>([bY3 contents]), static_cast<size_t>(M) * dims.D, std::numeric_limits<float>::quiet_NaN());
                std::fill_n(static_cast<float*>([bY4 contents]), static_cast<size_t>(M) * dims.D, std::numeric_limits<float>::quiet_NaN());

                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m3.encode(enc, mw, bX, bY3, M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                moe_m4.encode(enc, mw, bX, bY4, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                      "q4m::Moe encode CB failed (%s M=%u)", pr.name, M);

                const float* y3 = static_cast<const float*>([bY3 contents]);
                const float* y4 = static_cast<const float*>([bY4 contents]);
                double max_abs = 0.0, sq_d = 0.0, sq_r = 0.0;
                for (size_t i = 0; i < static_cast<size_t>(M) * dims.D; ++i) {
                    CHECK(std::isfinite(y3[i]) && std::isfinite(y4[i]),
                          "NaN/Inf in q4m::Moe (%s M=%u at %zu)", pr.name, M, i);
                    const double d = static_cast<double>(y4[i]) - static_cast<double>(y3[i]);
                    max_abs = std::max(max_abs, std::fabs(d));
                    sq_d += d * d;
                    sq_r += static_cast<double>(y3[i]) * static_cast<double>(y3[i]);
                }
                const double rel_diff = std::sqrt(sq_d / std::max(sq_r, 1e-18));
                worst_max_abs = std::max(worst_max_abs, max_abs);
                ++runs_checked;
                CHECK(max_abs < 2e-2 && rel_diff < 2e-3,
                      "q4m::Moe parity failure (%s M=%u): max_abs=%.3e rel_diff=%.3e",
                      pr.name, M, max_abs, rel_diff);
                std::printf("    %-34s M=%3u (%s): max_abs(M4 vs M3)=%.3e  relL2=%.3e\n",
                            pr.name, M, (M < 128u ? "path2-32" : "path4-64+32"), max_abs, rel_diff);
            }

            // Also verify encode_routed + encode_reduce at M=128 (zeroing the external shared slot in both).
            {
                constexpr uint32_t M = 128u;
                const size_t sh_bytes = static_cast<size_t>(M) * dims.D * 2u;
                std::memset(static_cast<uint8_t*>([(id<MTLBuffer>)moe_m3.shared_slot_buf() contents]) + moe_m3.shared_slot_offset(M), 0, sh_bytes);
                std::memset(static_cast<uint8_t*>([(id<MTLBuffer>)moe_m4.shared_slot_buf() contents]) + moe_m4.shared_slot_offset(M), 0, sh_bytes);
                std::fill_n(static_cast<float*>([bY3 contents]), static_cast<size_t>(M) * dims.D, std::numeric_limits<float>::quiet_NaN());
                std::fill_n(static_cast<float*>([bY4 contents]), static_cast<size_t>(M) * dims.D, std::numeric_limits<float>::quiet_NaN());

                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m3.encode_routed(enc, mw, bX, M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                moe_m3.encode_reduce(enc, bY3, M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                moe_m4.encode_routed(enc, mw, bX, M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                moe_m4.encode_reduce(enc, bY4, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                      "q4m::Moe encode_routed CB failed (%s)", pr.name);

                const float* y3 = static_cast<const float*>([bY3 contents]);
                const float* y4 = static_cast<const float*>([bY4 contents]);
                double max_abs = 0.0;
                for (size_t i = 0; i < static_cast<size_t>(M) * dims.D; ++i) {
                    CHECK(std::isfinite(y3[i]) && std::isfinite(y4[i]), "NaN/Inf in encode_routed (%s)", pr.name);
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(y4[i]) - static_cast<double>(y3[i])));
                }
                worst_max_abs = std::max(worst_max_abs, max_abs);
                ++runs_checked;
                CHECK(max_abs < 2e-2, "q4m::Moe encode_routed mismatch (%s): max_abs=%.3e", pr.name, max_abs);
            }
        }
    }
    std::printf("  End-to-End MoE NAX OK: %u runs checked (worst max_abs=%.3e)\n", runs_checked, worst_max_abs);
    return true;
}

} // namespace

int main() {
    @autoreleasepool {
        mi::MetalContext ctx;
        std::printf("test_m4_dynamic_nax: GPU=%s supports_metal4=%d supports_apple10=%d\n",
                    ctx.device_name().c_str(), ctx.supports_metal4() ? 1 : 0, ctx.supports_apple10() ? 1 : 0);
        if (!ctx.supports_metal4()) {
            std::printf("test_m4_dynamic_nax: skipped (requires macOS 26+ Apple9/Apple10 Metal 4.0)\n");
            return 0;
        }
        bool has_emb_m4 = false;
        size_t emb_m4_bytes = 0u;
        for (const auto* it = mi::embedded_metallibs_begin(); it != mi::embedded_metallibs_end(); ++it) {
            if (it->name != nullptr && std::strcmp(it->name, "m4_matmul_m40.metallib") == 0) {
                has_emb_m4 = true;
                emb_m4_bytes = it->size;
                break;
            }
        }
        const size_t total_emb = mi::total_embedded_metallib_bytes();
        std::printf("test_m4_dynamic_nax: embedded m4_matmul_m40.metallib=%s (%zu bytes, total_emb=%zu)\n",
                    has_emb_m4 ? "YES" : "NO", emb_m4_bytes, total_emb);
        if (total_emb > 0u && !has_emb_m4) {
            std::fprintf(stderr, "FAIL: offline metallibs are embedded, but m4_matmul_m40.metallib is missing\n");
            return 1;
        }
        bool ok = true;
        ok = test_dense_linear_nax(ctx)       && ok;
        ok = test_swiglu_nax(ctx)             && ok;
        ok = test_lmhead_nax(ctx)             && ok;
        ok = test_moe_direct_all_schemes(ctx) && ok;
        ok = test_moe_end_to_end_nax(ctx)     && ok;
        if (!ok || g_fail > 0) {
            std::fprintf(stderr, "test_m4_dynamic_nax: FAILED (%d failures)\n", g_fail);
            return 1;
        }
        std::printf("\ntest_m4_dynamic_nax: ALL PASSED (0 failures)\n");
        return 0;
    }
}
