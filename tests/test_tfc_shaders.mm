// Offline TFC shader suite verification:
//  1. Pure-C++20 shape predicates & FC argument builders (mi::linear_roles.hpp).
//  2. Load EVERY embedded precompiled .metallib archive with zero runtime Metal source compilation.
//  3. Specialize all 12 SwiGLU roles, all 22 Linear roles, fused MLP reducers/norms, and utilities from tfc_linear_m30.metallib.
//  4. Verify AGX SRAM / threadgroup occupancy gates (e.g. tfc_q4d_gdn_core_m1 <= 2560 B vs m8).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "embedded_metallib.hpp"
#include "linear_roles.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"
#include "tile_cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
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

int g_fails = 0;

#define EXPECT(cond, msg, ...)                                                          \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                  \
        }                                                                               \
    } while (0)

}  // namespace

int main() {
    ScopedTestCacheDirs cache_guard("mometal_tfc_cache");
    @autoreleasepool {
        // 1. Pure shape constraint predicates.
        std::string why;
        EXPECT(mi::mlp_fused_supported(5120u, 17408u, &why), "27B MLP shape should be supported");
        EXPECT(!mi::mlp_fused_supported(256u, 1024u, &why) && !why.empty(), "small MLP shape should be rejected");
        EXPECT(!mi::mlp_fused_supported(5120u, 3072u, &why), "I < 6144 should be rejected");
        EXPECT(mi::swiglu_supported(17408u, 5120u), "27B SwiGLU shape should be supported");
        EXPECT(!mi::swiglu_supported(100u, 5120u, &why) && !why.empty(), "N %% 32 != 0 should be rejected");
        EXPECT(mi::linear_supported(5120u, 17408u), "27B linear shape should be supported");
        EXPECT(!mi::linear_supported(32u, 5120u, &why) && !why.empty(), "N %% 64 != 0 should be rejected");
        EXPECT(mi::linear_sk(6144u) == 2u && mi::linear_sk(12288u) == 4u, "linear_sk split threshold");

        mi::MetalContext ctx;
        id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
        id<MTLCommandQueue> shared_q = (id<MTLCommandQueue>)ctx.queue();
        EXPECT(dev != nil && shared_q != nil, "Metal device and queue required");
        if (dev == nil || shared_q == nil) return 2;

        // 2. Load EVERY offline precompiled embedded .metallib plus all 7 companion .metallibs.
        id<MTLLibrary> lin_lib = nil;
        id<MTLLibrary> q4dec_lib = nil;
        id<MTLLibrary> head_lib = nil;
        id<MTLLibrary> hc_lib = nil;
        id<MTLLibrary> moe_lib = nil;
        id<MTLLibrary> uattn_lib = nil;
        size_t embedded_count = 0;
        for (const mi::EmbeddedMetallib* it = mi::embedded_metallibs_begin();
             it != mi::embedded_metallibs_end(); ++it) {
            ++embedded_count;
            EXPECT(it->name != nullptr && it->data != nullptr && it->size > 0u,
                   "embedded metallib entry %zu must be valid", embedded_count);
            if (!it->name) continue;
            id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, it->name);
            EXPECT(lib != nil, "failed to load embedded metallib %s", it->name);
            const std::string name(it->name);
            if (name == "tfc_linear_m30.metallib") lin_lib = lib;
            if (name == "tfc_q4dec_m30.metallib") q4dec_lib = lib;
            if (name == "tfc_head_m30.metallib") head_lib = lib;
            if (name == "tfc_hc_ple_m30.metallib") hc_lib = lib;
            if (name == "tfc_moe_m30.metallib") moe_lib = lib;
            if (name == "unified_attn_m30.metallib") uattn_lib = lib;
        }
        EXPECT(embedded_count >= 16u, "expected >= 16 embedded metallibs, got %zu", embedded_count);
        const char* kCompanionMetallibs[] = {
            "universal_linear_m30.metallib",
            "universal_moe_m30.metallib",
            "block_gate2_m30.metallib",
            "ane_dyn_split_m30.metallib",
            "fast_lmhead_m30.metallib",
            "qtip_moe_m30.metallib",
            "smc_twist_m30.metallib",
        };
        for (const char* name : kCompanionMetallibs) {
            id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, name);
            EXPECT(lib != nil, "failed to load companion metallib %s", name);
        }

        // 3. Specialize every SwiGLU role, every Linear role, fused MLP helpers, and utilities.
        if (lin_lib != nil) {
            constexpr uint32_t H = 5120u, I = 17408u;
            for (int r = 0; r < mi::SW_COUNT; ++r) {
                const mi::TfcLinearArgs a = mi::swiglu_tfc_args(r, I, H);
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc", lin_lib, a.fn, a.u32, a.b);
                EXPECT(pso != nil, "failed SwiGLU PSO role=%d (%s)", r, a.fn);
            }
            for (bool a16 : {true, false}) {
                for (int r = 0; r < mi::LIN_COUNT; ++r) {
                    const mi::TfcLinearArgs a = mi::linear_tfc_args(r, H, I, a16);
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc", lin_lib, a.fn, a.u32, a.b);
                    EXPECT(pso != nil, "failed Linear PSO role=%d a16=%d (%s)", r, a16 ? 1 : 0, a.fn);
                }
            }
            auto check_fc = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u32s) {
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc", lin_lib, fn, u32s, {});
                EXPECT(pso != nil, "failed PSO %s", fn);
                return pso;
            };
            check_fc("tfc_lin_gemv1_argmax", {{mi::fc::FC_DIM_N, 248320u}, {mi::fc::FC_DIM_K, H}});
            check_fc("tfc_lin_reduce_add_sumsq", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, 4u}});
            id<MTLComputePipelineState> r1 = check_fc("tfc_lin_reduce1_norm", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, 2u}});
            EXPECT(r1 != nil && [r1 maxTotalThreadsPerThreadgroup] >= 1024u, "reduce1_norm requires >= 1024 TG threads");
            for (const char* fn : {"tfc_lin_rms_apply", "tfc_copy_f32", "tfc_proj_edit"}) {
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(
                    dev, "test_tfc", lin_lib, fn);
                EXPECT(pso != nil, "failed utility PSO %s", fn);
            }
        }

        // 4. Verify tfc_q4d_gdn_core_m1 keeps minimal TG SRAM (< 2.5 KiB) while m8 stays <= 20 KiB.
        if (q4dec_lib != nil) {
            const std::vector<std::pair<uint32_t, uint32_t>> gdn_u32 = {
                {mi::fc::FC_GDN_HK, 16u}, {mi::fc::FC_GDN_HV, 32u}, {mi::fc::FC_HEAD_DIM, 128u}
            };
            const std::vector<std::pair<uint32_t, bool>> gdn_b = {{mi::fc::FC_GATE_SIGMOID, false}};
            id<MTLComputePipelineState> m1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", q4dec_lib, "tfc_q4d_gdn_core_m1", gdn_u32, gdn_b);
            id<MTLComputePipelineState> m8 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", q4dec_lib, "tfc_q4d_gdn_core_m8", gdn_u32, gdn_b);
            EXPECT(m1 != nil && m8 != nil, "failed to specialize tfc_q4d_gdn_core_m1 / m8");
            if (m1 != nil && m8 != nil) {
                const NSUInteger tg1 = [m1 staticThreadgroupMemoryLength];
                const NSUInteger tg8 = [m8 staticThreadgroupMemoryLength];
                if (!mi::MetalContext::shader_validation_enabled()) {
                    EXPECT(tg1 <= 2560u, "tfc_q4d_gdn_core_m1 static TG memory %lu > 2560 B", (unsigned long)tg1);
                    EXPECT(tg8 > tg1 && tg8 <= 20480u, "tfc_q4d_gdn_core_m8 static TG memory %lu unexpected", (unsigned long)tg8);
                }
                EXPECT(m1.label != nil && std::strcmp([m1.label UTF8String], "tfc_q4d_gdn_core_m1") == 0,
                       "tfc_q4d_gdn_core_m1 pipeline label missing");
                std::printf("test_tfc_shaders: %zu embedded + 7 companion metallibs + 65 TFC linear/MLP PSOs OK (gdn_core_m1=%lu B, m8=%lu B)\n",
                            embedded_count, (unsigned long)tg1, (unsigned long)tg8);
            }
        }

        // 5. Verify reg4d NQ8 template split keeps per-PSO threadgroup SRAM minimal.
        if (uattn_lib != nil) {
            const std::vector<std::pair<uint32_t, uint32_t>> u_u32 = {
                {20u, 256u}, {21u, 6u}, {22u, 1u}
            };
            id<MTLComputePipelineState> r1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", uattn_lib, "mometal_unified_attn_p1_reg4d_nq1", u_u32, {});
            id<MTLComputePipelineState> r2 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", uattn_lib, "mometal_unified_attn_p1_reg4d_nq2", u_u32, {});
            id<MTLComputePipelineState> r3 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", uattn_lib, "mometal_unified_attn_p1_reg4d_nq3", u_u32, {});
            EXPECT(r1 != nil && r2 != nil && r3 != nil, "failed reg4d_nq{1,2,3} PSOs");
            if (r1 && r2 && r3) {
                const NSUInteger s1 = [r1 staticThreadgroupMemoryLength];
                const NSUInteger s2 = [r2 staticThreadgroupMemoryLength];
                const NSUInteger s3 = [r3 staticThreadgroupMemoryLength];
                if (!mi::MetalContext::shader_validation_enabled()) {
                    EXPECT(s1 <= 1536u && s2 > s1 && s2 <= 2816u && s3 > s2 && s3 <= 4096u,
                           "reg4d_nq SRAM scaling violated: nq1=%lu nq2=%lu nq3=%lu",
                           (unsigned long)s1, (unsigned long)s2, (unsigned long)s3);
                }
                std::printf("test_tfc_shaders: reg4d split SRAM OK (nq1=%lu B, nq2=%lu B, nq3=%lu B)\n",
                            (unsigned long)s1, (unsigned long)s2, (unsigned long)s3);
            }
        }

        // 6. Full GPU vs CPU numerical parity for Tile288 / Tile576 across M=1, M=5..7, M=13, M=21, M=73 and multi-row reduce1_norm.
        if (lin_lib != nil) {
            constexpr uint32_t N = 128u, K = 512u, G = K / 64u, KW = K / 8u;
            uint64_t rng = 0x123456789ABCDEF0ull;
            auto next_u32 = [&]() -> uint32_t {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                return static_cast<uint32_t>(rng);
            };
            auto bf16_from_f32 = [](float v) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &v, 4); return static_cast<uint16_t>(u >> 16);
            };
            auto f32_from_bf16 = [](uint16_t b) -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16; float v = 0; std::memcpy(&v, &u, 4); return v;
            };
            auto silu_f = [](float x) -> float { return x / (1.0f + std::exp(-x)); };

            std::vector<uint32_t> w0(N * KW), w1(N * KW);
            std::vector<uint16_t> s0(N * G), b0(N * G), s1(N * G), b1(N * G);
            for (auto& x : w0) x = next_u32();
            for (auto& x : w1) x = next_u32();
            for (size_t i = 0; i < N * G; ++i) {
                s0[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                b0[i] = bf16_from_f32(-0.2f + 0.4f * ((next_u32() & 255u) / 255.0f));
                s1[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                b1[i] = bf16_from_f32(-0.2f + 0.4f * ((next_u32() & 255u) / 255.0f));
            }
            const size_t t288_sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE288);
            const size_t t576_sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE576);
            id<MTLBuffer> buf_t288 = [dev newBufferWithLength:t288_sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_t576 = [dev newBufferWithLength:t576_sz options:MTLResourceStorageModeShared];
            mi::TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(w0.data()),
                                            reinterpret_cast<const uint8_t*>(s0.data()),
                                            reinterpret_cast<const uint8_t*>(b0.data()),
                                            N, K, reinterpret_cast<uint8_t*>([buf_t288 contents]));
            mi::TileQ4Cache::repack_tile576(reinterpret_cast<const uint8_t*>(w0.data()),
                                            reinterpret_cast<const uint8_t*>(s0.data()),
                                            reinterpret_cast<const uint8_t*>(b0.data()),
                                            reinterpret_cast<const uint8_t*>(w1.data()),
                                            reinterpret_cast<const uint8_t*>(s1.data()),
                                            reinterpret_cast<const uint8_t*>(b1.data()),
                                            N, K, reinterpret_cast<uint8_t*>([buf_t576 contents]));

            constexpr uint32_t MAX_M = 73u;
            id<MTLBuffer> buf_x  = [dev newBufferWithLength:MAX_M * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y  = [dev newBufferWithLength:MAX_M * N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_yh = [dev newBufferWithLength:MAX_M * N * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_p  = [dev newBufferWithLength:4u * MAX_M * N * 4u options:MTLResourceStorageModeShared];
            __fp16* xp = reinterpret_cast<__fp16*>([buf_x contents]);
            for (uint32_t i = 0; i < MAX_M * K; ++i) {
                xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
            }

            auto cpu_dot = [&](const std::vector<uint32_t>& w, const std::vector<uint16_t>& sc,
                               const std::vector<uint16_t>& bi, uint32_t m, uint32_t n) -> float {
                double acc = 0.0;
                for (uint32_t g = 0; g < G; ++g) {
                    const double s = f32_from_bf16(sc[n * G + g]);
                    const double b = f32_from_bf16(bi[n * G + g]);
                    for (uint32_t wi = 0; wi < 8u; ++wi) {
                        const uint32_t word = w[n * KW + g * 8u + wi];
                        for (uint32_t nib = 0; nib < 8u; ++nib) {
                            const double q = static_cast<double>((word >> (4u * nib)) & 0xFu);
                            const double xv = static_cast<double>(xp[m * K + g * 64u + wi * 8u + nib]);
                            acc += (q * s + b) * xv;
                        }
                    }
                }
                return static_cast<float>(acc);
            };

            id<MTLCommandQueue> q = shared_q;
            struct QmmP { uint32_t M, N, K, add_res; };
            struct QmmSkP { uint32_t M, N, K, add_res, sk; };
            const std::vector<std::pair<uint32_t, uint32_t>> nk = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}};
            auto pso_k = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u) {
                return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_tile", lin_lib, fn, u, {});
            };

            // Linear Tile288 across M in {1, 5, 9, 10, 13, 21, 73} (store + res)
            const uint32_t lin_ms[] = {1u, 5u, 9u, 10u, 13u, 21u, 73u};
            const char* lin_fns[]   = {"tfc_lin_t288_gemv1", "tfc_lin_t288_nb1", "tfc_lin_t288_m9", "tfc_lin_t288_m10",
                                       "tfc_lin_t288_nb2", "tfc_lin_t288_nb3", "tfc_lin_t288_tiled"};
            for (int ci = 0; ci < 7; ++ci) {
                const uint32_t M = lin_ms[ci];
                const char* fn = lin_fns[ci];
                id<MTLComputePipelineState> pso = (ci == 0) ? pso_k(fn, {{mi::fc::FC_DIM_K, K}}) : pso_k(fn, nk);
                EXPECT(pso != nil, "failed %s", fn);
                float* yp = reinterpret_cast<float*>([buf_y contents]);
                for (uint32_t i = 0; i < M * N; ++i) yp[i] = 1.25f;
                QmmP qp{M, N, K, 1u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_t288 offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                [enc setBuffer:buf_y offset:0 atIndex:2];
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                if (ci <= 3)      grid = MTLSizeMake(N / 32u, 1, 1);
                else if (ci == 4) grid = MTLSizeMake(N / 32u, (M + 15u) / 16u, 1);
                else if (ci == 5) grid = MTLSizeMake(N / 16u, (M + 23u) / 24u, 1);
                else            { grid = MTLSizeMake(N / 64u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                float max_err = 0.0f;
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t n = 0; n < N; ++n)
                        max_err = std::max(max_err, std::fabs(yp[m * N + n] - (1.25f + cpu_dot(w0, s0, b0, m, n))));
                EXPECT(max_err < 2e-2f, "%s (M=%u) max_err=%.5f", fn, M, max_err);
            }

            // Split-K partials + multi-row tfc_lin_reduce1_norm across M in {7, 9, 10, 13, 16} (SK=4)
            {
                constexpr uint32_t SK = 4u;
                const uint32_t sk_ms[] = {7u, 9u, 10u, 13u, 16u};
                const char* sk_fns[]   = {"tfc_lin_t288_nb1", "tfc_lin_t288_m9", "tfc_lin_t288_m10",
                                          "tfc_lin_t288_nb2", "tfc_lin_t288_nb2"};
                id<MTLComputePipelineState> p_red = pso_k("tfc_lin_reduce1_norm",
                    {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_SPLIT_K, SK}});
                id<MTLBuffer> buf_nw = [dev newBufferWithLength:N * 2u options:MTLResourceStorageModeShared];
                uint16_t* nwp = reinterpret_cast<uint16_t*>([buf_nw contents]);
                for (uint32_t i = 0; i < N; ++i) nwp[i] = bf16_from_f32(1.0f);
                for (int si = 0; si < 5; ++si) {
                    const uint32_t M = sk_ms[si];
                    const char* fn = sk_fns[si];
                    id<MTLComputePipelineState> p_part = pso_k(fn,
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SPLIT_K, SK}});
                    EXPECT(p_part != nil, "failed %s", fn);
                    float* yp = reinterpret_cast<float*>([buf_y contents]);
                    for (uint32_t i = 0; i < M * N; ++i) yp[i] = 0.5f;
                    QmmP qp{M, N, K, 1u};
                    struct NormRt { uint32_t N; float eps; } nr{N, 1e-6f};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_part];
                    [enc setBuffer:buf_t288 offset:0 atIndex:0];
                    [enc setBuffer:buf_x offset:0 atIndex:1];
                    [enc setBuffer:buf_p offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, SK) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:p_red];
                    [enc setBuffer:buf_p offset:0 atIndex:0];
                    [enc setBuffer:buf_y offset:0 atIndex:1];
                    [enc setBuffer:buf_nw offset:0 atIndex:2];
                    [enc setBuffer:buf_yh offset:0 atIndex:3];
                    [enc setBytes:&nr length:sizeof(nr) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    __fp16* yhp = reinterpret_cast<__fp16*>([buf_yh contents]);
                    float max_h_err = 0.0f, max_n_err = 0.0f;
                    for (uint32_t m = 0; m < M; ++m) {
                        double sq = 0.0;
                        std::vector<float> ref_h(N);
                        for (uint32_t n = 0; n < N; ++n) {
                            ref_h[n] = 0.5f + cpu_dot(w0, s0, b0, m, n);
                            max_h_err = std::max(max_h_err, std::fabs(yp[m * N + n] - ref_h[n]));
                            sq += double(ref_h[n]) * double(ref_h[n]);
                        }
                        float inv = 1.0f / std::sqrt(float(sq / N) + 1e-6f);
                        for (uint32_t n = 0; n < N; ++n) {
                            max_n_err = std::max(max_n_err, std::fabs(float(yhp[m * N + n]) - ref_h[n] * inv));
                        }
                    }
                    EXPECT(max_h_err < 1e-2f && max_n_err < 1e-2f, "%s+reduce1_norm (M=%u) err h=%.5f norm=%.5f",
                           fn, M, max_h_err, max_n_err);
                }
            }

            // SwiGLU Tile576 across M in {1, 7, 9, 10, 13, 21, 73}
            const uint32_t sw_ms[] = {1u, 7u, 9u, 10u, 13u, 21u, 73u};
            const char* sw_fns[]   = {"tfc_sw_t576_gemv1", "tfc_sw_t576_nb1", "tfc_sw_t576_m9", "tfc_sw_t576_m10",
                                      "tfc_sw_t576_nb2", "tfc_sw_t576_nb3", "tfc_sw_t576_tiled"};
            for (int ci = 0; ci < 7; ++ci) {
                const uint32_t M = sw_ms[ci];
                const char* fn = sw_fns[ci];
                id<MTLComputePipelineState> pso = (ci == 0) ? pso_k(fn, {{mi::fc::FC_DIM_K, K}}) : pso_k(fn, nk);
                EXPECT(pso != nil, "failed %s", fn);
                QmmP qp{M, N, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_t576 offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                [enc setBuffer:buf_yh offset:0 atIndex:2];
                if (ci > 0) [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                if (ci == 0 || ci == 1)      grid = MTLSizeMake(N / 32u, 1, 1);
                else if (ci == 2 || ci == 3) grid = MTLSizeMake(N / 16u, 1, 1);
                else if (ci == 4)            grid = MTLSizeMake(N / 16u, (M + 15u) / 16u, 1);
                else if (ci == 5)            grid = MTLSizeMake(N / 8u,  (M + 23u) / 24u, 1);
                else                       { grid = MTLSizeMake(N / 32u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                __fp16* yhp = reinterpret_cast<__fp16*>([buf_yh contents]);
                float max_err = 0.0f;
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t n = 0; n < N; ++n) {
                        const float ref = silu_f(cpu_dot(w0, s0, b0, m, n)) * cpu_dot(w1, s1, b1, m, n);
                        max_err = std::max(max_err, std::fabs(float(yhp[m * N + n]) - ref));
                    }
                EXPECT(max_err < 3e-2f, "%s (M=%u) max_err=%.5f", fn, M, max_err);
            }
            std::printf("test_tfc_shaders: Tile288/Tile576 GPU vs CPU parity (M=1,5,7,9,10,13,16,21,73 + split-K reduce1_norm) OK\n");
        }

        // 7. Qwen4 Tile288 dense verify kernels GPU vs CPU FP64 parity (seg4, out_inj, head_max, hc_down+hc_up).
        if (q4dec_lib != nil && head_lib != nil && hc_lib != nil) {
            uint64_t st = 0xCAFEBABE12345678ull;
            auto next_u32 = [&]() -> uint32_t {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                return static_cast<uint32_t>(st >> 32u);
            };
            auto bf16_from_f32 = [](float v) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &v, 4);
                return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
            };
            auto f32_from_bf16 = [](uint16_t b) -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16u;
                float f = 0.0f; std::memcpy(&f, &u, 4);
                return f;
            };
            auto silu_d = [](double x) -> double { return x / (1.0 + std::exp(-x)); };
            auto sig_d  = [](double x) -> double { return 1.0 / (1.0 + std::exp(-x)); };
            struct Q4Mat {
                uint32_t N, K;
                std::vector<uint32_t> w;
                std::vector<uint16_t> s, b;
                id<MTLBuffer> tile = nil;
                static float bf16f(uint16_t b) {
                    uint32_t u = static_cast<uint32_t>(b) << 16u;
                    float f = 0.0f; std::memcpy(&f, &u, 4);
                    return f;
                }
                double dot(const float* x, uint32_t row) const {
                    const uint32_t KW = K / 8u, G = K / 64u;
                    double acc = 0.0;
                    for (uint32_t g = 0; g < G; ++g) {
                        const double sc = bf16f(s[row * G + g]);
                        const double bi = bf16f(b[row * G + g]);
                        for (uint32_t wi = 0; wi < 8u; ++wi) {
                            const uint32_t wd = w[row * KW + g * 8u + wi];
                            for (uint32_t nib = 0; nib < 8u; ++nib) {
                                acc += (static_cast<double>((wd >> (4u * nib)) & 0xFu) * sc + bi) *
                                       static_cast<double>(x[g * 64u + wi * 8u + nib]);
                            }
                        }
                    }
                    return acc;
                }
            };
            auto make_q4 = [&](uint32_t N, uint32_t K) {
                Q4Mat m{N, K, std::vector<uint32_t>(N * (K / 8u)), std::vector<uint16_t>(N * (K / 64u)), std::vector<uint16_t>(N * (K / 64u)), nil};
                for (auto& wd : m.w) wd = next_u32();
                for (size_t i = 0; i < m.s.size(); ++i) {
                    m.s[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                    m.b[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                }
                const size_t sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE288);
                m.tile = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                mi::TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(m.w.data()),
                                                reinterpret_cast<const uint8_t*>(m.s.data()),
                                                reinterpret_cast<const uint8_t*>(m.b.data()),
                                                N, K, reinterpret_cast<uint8_t*>([m.tile contents]));
                return m;
            };
            id<MTLCommandQueue> q = shared_q;
            struct QmmP { uint32_t M, N, K, add_res; };

            // 7a. tfc_q4d_seg4_t288_m8_tn4 (M=5, K=256, segs=[64,64,32,32])
            {
                constexpr uint32_t M = 5u, K = 256u, N0 = 64u, N1 = 64u, N2 = 32u, N3 = 32u;
                Q4Mat m0 = make_q4(N0, K), m1 = make_q4(N1, K), m2 = make_q4(N2, K), m3 = make_q4(N3, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * K);
                for (uint32_t i = 0; i < M * K; ++i) {
                    xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
                    xf[i] = static_cast<float>(xp[i]);
                }
                id<MTLBuffer> by0 = [dev newBufferWithLength:M * N0 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by1 = [dev newBufferWithLength:M * N1 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by2 = [dev newBufferWithLength:M * N2 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by3 = [dev newBufferWithLength:M * N3 * 4u options:MTLResourceStorageModeShared];
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", q4dec_lib, "tfc_q4d_seg4_t288_m8_tn4",
                    {{mi::fc::FC_DIM_K, K}, {mi::fc::FC_SEG_N0, N0}, {mi::fc::FC_SEG_N1, N1},
                     {mi::fc::FC_SEG_N2, N2}, {mi::fc::FC_SEG_N3, N3}}, {});
                EXPECT(pso != nil, "failed tfc_q4d_seg4_t288_m8_tn4");
                QmmP qp{M, N0 + N1 + N2 + N3, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:m0.tile offset:0 atIndex:0]; [enc setBuffer:m1.tile offset:0 atIndex:1];
                [enc setBuffer:m2.tile offset:0 atIndex:2]; [enc setBuffer:m3.tile offset:0 atIndex:3];
                [enc setBuffer:bx offset:0 atIndex:4];
                [enc setBuffer:by0 offset:0 atIndex:5]; [enc setBuffer:by1 offset:0 atIndex:6];
                [enc setBuffer:by2 offset:0 atIndex:7]; [enc setBuffer:by3 offset:0 atIndex:8];
                [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((N0 + N1 + N2 + N3) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                auto chk = [&](const Q4Mat& mat, id<MTLBuffer> buf, const char* tag) {
                    const float* yp = reinterpret_cast<const float*>([buf contents]);
                    float me = 0.0f;
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < mat.N; ++c)
                            me = std::max(me, std::fabs(yp[r * mat.N + c] - static_cast<float>(mat.dot(xf.data() + r * K, c))));
                    EXPECT(me < 1e-2f, "seg4_t288 %s max_err=%.5f", tag, me);
                };
                chk(m0, by0, "seg0"); chk(m1, by1, "seg1"); chk(m2, by2, "seg2"); chk(m3, by3, "seg3");
            }

            // 7b. tfc_q4d_out_inj_t288_m8_tn1 (M=5, N=64, K=256, HC=4)
            {
                constexpr uint32_t M = 5u, N = 64u, K = 256u, HC = 4u;
                Q4Mat mw = make_q4(N, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bh = [dev newBufferWithLength:M * HC * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bi = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * K), h0(M * HC * N), inj(M * HC);
                for (uint32_t i = 0; i < M * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                for (uint32_t i = 0; i < M * HC * N; ++i) h0[i] = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                for (uint32_t i = 0; i < M * HC; ++i) inj[i] = 0.2f + 1.5f * ((next_u32() & 1023u) / 1023.0f);
                std::memcpy([bh contents], h0.data(), h0.size() * 4u);
                std::memcpy([bi contents], inj.data(), inj.size() * 4u);
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", q4dec_lib, "tfc_q4d_out_inj_t288_m8_tn1",
                    {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_HC_BRANCHES, HC}}, {});
                EXPECT(pso != nil, "failed tfc_q4d_out_inj_t288_m8_tn1");
                QmmP qp{M, N, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:mw.tile offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bh offset:0 atIndex:3];
                [enc setBuffer:bi offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const float* yp = reinterpret_cast<const float*>([by contents]);
                const float* hp = reinterpret_cast<const float*>([bh contents]);
                float mey = 0.0f, meh = 0.0f;
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t c = 0; c < N; ++c) {
                        const float ref = static_cast<float>(mw.dot(xf.data() + r * K, c));
                        mey = std::max(mey, std::fabs(yp[r * N + c] - ref));
                        for (uint32_t s = 0; s < HC; ++s) {
                            const size_t ho = (size_t(r) * HC + s) * N + c;
                            meh = std::max(meh, std::fabs(hp[ho] - (h0[ho] + ref * inj[r * HC + s])));
                        }
                    }
                }
                EXPECT(mey < 1e-2f && meh < 2e-2f, "out_inj_t288 err y=%.5f h=%.5f", mey, meh);
            }

            // 7c. tfc_head_t288_max (M=5, N=128, K=256)
            {
                constexpr uint32_t M = 5u, N = 128u, K = 256u;
                Q4Mat mw = make_q4(N, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
                struct ArgOut { uint32_t idx; float val; };
                id<MTLBuffer> bp = [dev newBufferWithLength:M * (N / 32u) * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * K);
                for (uint32_t i = 0; i < M * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", head_lib, "tfc_head_t288_max",
                    {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}}, {});
                EXPECT(pso != nil, "failed tfc_head_t288_max");
                QmmP qp{M, N, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:mw.tile offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bp offset:0 atIndex:3];
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const float* yp = reinterpret_cast<const float*>([by contents]);
                const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                float mey = 0.0f;
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t tg = 0; tg < N / 32u; ++tg) {
                        uint32_t bi = 0; float bv = -1e30f;
                        for (uint32_t l = 0; l < 32u; ++l) {
                            const uint32_t gn = tg * 32u + l;
                            const float ref = static_cast<float>(mw.dot(xf.data() + r * K, gn));
                            mey = std::max(mey, std::fabs(yp[r * N + gn] - ref));
                            if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                        }
                        const ArgOut& ao = pp[r * (N / 32u) + tg];
                        EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f, "head_t288 argmax mismatch r=%u tg=%u", r, tg);
                    }
                }
                EXPECT(mey < 1e-2f, "head_t288 max_err=%.5f", mey);
            }

            // 7d. tfc_hc_down_t288_m8 + tfc_hc_up_t288_m8_ks4_hc4 (M=5, D=256, HC=4, R=64, N_down=68 padded)
            {
                constexpr uint32_t M = 5u, D = 256u, HC = 4u, R = 64u, K = HC * D, N_DN = R + HC;
                constexpr float eps = 1e-6f;
                Q4Mat wdn = make_q4(N_DN, K), wup = make_q4(K, R);
                id<MTLBuffer> bh = [dev newBufferWithLength:M * K * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bwn = [dev newBufferWithLength:K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> ba = [dev newBufferWithLength:M * R * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> binj = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> brinv = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bx = [dev newBufferWithLength:M * D * 2u options:MTLResourceStorageModeShared];
                float* hp = reinterpret_cast<float*>([bh contents]);
                uint16_t* wnp = reinterpret_cast<uint16_t*>([bwn contents]);
                for (uint32_t i = 0; i < M * K; ++i) hp[i] = (-5.0f + 10.0f * ((next_u32() & 1023u) / 1023.0f));
                for (uint32_t i = 0; i < K; ++i) wnp[i] = bf16_from_f32(0.5f + ((next_u32() & 255u) / 255.0f));
                id<MTLComputePipelineState> p_dn = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", hc_lib, "tfc_hc_down_t288_m8",
                    {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}},
                    {{mi::fc::FC_ADD_RESIDUAL, true}});
                id<MTLComputePipelineState> p_up = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", hc_lib, "tfc_hc_up_t288_m8_ks4_hc4",
                    {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}}, {});
                EXPECT(p_dn != nil && p_up != nil, "failed hc_t288 PSOs");
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t m_arg = M; float eps_arg = eps;
                [enc setComputePipelineState:p_dn];
                [enc setBuffer:wdn.tile offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1];
                [enc setBuffer:bwn offset:0 atIndex:2]; [enc setBuffer:ba offset:0 atIndex:3];
                [enc setBuffer:binj offset:0 atIndex:4]; [enc setBuffer:brinv offset:0 atIndex:5];
                [enc setBytes:&m_arg length:4 atIndex:6]; [enc setBytes:&eps_arg length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N_DN + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                [enc setComputePipelineState:p_up];
                [enc setBuffer:wup.tile offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                [enc setBuffer:bh offset:0 atIndex:2]; [enc setBuffer:bwn offset:0 atIndex:3];
                [enc setBuffer:brinv offset:0 atIndex:4]; [enc setBuffer:bx offset:0 atIndex:5];
                [enc setBytes:&m_arg length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const __fp16* ap = reinterpret_cast<const __fp16*>([ba contents]);
                const float* injp = reinterpret_cast<const float*>([binj contents]);
                const __fp16* xp = reinterpret_cast<const __fp16*>([bx contents]);
                float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                for (uint32_t r = 0; r < M; ++r) {
                    std::vector<float> hn(K);
                    for (uint32_t s = 0; s < HC; ++s) {
                        double sq = 0.0;
                        for (uint32_t d = 0; d < D; ++d) {
                            const double v = hp[r * K + s * D + d];
                            sq += v * v;
                        }
                        const double ri = 1.0 / std::sqrt(sq / double(D) + double(eps));
                        for (uint32_t d = 0; d < D; ++d) {
                            hn[s * D + d] = static_cast<float>(hp[r * K + s * D + d] * ri * f32_from_bf16(wnp[s * D + d]));
                        }
                    }
                    std::vector<float> a_ref(R);
                    for (uint32_t n = 0; n < R; ++n) {
                        a_ref[n] = static_cast<float>(__fp16(silu_d(wdn.dot(hn.data(), n) / double(HC))));
                        mea = std::max(mea, std::fabs(float(ap[r * R + n]) - a_ref[n]));
                    }
                    for (uint32_t s = 0; s < HC; ++s) {
                        const float iref = static_cast<float>(2.0 * sig_d(wdn.dot(hn.data(), R + s) / double(HC)));
                        mei = std::max(mei, std::fabs(injp[r * HC + s] - iref));
                    }
                    for (uint32_t d = 0; d < D; ++d) {
                        double sum = 0.0;
                        for (uint32_t s = 0; s < HC; ++s) {
                            sum += sig_d(wup.dot(a_ref.data(), s * D + d)) * double(hn[s * D + d]);
                        }
                        mex = std::max(mex, std::fabs(float(xp[r * D + d]) - static_cast<float>(sum / double(HC))));
                    }
                }
                EXPECT(mea < 2e-2f && mei < 2e-2f && mex < 2e-2f, "hc_t288 err a=%.5f inj=%.5f x=%.5f", mea, mei, mex);
            }

            // 7e. Stage 3.5 M=9,12,16 Qwen4 fast-path kernels: seg4_t288_m16_tn4, out_inj_t288_m16_tn1,
            //     head_t288_max_m16, hc_down_t288_m16 + hc_up_t288_m16_ks4_hc4, and moe_router_nb_m16.
            for (uint32_t M : {9u, 12u, 16u}) {
                // seg4_t288_m16_tn4
                {
                    constexpr uint32_t K = 256u, N0 = 64u, N1 = 64u, N2 = 32u, N3 = 32u;
                    Q4Mat m0 = make_q4(N0, K), m1 = make_q4(N1, K), m2 = make_q4(N2, K), m3 = make_q4(N3, K);
                    id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                    __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                    std::vector<float> xf(M * K);
                    for (uint32_t i = 0; i < M * K; ++i) {
                        xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
                        xf[i] = static_cast<float>(xp[i]);
                    }
                    id<MTLBuffer> by0 = [dev newBufferWithLength:M * N0 * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by1 = [dev newBufferWithLength:M * N1 * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by2 = [dev newBufferWithLength:M * N2 * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by3 = [dev newBufferWithLength:M * N3 * 4u options:MTLResourceStorageModeShared];
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_q4t", q4dec_lib, "tfc_q4d_seg4_t288_m16_tn4",
                        {{mi::fc::FC_DIM_K, K}, {mi::fc::FC_SEG_N0, N0}, {mi::fc::FC_SEG_N1, N1},
                         {mi::fc::FC_SEG_N2, N2}, {mi::fc::FC_SEG_N3, N3}}, {});
                    EXPECT(pso != nil, "failed tfc_q4d_seg4_t288_m16_tn4");
                    QmmP qp{M, N0 + N1 + N2 + N3, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:m0.tile offset:0 atIndex:0]; [enc setBuffer:m1.tile offset:0 atIndex:1];
                    [enc setBuffer:m2.tile offset:0 atIndex:2]; [enc setBuffer:m3.tile offset:0 atIndex:3];
                    [enc setBuffer:bx offset:0 atIndex:4];
                    [enc setBuffer:by0 offset:0 atIndex:5]; [enc setBuffer:by1 offset:0 atIndex:6];
                    [enc setBuffer:by2 offset:0 atIndex:7]; [enc setBuffer:by3 offset:0 atIndex:8];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((N0 + N1 + N2 + N3) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    auto chk = [&](const Q4Mat& mat, id<MTLBuffer> buf, const char* tag) {
                        const float* yp = reinterpret_cast<const float*>([buf contents]);
                        float me = 0.0f;
                        for (uint32_t r = 0; r < M; ++r)
                            for (uint32_t c = 0; c < mat.N; ++c)
                                me = std::max(me, std::fabs(yp[r * mat.N + c] - static_cast<float>(mat.dot(xf.data() + r * K, c))));
                        EXPECT(me < 1e-2f, "seg4_t288_m16 %s (M=%u) max_err=%.5f", tag, M, me);
                    };
                    chk(m0, by0, "seg0"); chk(m1, by1, "seg1"); chk(m2, by2, "seg2"); chk(m3, by3, "seg3");
                }

                // out_inj_t288_m16_tn1
                {
                    constexpr uint32_t N = 64u, K = 256u, HC = 4u;
                    Q4Mat mw = make_q4(N, K);
                    id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bh = [dev newBufferWithLength:M * HC * N * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bi = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                    __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                    std::vector<float> xf(M * K), h0(M * HC * N), inj(M * HC);
                    for (uint32_t i = 0; i < M * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                    for (uint32_t i = 0; i < M * HC * N; ++i) h0[i] = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                    for (uint32_t i = 0; i < M * HC; ++i) inj[i] = 0.2f + 1.5f * ((next_u32() & 1023u) / 1023.0f);
                    std::memcpy([bh contents], h0.data(), h0.size() * 4u);
                    std::memcpy([bi contents], inj.data(), inj.size() * 4u);
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_q4t", q4dec_lib, "tfc_q4d_out_inj_t288_m16_tn1",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_HC_BRANCHES, HC}}, {});
                    EXPECT(pso != nil, "failed tfc_q4d_out_inj_t288_m16_tn1");
                    QmmP qp{M, N, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:mw.tile offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                    [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bh offset:0 atIndex:3];
                    [enc setBuffer:bi offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    const float* hp = reinterpret_cast<const float*>([bh contents]);
                    float mey = 0.0f, meh = 0.0f;
                    for (uint32_t r = 0; r < M; ++r) {
                        for (uint32_t c = 0; c < N; ++c) {
                            const float ref = static_cast<float>(mw.dot(xf.data() + r * K, c));
                            mey = std::max(mey, std::fabs(yp[r * N + c] - ref));
                            for (uint32_t s = 0; s < HC; ++s) {
                                const size_t ho = (size_t(r) * HC + s) * N + c;
                                meh = std::max(meh, std::fabs(hp[ho] - (h0[ho] + ref * inj[r * HC + s])));
                            }
                        }
                    }
                    EXPECT(mey < 1e-2f && meh < 2e-2f, "out_inj_t288_m16 (M=%u) err y=%.5f h=%.5f", M, mey, meh);
                }

                // head_t288_max_m16
                {
                    constexpr uint32_t N = 128u, K = 256u;
                    Q4Mat mw = make_q4(N, K);
                    id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
                    struct ArgOut { uint32_t idx; float val; };
                    id<MTLBuffer> bp = [dev newBufferWithLength:M * (N / 32u) * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                    __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                    std::vector<float> xf(M * K);
                    for (uint32_t i = 0; i < M * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_q4t", head_lib, "tfc_head_t288_max_m16",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}}, {});
                    EXPECT(pso != nil, "failed tfc_head_t288_max_m16");
                    QmmP qp{M, N, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:mw.tile offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                    [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bp offset:0 atIndex:3];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                    float mey = 0.0f;
                    for (uint32_t r = 0; r < M; ++r) {
                        for (uint32_t tg = 0; tg < N / 32u; ++tg) {
                            uint32_t bi = 0; float bv = -1e30f;
                            for (uint32_t l = 0; l < 32u; ++l) {
                                const uint32_t gn = tg * 32u + l;
                                const float ref = static_cast<float>(mw.dot(xf.data() + r * K, gn));
                                mey = std::max(mey, std::fabs(yp[r * N + gn] - ref));
                                if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                            }
                            const ArgOut& ao = pp[r * (N / 32u) + tg];
                            EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f,
                                   "head_t288_m16 argmax mismatch M=%u r=%u tg=%u", M, r, tg);
                        }
                    }
                    EXPECT(mey < 1e-2f, "head_t288_m16 (M=%u) max_err=%.5f", M, mey);
                }

                // hc_down_t288_m16 + hc_up_t288_m16_ks4_hc4
                {
                    constexpr uint32_t D = 256u, HC = 4u, R = 64u, K = HC * D, N_DN = R + HC;
                    constexpr float eps = 1e-6f;
                    Q4Mat wdn = make_q4(N_DN, K), wup = make_q4(K, R);
                    id<MTLBuffer> bh = [dev newBufferWithLength:M * K * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwn = [dev newBufferWithLength:K * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> ba = [dev newBufferWithLength:M * R * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> binj = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> brinv = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bx = [dev newBufferWithLength:M * D * 2u options:MTLResourceStorageModeShared];
                    float* hp = reinterpret_cast<float*>([bh contents]);
                    uint16_t* wnp = reinterpret_cast<uint16_t*>([bwn contents]);
                    for (uint32_t i = 0; i < M * K; ++i) hp[i] = (-5.0f + 10.0f * ((next_u32() & 1023u) / 1023.0f));
                    for (uint32_t i = 0; i < K; ++i) wnp[i] = bf16_from_f32(0.5f + ((next_u32() & 255u) / 255.0f));
                    id<MTLComputePipelineState> p_dn = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_q4t", hc_lib, "tfc_hc_down_t288_m16",
                        {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}},
                        {{mi::fc::FC_ADD_RESIDUAL, true}});
                    id<MTLComputePipelineState> p_up = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_q4t", hc_lib, "tfc_hc_up_t288_m16_ks4_hc4",
                        {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}}, {});
                    EXPECT(p_dn != nil && p_up != nil, "failed hc_t288_m16 PSOs");
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    uint32_t m_arg = M; float eps_arg = eps;
                    [enc setComputePipelineState:p_dn];
                    [enc setBuffer:wdn.tile offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1];
                    [enc setBuffer:bwn offset:0 atIndex:2]; [enc setBuffer:ba offset:0 atIndex:3];
                    [enc setBuffer:binj offset:0 atIndex:4]; [enc setBuffer:brinv offset:0 atIndex:5];
                    [enc setBytes:&m_arg length:4 atIndex:6]; [enc setBytes:&eps_arg length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((N_DN + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    [enc setComputePipelineState:p_up];
                    [enc setBuffer:wup.tile offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                    [enc setBuffer:bh offset:0 atIndex:2]; [enc setBuffer:bwn offset:0 atIndex:3];
                    [enc setBuffer:brinv offset:0 atIndex:4]; [enc setBuffer:bx offset:0 atIndex:5];
                    [enc setBytes:&m_arg length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const __fp16* ap = reinterpret_cast<const __fp16*>([ba contents]);
                    const float* injp = reinterpret_cast<const float*>([binj contents]);
                    const __fp16* xp = reinterpret_cast<const __fp16*>([bx contents]);
                    float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                    for (uint32_t r = 0; r < M; ++r) {
                        std::vector<float> hn(K);
                        for (uint32_t s = 0; s < HC; ++s) {
                            double sq = 0.0;
                            for (uint32_t d = 0; d < D; ++d) { const double v = hp[r * K + s * D + d]; sq += v * v; }
                            const double ri = 1.0 / std::sqrt(sq / double(D) + double(eps));
                            for (uint32_t d = 0; d < D; ++d)
                                hn[s * D + d] = static_cast<float>(hp[r * K + s * D + d] * ri * f32_from_bf16(wnp[s * D + d]));
                        }
                        std::vector<float> a_ref(R);
                        for (uint32_t n = 0; n < R; ++n) {
                            a_ref[n] = static_cast<float>(__fp16(silu_d(wdn.dot(hn.data(), n) / double(HC))));
                            mea = std::max(mea, std::fabs(float(ap[r * R + n]) - a_ref[n]));
                        }
                        for (uint32_t s = 0; s < HC; ++s) {
                            const float iref = static_cast<float>(2.0 * sig_d(wdn.dot(hn.data(), R + s) / double(HC)));
                            mei = std::max(mei, std::fabs(injp[r * HC + s] - iref));
                        }
                        for (uint32_t d = 0; d < D; ++d) {
                            double sum = 0.0;
                            for (uint32_t s = 0; s < HC; ++s) sum += sig_d(wup.dot(a_ref.data(), s * D + d)) * double(hn[s * D + d]);
                            mex = std::max(mex, std::fabs(float(xp[r * D + d]) - static_cast<float>(sum / double(HC))));
                        }
                    }
                    EXPECT(mea < 2e-2f && mei < 2e-2f && mex < 2e-2f,
                           "hc_t288_m16 (M=%u) err a=%.5f inj=%.5f x=%.5f", M, mea, mei, mex);
                }

                // tfc_q4d_moe_router_nb_m16
                if (moe_lib != nil) {
                    constexpr uint32_t D = 512u, E = 64u, KT = 4u, I = 64u;
                    Q4Mat sh_r = make_q4(1u, D), sh_g = make_q4(I, D), sh_u = make_q4(I, D);
                    std::vector<uint16_t> wr(E * D);
                    for (auto& v : wr) v = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                    auto to_buf = [&](const void* ptr, size_t bytes) {
                        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                        std::memcpy([b contents], ptr, bytes);
                        return b;
                    };
                    id<MTLBuffer> bwr = to_buf(wr.data(), wr.size() * 2u);
                    id<MTLBuffer> bsw = to_buf(sh_r.w.data(), sh_r.w.size() * 4u);
                    id<MTLBuffer> bss = to_buf(sh_r.s.data(), sh_r.s.size() * 2u);
                    id<MTLBuffer> bsb = to_buf(sh_r.b.data(), sh_r.b.size() * 2u);
                    id<MTLBuffer> bwg = to_buf(sh_g.w.data(), sh_g.w.size() * 4u);
                    id<MTLBuffer> bsg_s = to_buf(sh_g.s.data(), sh_g.s.size() * 2u);
                    id<MTLBuffer> bbg = to_buf(sh_g.b.data(), sh_g.b.size() * 2u);
                    id<MTLBuffer> bwu = to_buf(sh_u.w.data(), sh_u.w.size() * 4u);
                    id<MTLBuffer> bsu = to_buf(sh_u.s.data(), sh_u.s.size() * 2u);
                    id<MTLBuffer> bbu = to_buf(sh_u.b.data(), sh_u.b.size() * 2u);
                    id<MTLBuffer> bx = [dev newBufferWithLength:M * D * 2u options:MTLResourceStorageModeShared];
                    __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                    std::vector<float> xf(M * D);
                    for (uint32_t i = 0; i < M * D; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                    id<MTLBuffer> blog = [dev newBufferWithLength:M * E * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bsg  = [dev newBufferWithLength:M * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bmid = [dev newBufferWithLength:M * (KT + 1u) * I * 2u options:MTLResourceStorageModeShared];
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_q4t", moe_lib, "tfc_q4d_moe_router_nb_m16",
                        {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_NUM_EXPERTS, E}, {mi::fc::FC_TOP_K, KT}, {mi::fc::FC_DIM_INTER, I}}, {});
                    EXPECT(pso != nil, "failed tfc_q4d_moe_router_nb_m16");
                    uint32_t rt_m = M;
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bwr offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                    [enc setBuffer:blog offset:0 atIndex:2]; [enc setBuffer:bsw offset:0 atIndex:3];
                    [enc setBuffer:bss offset:0 atIndex:4]; [enc setBuffer:bsb offset:0 atIndex:5];
                    [enc setBuffer:bsg offset:0 atIndex:6]; [enc setBytes:&rt_m length:4 atIndex:7];
                    [enc setBuffer:bwg offset:0 atIndex:8]; [enc setBuffer:bsg_s offset:0 atIndex:9]; [enc setBuffer:bbg offset:0 atIndex:10];
                    [enc setBuffer:bwu offset:0 atIndex:11]; [enc setBuffer:bsu offset:0 atIndex:12]; [enc setBuffer:bbu offset:0 atIndex:13];
                    [enc setBuffer:bmid offset:0 atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(E / 8u + 1u + I / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* lp = reinterpret_cast<const float*>([blog contents]);
                    const float* sgp = reinterpret_cast<const float*>([bsg contents]);
                    const __fp16* midp = reinterpret_cast<const __fp16*>([bmid contents]);
                    float mel = 0.0f, mes = 0.0f, mem = 0.0f;
                    for (uint32_t r = 0; r < M; ++r) {
                        for (uint32_t e = 0; e < E; ++e) {
                            double acc = 0.0;
                            for (uint32_t d = 0; d < D; ++d) acc += double(f32_from_bf16(wr[e * D + d])) * double(xf[r * D + d]);
                            mel = std::max(mel, std::fabs(lp[r * E + e] - float(acc)));
                        }
                        mes = std::max(mes, std::fabs(sgp[r] - float(sig_d(sh_r.dot(xf.data() + r * D, 0u)))));
                        for (uint32_t n = 0; n < I; ++n) {
                            const float mref = float(silu_d(sh_g.dot(xf.data() + r * D, n)) * sh_u.dot(xf.data() + r * D, n));
                            mem = std::max(mem, std::fabs(float(midp[(size_t(M) * KT + r) * I + n]) - mref));
                        }
                    }
                    EXPECT(mel < 1e-2f && mes < 1e-3f && mem < 2e-2f,
                           "moe_router_nb_m16 (M=%u) err logit=%.5f sg=%.5f mid=%.5f", M, mel, mes, mem);
                }
            }
            std::printf("test_tfc_shaders: Qwen4 Tile288 + M=9,12,16 GPU vs CPU parity (seg4, out_inj, head_max, hc, moe_router_nb) OK\n");
        }

        // 8. Unaligned Q4 funnel-shift bit-exactness & OOB safety across all 16 byte alignments,
        //    tight zero-padding buffer ends, and 4 KiB / 16 KiB page boundaries (tfc_moe_gut & tfc_moe_dnt).
        if (moe_lib != nil) {
            uint64_t rng = 0xCAFEBABE12345678ull;
            auto next_u32 = [&]() -> uint32_t {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                return static_cast<uint32_t>(rng);
            };
            auto bf16_from_f32 = [](float v) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &v, 4); return static_cast<uint16_t>(u >> 16);
            };
            struct MoeRt { uint32_t M; };
            const size_t ps = static_cast<size_t>(::getpagesize());
            void* guard_mem = ::mmap(nullptr, 2u * ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            EXPECT(guard_mem != MAP_FAILED, "mmap for page-boundary guard test failed");
            if (guard_mem != MAP_FAILED) {
                EXPECT(::mprotect(static_cast<uint8_t*>(guard_mem) + ps, ps, PROT_NONE) == 0,
                       "mprotect PROT_NONE guard page failed");
            }
            id<MTLBuffer> guard_buf = (guard_mem != MAP_FAILED)
                ? [dev newBufferWithBytesNoCopy:guard_mem length:ps options:MTLResourceStorageModeShared deallocator:nil]
                : nil;
            EXPECT(guard_buf != nil, "newBufferWithBytesNoCopy for page-boundary guard test failed");

            auto run_gut_case = [&](uint32_t D, uint32_t I) {
                constexpr uint32_t E = 2u, KT = 2u, M = 10u;
                const uint32_t KW = D >> 3u, G = D >> 6u;
                const size_t ew_bytes = size_t(I) * KW * 4u;
                const size_t es_bytes = size_t(I) * G * 2u;
                const size_t total_w = size_t(E) * ew_bytes;
                const size_t total_s = size_t(E) * es_bytes;

                std::vector<uint8_t> wg(total_w), wu(total_w), wsg(ew_bytes), wsu(ew_bytes);
                std::vector<uint16_t> sg(total_s / 2u), bg(total_s / 2u), su(total_s / 2u), bu(total_s / 2u);
                std::vector<uint16_t> ssg(es_bytes / 2u), bsg(es_bytes / 2u), ssu(es_bytes / 2u), bsu(es_bytes / 2u);
                for (auto& v : wg) v = static_cast<uint8_t>(next_u32());
                for (auto& v : wu) v = static_cast<uint8_t>(next_u32());
                for (auto& v : wsg) v = static_cast<uint8_t>(next_u32());
                for (auto& v : wsu) v = static_cast<uint8_t>(next_u32());
                auto fill_sb = [&](std::vector<uint16_t>& s, std::vector<uint16_t>& b) {
                    for (size_t i = 0; i < s.size(); ++i) {
                        s[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                        b[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                    }
                };
                fill_sb(sg, bg); fill_sb(su, bu); fill_sb(ssg, bsg); fill_sb(ssu, bsu);

                id<MTLBuffer> bx = [dev newBufferWithLength:M * D * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                for (uint32_t i = 0; i < M * D; ++i) xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
                // 3 items: expert 0, expert E-1 (final routed expert), and shared expert e=E (single-expert tensor end).
                id<MTLBuffer> bsorted = [dev newBufferWithLength:3u * M * 4u options:MTLResourceStorageModeShared];
                uint32_t* sp = reinterpret_cast<uint32_t*>([bsorted contents]);
                for (uint32_t r = 0; r < M; ++r) {
                    sp[r]          = r * KT;
                    sp[M + r]      = r * KT + 1u;
                    sp[2u * M + r] = M * KT + r;
                }
                id<MTLBuffer> bitems = [dev newBufferWithLength:3u * 16u options:MTLResourceStorageModeShared];
                uint32_t* it = reinterpret_cast<uint32_t*>([bitems contents]);
                it[0] = 0u; it[1] = 0u;      it[2] = M; it[3] = 0u;
                it[4] = 1u; it[5] = M;       it[6] = M; it[7] = 0u;
                it[8] = E;  it[9] = 2u * M;  it[10] = M; it[11] = 0u;
                id<MTLBuffer> bnit = [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
                *reinterpret_cast<uint32_t*>([bnit contents]) = 3u;

                auto make_sb_buf = [&](const std::vector<uint16_t>& v) {
                    id<MTLBuffer> b = [dev newBufferWithLength:v.size() * 2u options:MTLResourceStorageModeShared];
                    std::memcpy([b contents], v.data(), v.size() * 2u);
                    return b;
                };
                id<MTLBuffer> bsg_b = make_sb_buf(sg), bbg_b = make_sb_buf(bg), bsu_b = make_sb_buf(su), bbu_b = make_sb_buf(bu);
                id<MTLBuffer> bssg_b = make_sb_buf(ssg), bbsg_b = make_sb_buf(bsg), bssu_b = make_sb_buf(ssu), bbsu_b = make_sb_buf(bsu);
                id<MTLBuffer> bmid_ref = [dev newBufferWithLength:3u * M * I * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bmid_got = [dev newBufferWithLength:3u * M * I * 2u options:MTLResourceStorageModeShared];

                const std::vector<std::pair<uint32_t, uint32_t>> u32s = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_DIM_INTER, I}, {mi::fc::FC_NUM_EXPERTS, E}, {mi::fc::FC_TOP_K, KT}
                };
                id<MTLComputePipelineState> p_a16 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_unaligned", moe_lib, "tfc_moe_gut", u32s, {{mi::fc::FC_ALIGNED16, true}});
                id<MTLComputePipelineState> p_u = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_unaligned", moe_lib, "tfc_moe_gut", u32s, {{mi::fc::FC_ALIGNED16, false}});
                EXPECT(p_a16 != nil && p_u != nil, "failed tfc_moe_gut PSO (D=%u I=%u)", D, I);
                if (p_a16 == nil || p_u == nil) return;

                auto run_gut = [&](id<MTLComputePipelineState> pso,
                                   id<MTLBuffer> bwg, size_t owg, id<MTLBuffer> bwu, size_t owu,
                                   id<MTLBuffer> bwsg, size_t owsg, id<MTLBuffer> bwsu, size_t owsu,
                                   id<MTLBuffer> dst) {
                    MoeRt rt{M};
                    std::memset([dst contents], 0, [dst length]);
                    id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bwg offset:owg atIndex:0]; [enc setBuffer:bsg_b offset:0 atIndex:1]; [enc setBuffer:bbg_b offset:0 atIndex:2];
                    [enc setBuffer:bwu offset:owu atIndex:3]; [enc setBuffer:bsu_b offset:0 atIndex:4]; [enc setBuffer:bbu_b offset:0 atIndex:5];
                    [enc setBuffer:bwsg offset:owsg atIndex:6]; [enc setBuffer:bssg_b offset:0 atIndex:7]; [enc setBuffer:bbsg_b offset:0 atIndex:8];
                    [enc setBuffer:bwsu offset:owsu atIndex:9]; [enc setBuffer:bssu_b offset:0 atIndex:10]; [enc setBuffer:bbsu_b offset:0 atIndex:11];
                    [enc setBuffer:bx offset:0 atIndex:12]; [enc setBuffer:bsorted offset:0 atIndex:13];
                    [enc setBuffer:bitems offset:0 atIndex:14]; [enc setBuffer:bnit offset:0 atIndex:15];
                    [enc setBuffer:dst offset:0 atIndex:16]; [enc setBytes:&rt length:sizeof(rt) atIndex:17];
                    [enc dispatchThreadgroups:MTLSizeMake(I / 64u, 3u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    EXPECT(cb.status == MTLCommandBufferStatusCompleted, "tfc_moe_gut GPU error (D=%u I=%u)", D, I);
                };

                // Aligned reference at offset 0.
                id<MTLBuffer> r_wg = [dev newBufferWithBytes:wg.data() length:total_w options:MTLResourceStorageModeShared];
                id<MTLBuffer> r_wu = [dev newBufferWithBytes:wu.data() length:total_w options:MTLResourceStorageModeShared];
                id<MTLBuffer> r_wsg = [dev newBufferWithBytes:wsg.data() length:ew_bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> r_wsu = [dev newBufferWithBytes:wsu.data() length:ew_bytes options:MTLResourceStorageModeShared];
                run_gut(p_a16, r_wg, 0u, r_wu, 0u, r_wsg, 0u, r_wsu, 0u, bmid_ref);
                const uint16_t* ref_bits = reinterpret_cast<const uint16_t*>([bmid_ref contents]);

                // Test ALL 16 alignments in exact zero-padding buffers (buf.length == off + tensor_bytes).
                for (size_t off = 0u; off < 16u; ++off) {
                    auto make_tight = [&](const std::vector<uint8_t>& v) {
                        id<MTLBuffer> b = [dev newBufferWithLength:v.size() + off options:MTLResourceStorageModeShared];
                        std::memset([b contents], 0xAA, off);
                        std::memcpy(static_cast<uint8_t*>([b contents]) + off, v.data(), v.size());
                        return b;
                    };
                    id<MTLBuffer> t_wg = make_tight(wg), t_wu = make_tight(wu);
                    id<MTLBuffer> t_wsg = make_tight(wsg), t_wsu = make_tight(wsu);
                    run_gut(p_u, t_wg, off, t_wu, off, t_wsg, off, t_wsu, off, bmid_got);
                    const uint16_t* got_bits = reinterpret_cast<const uint16_t*>([bmid_got contents]);
                    size_t diffs = 0u;
                    for (size_t i = 0u; i < 3u * M * I; ++i) {
                        if (ref_bits[i] != got_bits[i]) ++diffs;
                    }
                    EXPECT(diffs == 0u, "tfc_moe_gut D=%u I=%u tight off=%zu bit_diffs=%zu", D, I, off, diffs);
                }

                // Exact 4 KiB & 16 KiB page-end check against PROT_NONE guard page (for small D=64 where total_w <= ps).
                if (guard_buf != nil && total_w <= ps && ew_bytes <= ps) {
                    const size_t bases[] = { 4096u, ps };
                    for (size_t pg_end : bases) {
                        if (total_w > pg_end) continue;
                        for (size_t tail : { size_t(0), size_t(1), size_t(7), size_t(15) }) {
                            if (total_w + tail > pg_end) continue;
                            const size_t off_e = pg_end - total_w - tail;
                            std::memcpy(static_cast<uint8_t*>(guard_mem) + off_e, wg.data(), total_w);
                            run_gut(p_u, guard_buf, off_e, r_wu, 0u, r_wsg, 0u, r_wsu, 0u, bmid_got);
                            const uint16_t* got_bits = reinterpret_cast<const uint16_t*>([bmid_got contents]);
                            size_t diffs = 0u;
                            for (size_t i = 0u; i < 3u * M * I; ++i) {
                                if (ref_bits[i] != got_bits[i]) ++diffs;
                            }
                            EXPECT(diffs == 0u, "tfc_moe_gut D=%u pg_end=%zu tail=%zu bit_diffs=%zu", D, pg_end, tail, diffs);
                        }
                    }
                }
            };

            auto run_dnt_case = [&](uint32_t D, uint32_t I) {
                constexpr uint32_t E = 2u, KT = 2u, M = 10u;
                const uint32_t KW = I >> 3u, G = I >> 6u;
                const size_t ew_bytes = size_t(D) * KW * 4u;
                const size_t es_bytes = size_t(D) * G * 2u;
                const size_t total_w = size_t(E) * ew_bytes;
                const size_t total_s = size_t(E) * es_bytes;

                std::vector<uint8_t> wd(total_w), wsd(ew_bytes);
                std::vector<uint16_t> sd(total_s / 2u), bd(total_s / 2u), ssd(es_bytes / 2u), bsd(es_bytes / 2u);
                for (auto& v : wd) v = static_cast<uint8_t>(next_u32());
                for (auto& v : wsd) v = static_cast<uint8_t>(next_u32());
                for (size_t i = 0; i < sd.size(); ++i) {
                    sd[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                    bd[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                }
                for (size_t i = 0; i < ssd.size(); ++i) {
                    ssd[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                    bsd[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                }
                id<MTLBuffer> bmid = [dev newBufferWithLength:3u * M * I * 2u options:MTLResourceStorageModeShared];
                __fp16* mp = reinterpret_cast<__fp16*>([bmid contents]);
                for (uint32_t i = 0; i < 3u * M * I; ++i) mp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
                id<MTLBuffer> bsorted = [dev newBufferWithLength:3u * M * 4u options:MTLResourceStorageModeShared];
                uint32_t* sp = reinterpret_cast<uint32_t*>([bsorted contents]);
                for (uint32_t i = 0; i < 3u * M; ++i) sp[i] = i;
                id<MTLBuffer> bitems = [dev newBufferWithLength:3u * 16u options:MTLResourceStorageModeShared];
                uint32_t* it = reinterpret_cast<uint32_t*>([bitems contents]);
                it[0] = 0u; it[1] = 0u;      it[2] = M; it[3] = 0u;
                it[4] = 1u; it[5] = M;       it[6] = M; it[7] = 0u;
                it[8] = E;  it[9] = 2u * M;  it[10] = M; it[11] = 0u;
                id<MTLBuffer> bnit = [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
                *reinterpret_cast<uint32_t*>([bnit contents]) = 3u;

                auto make_sb_buf = [&](const std::vector<uint16_t>& v) {
                    id<MTLBuffer> b = [dev newBufferWithLength:v.size() * 2u options:MTLResourceStorageModeShared];
                    std::memcpy([b contents], v.data(), v.size() * 2u);
                    return b;
                };
                id<MTLBuffer> bsd_b = make_sb_buf(sd), bbd_b = make_sb_buf(bd), bssd_b = make_sb_buf(ssd), bbsd_b = make_sb_buf(bsd);
                id<MTLBuffer> bso_ref = [dev newBufferWithLength:3u * M * D * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bso_got = [dev newBufferWithLength:3u * M * D * 2u options:MTLResourceStorageModeShared];

                const std::vector<std::pair<uint32_t, uint32_t>> u32s = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_DIM_INTER, I}, {mi::fc::FC_NUM_EXPERTS, E}, {mi::fc::FC_TOP_K, KT}
                };
                id<MTLComputePipelineState> p_a16 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_unaligned", moe_lib, "tfc_moe_dnt", u32s, {{mi::fc::FC_ALIGNED16, true}});
                id<MTLComputePipelineState> p_u = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_unaligned", moe_lib, "tfc_moe_dnt", u32s, {{mi::fc::FC_ALIGNED16, false}});
                EXPECT(p_a16 != nil && p_u != nil, "failed tfc_moe_dnt PSO (D=%u I=%u)", D, I);
                if (p_a16 == nil || p_u == nil) return;

                auto run_dnt = [&](id<MTLComputePipelineState> pso,
                                   id<MTLBuffer> bwd, size_t owd, id<MTLBuffer> bwsd, size_t owsd,
                                   id<MTLBuffer> dst) {
                    MoeRt rt{M};
                    std::memset([dst contents], 0, [dst length]);
                    id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bwd offset:owd atIndex:0]; [enc setBuffer:bsd_b offset:0 atIndex:1]; [enc setBuffer:bbd_b offset:0 atIndex:2];
                    [enc setBuffer:bwsd offset:owsd atIndex:3]; [enc setBuffer:bssd_b offset:0 atIndex:4]; [enc setBuffer:bbsd_b offset:0 atIndex:5];
                    [enc setBuffer:bmid offset:0 atIndex:6]; [enc setBuffer:bsorted offset:0 atIndex:7];
                    [enc setBuffer:bitems offset:0 atIndex:8]; [enc setBuffer:bnit offset:0 atIndex:9];
                    [enc setBuffer:dst offset:0 atIndex:10]; [enc setBytes:&rt length:sizeof(rt) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 128u, 3u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    EXPECT(cb.status == MTLCommandBufferStatusCompleted, "tfc_moe_dnt GPU error (D=%u I=%u)", D, I);
                };

                id<MTLBuffer> r_wd = [dev newBufferWithBytes:wd.data() length:total_w options:MTLResourceStorageModeShared];
                id<MTLBuffer> r_wsd = [dev newBufferWithBytes:wsd.data() length:ew_bytes options:MTLResourceStorageModeShared];
                run_dnt(p_a16, r_wd, 0u, r_wsd, 0u, bso_ref);
                const uint16_t* ref_bits = reinterpret_cast<const uint16_t*>([bso_ref contents]);

                for (size_t off = 0u; off < 16u; ++off) {
                    auto make_tight = [&](const std::vector<uint8_t>& v) {
                        id<MTLBuffer> b = [dev newBufferWithLength:v.size() + off options:MTLResourceStorageModeShared];
                        std::memset([b contents], 0x55, off);
                        std::memcpy(static_cast<uint8_t*>([b contents]) + off, v.data(), v.size());
                        return b;
                    };
                    id<MTLBuffer> t_wd = make_tight(wd), t_wsd = make_tight(wsd);
                    run_dnt(p_u, t_wd, off, t_wsd, off, bso_got);
                    const uint16_t* got_bits = reinterpret_cast<const uint16_t*>([bso_got contents]);
                    size_t diffs = 0u;
                    for (size_t i = 0u; i < 3u * M * D; ++i) {
                        if (ref_bits[i] != got_bits[i]) ++diffs;
                    }
                    EXPECT(diffs == 0u, "tfc_moe_dnt D=%u I=%u tight off=%zu bit_diffs=%zu", D, I, off, diffs);
                }

                if (guard_buf != nil && total_w <= ps && ew_bytes <= ps) {
                    for (size_t tail : { size_t(0), size_t(1), size_t(7), size_t(15) }) {
                        if (total_w + tail > ps) continue;
                        const size_t off_e = ps - total_w - tail;
                        std::memcpy(static_cast<uint8_t*>(guard_mem) + off_e, wd.data(), total_w);
                        run_dnt(p_u, guard_buf, off_e, r_wsd, 0u, bso_got);
                        const uint16_t* got_bits = reinterpret_cast<const uint16_t*>([bso_got contents]);
                        size_t diffs = 0u;
                        for (size_t i = 0u; i < 3u * M * D; ++i) {
                            if (ref_bits[i] != got_bits[i]) ++diffs;
                        }
                        EXPECT(diffs == 0u, "tfc_moe_dnt D=%u I=%u pg_end=%zu tail=%zu bit_diffs=%zu", D, I, ps, tail, diffs);
                    }
                }
            };

            run_gut_case(64u, 64u);
            run_gut_case(256u, 64u);
            run_dnt_case(128u, 64u);
            run_dnt_case(128u, 256u);

            guard_buf = nil;
            if (guard_mem != MAP_FAILED) ::munmap(guard_mem, 2u * ps);
            std::printf("test_tfc_shaders: Unaligned Q4 funnel-shift bit-exact (0 diffs across mis=0..15 + tight buffer-end + PROT_NONE page-end) OK\n");
        }

        // 9. Bit-exact Tile272 / Tile544 packed-(scale, bias) codec, GPU parity, ~w gauge flip, and TileQ4Cache auto-upgrade.
        if (lin_lib != nil && head_lib != nil) {
            auto bf16_rne = [](float v) -> uint16_t {
                uint32_t u = 0u;
                std::memcpy(&u, &v, 4);
                u += 0x7FFFu + ((u >> 16u) & 1u);
                return static_cast<uint16_t>(u >> 16u);
            };
            auto bf16_f32 = [](uint16_t b) -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16u;
                float v = 0.0f;
                std::memcpy(&v, &u, 4);
                return v;
            };

            // 9a. Exhaustive CPU + Metal GPU tfc_unpack_psb verification across all k in 6..15, mant7 in 0..127,
            //     both signs, ulp in {-1, 0, +1}, and all 65,536 uint16 codes across boundary exp_bases {1, 117, 223}.
            {
                size_t cpu_checked = 0u, cpu_diffs = 0u;
                const uint32_t test_bases[] = {1u, 50u, 117u, 127u, 200u, 223u};
                for (uint32_t eb : test_bases) {
                    const uint32_t max_eo = 7u;
                    for (uint32_t sign = 0u; sign <= 1u; ++sign) {
                        for (uint32_t eo = 0u; eo <= max_eo; ++eo) {
                            const uint32_t se = eb + eo;
                            for (uint32_t mant = 0u; mant < 128u; ++mant) {
                                const uint16_t s_bits = static_cast<uint16_t>((sign << 15u) | (se << 7u) | mant);
                                const float s_f = bf16_f32(s_bits);
                                for (uint32_t k = 6u; k <= 16u; ++k) {
                                    const uint16_t b_rne = bf16_rne(-static_cast<float>(k) * s_f);
                                    const int d_hi = (k == 16u) ? 0 : 1;
                                    for (int d = -1; d <= d_hi; ++d) {
                                        const uint16_t b_bits = static_cast<uint16_t>(static_cast<uint32_t>(b_rne) + static_cast<uint32_t>(d));
                                        uint16_t p = 0u;
                                        bool flip = false;
                                        const bool ok = mi::TileQ4Cache::encode_psb_bits(s_bits, b_bits, eb, p, flip);
                                        uint16_t ds = 0u, db = 0u;
                                        mi::TileQ4Cache::unpack_psb_bits(p, eb, ds, db);
                                        ++cpu_checked;
                                        if (!ok || flip || ds != s_bits || db != b_bits) ++cpu_diffs;
                                    }
                                }
                            }
                        }
                    }
                }
                EXPECT(cpu_diffs == 0u, "CPU unpack_psb exhaustive check: %zu diffs / %zu", cpu_diffs, cpu_checked);
                // Guard: exp_base > 223 (where Apple9 sub24 MMA exp_base+7+24 would overflow FP32 exp 255) must refuse.
                {
                    const uint16_t s_hi = static_cast<uint16_t>(224u << 7u);
                    const uint16_t b_hi = bf16_rne(-8.0f * bf16_f32(s_hi));
                    uint16_t p_hi = 0u;
                    bool fl_hi = false;
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(s_hi, b_hi, 224u, p_hi, fl_hi),
                           "encode_psb_bits must reject exp_base=224 (sub24 MMA overflow guard)");
                }

                // Exhaustive 3 x 65,536-code GPU bit-exact check directly through the embedded
                // tfc_lin_t288_gemv1 (FC_QUANT_SCHEME=1) kernel (zero extra test kernel in metallib):
                //  - Pass 1 (w=0, X=[1,0,...]):       Y[p] = B(p) exact BF16-in-FP32 bits
                //  - Pass 2 (w=q0=1, X=[1,-1,0,...]): Y[p] = S(p) exact BF16-in-FP32 bits
                {
                    constexpr uint32_t N_ALL = 65536u, K_ONE = 64u;
                    id<MTLComputePipelineState> p_g1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_t272", lin_lib, "tfc_lin_t288_gemv1",
                        {{mi::fc::FC_DIM_N, N_ALL}, {mi::fc::FC_DIM_K, K_ONE}, {mi::fc::FC_QUANT_SCHEME, 1u}}, {});
                    EXPECT(p_g1 != nil, "failed to specialize tfc_lin_t288_gemv1 (PACKED) for 65536-code GPU test");
                    if (p_g1 != nil) {
                        const size_t t_bytes = mi::TileQ4Cache::tile_nbytes(N_ALL, K_ONE, mi::TileKind::TILE272);
                        id<MTLBuffer> b_t_bias  = [dev newBufferWithLength:t_bytes options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_t_scale = [dev newBufferWithLength:t_bytes options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_x_bias  = [dev newBufferWithLength:K_ONE * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_x_scale = [dev newBufferWithLength:K_ONE * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_ys      = [dev newBufferWithLength:N_ALL * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_yb      = [dev newBufferWithLength:N_ALL * 4u options:MTLResourceStorageModeShared];
                        uint8_t* tb = reinterpret_cast<uint8_t*>([b_t_bias contents]);
                        uint8_t* ts = reinterpret_cast<uint8_t*>([b_t_scale contents]);
                        std::memset(tb, 0, t_bytes);
                        std::memset(ts, 0, t_bytes);
                        for (uint32_t i = 0u; i < N_ALL; ++i) {
                            const uint32_t ti = i >> 3u, fm = i & 7u;
                            const uint16_t code = static_cast<uint16_t>(i);
                            std::memcpy(tb + size_t(ti) * 272u + 256u + size_t(fm) * 2u, &code, 2u);
                            std::memcpy(ts + size_t(ti) * 272u + 256u + size_t(fm) * 2u, &code, 2u);
                        }
                        for (uint32_t ti = 0u; ti < N_ALL / 8u; ++ti) {
                            uint32_t* wptr = reinterpret_cast<uint32_t*>(ts + size_t(ti) * 272u);
                            for (uint32_t lane = 0u; lane < 32u; ++lane) wptr[lane * 2u] = 0x00000001u;
                        }
                        __fp16* xbp = reinterpret_cast<__fp16*>([b_x_bias contents]);
                        __fp16* xsp = reinterpret_cast<__fp16*>([b_x_scale contents]);
                        std::memset(xbp, 0, K_ONE * 2u);
                        std::memset(xsp, 0, K_ONE * 2u);
                        xbp[0] = static_cast<__fp16>(1.0f);
                        xsp[0] = static_cast<__fp16>(1.0f);
                        xsp[1] = static_cast<__fp16>(-1.0f);
                        struct QmmP { uint32_t M, N, K, add_res; } qp{1u, N_ALL, K_ONE, 0u};
                        size_t gpu_diffs = 0u;
                        for (uint32_t eb : {1u, 117u, 223u}) {
                            id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p_g1];
                            [enc setBuffer:b_t_bias offset:0 atIndex:0];
                            [enc setBuffer:b_x_bias offset:0 atIndex:1];
                            [enc setBuffer:b_yb offset:0 atIndex:2];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                            [enc setBytes:&eb length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(N_ALL / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc setBuffer:b_t_scale offset:0 atIndex:0];
                            [enc setBuffer:b_x_scale offset:0 atIndex:1];
                            [enc setBuffer:b_ys offset:0 atIndex:2];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                            [enc setBytes:&eb length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(N_ALL / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const uint32_t* ysp = reinterpret_cast<const uint32_t*>([b_ys contents]);
                            const uint32_t* ybp = reinterpret_cast<const uint32_t*>([b_yb contents]);
                            for (uint32_t i = 0u; i < N_ALL; ++i) {
                                uint16_t cs = 0u, cb_u = 0u;
                                mi::TileQ4Cache::unpack_psb_bits(static_cast<uint16_t>(i), eb, cs, cb_u);
                                if (ysp[i] != (static_cast<uint32_t>(cs) << 16u) ||
                                    ybp[i] != (static_cast<uint32_t>(cb_u) << 16u)) {
                                    ++gpu_diffs;
                                }
                            }
                        }
                        EXPECT(gpu_diffs == 0u, "GPU tfc_unpack_psb (via tfc_lin_t288_gemv1) vs CPU: %zu diffs / 3x65536", gpu_diffs);
                    }
                }
            }

            // 9b. Exact ~w gauge-flip round-trip & strict rejection of non-exact / out-of-range cases.
            {
                // Exact k=0 (B=0) flip -> S'=-S, B'=15*S is exact in BF16 iff 15*(128+mant) has <= 8 sig bits:
                // mant in {0, 8} (prod < 2048 -> shift 3) or mant % 16 == 0 (prod >= 2048 -> shift 4).
                // Every non-exact mantissa MUST be rejected (zero silent precision loss!).
                for (uint32_t mant = 0u; mant < 128u; ++mant) {
                    const uint16_t s_u = static_cast<uint16_t>((120u << 7u) | mant);
                    const uint16_t b_u = 0x0000u;
                    const bool expect_exact = (mant <= 8u) ? ((mant % 8u) == 0u) : ((mant % 16u) == 0u);
                    uint16_t p = 0u;
                    bool flip = false;
                    const bool ok = mi::TileQ4Cache::encode_psb_bits(s_u, b_u, 120u, p, flip);
                    if (expect_exact) {
                        EXPECT(ok && flip, "k=0 exact gauge flip should succeed for mant=%u", mant);
                        uint16_t ds = 0u, db = 0u;
                        mi::TileQ4Cache::unpack_psb_bits(p, 120u, ds, db);
                        const float sf = bf16_f32(s_u), bf = bf16_f32(b_u);
                        const float dsf = bf16_f32(ds), dbf = bf16_f32(db);
                        for (uint32_t q = 0u; q < 16u; ++q) {
                            const float orig = std::fmaf(sf, float(q), bf);
                            const float got  = std::fmaf(dsf, float(15u - q), dbf);
                            EXPECT(orig == got, "k=0 gauge flip fma mismatch mant=%u q=%u", mant, q);
                        }
                    } else {
                        EXPECT(!ok, "k=0 non-exact gauge flip MUST be rejected for mant=%u", mant);
                    }
                }
                // Exact k=5 with mant%16==0 flips cleanly; non-exact mant%16!=0 MUST reject!
                {
                    const uint16_t s_exact = bf16_rne(1.0f);
                    const uint16_t b_exact = bf16_rne(-5.0f);
                    uint16_t p = 0u; bool flip = false;
                    EXPECT(mi::TileQ4Cache::encode_psb_bits(s_exact, b_exact, 127u, p, flip) && flip,
                           "k=5 mant=0 exact gauge flip should succeed");
                    const uint16_t s_inexact = static_cast<uint16_t>((127u << 7u) | 3u); // mant=3 (not div by 16)
                    const uint16_t b_inexact = bf16_rne(-5.0f * bf16_f32(s_inexact));
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(s_inexact, b_inexact, 127u, p, flip),
                           "k=5 non-exact gauge flip MUST be rejected");
                }
                // Reject half-integer bias (-7.5*S), zero/subnormal/Inf/NaN scale, exp_span=9, exp_base=250.
                {
                    uint16_t p = 0u; bool flip = false;
                    const uint16_t s1 = bf16_rne(0.25f);
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(s1, bf16_rne(-7.5f * 0.25f), 125u, p, flip), "reject -7.5*S");
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(0x0000u, 0x0000u, 1u, p, flip), "reject zero scale");
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(0x0040u, 0x0000u, 1u, p, flip), "reject subnormal scale");
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(0x7F80u, 0xFF80u, 249u, p, flip), "reject Inf scale");
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(0x7FC0u, 0x7FC0u, 249u, p, flip), "reject NaN scale");
                    EXPECT(!mi::TileQ4Cache::encode_psb_bits(static_cast<uint16_t>(250u << 7u),
                                                             bf16_rne(-8.0f * bf16_f32(static_cast<uint16_t>(250u << 7u))),
                                                             250u, p, flip), "reject exp_base=250");
                    std::vector<uint16_t> s_span9(64u, static_cast<uint16_t>(117u << 7u));
                    std::vector<uint16_t> b_span9(64u);
                    s_span9[63] = static_cast<uint16_t>(125u << 7u); // 125 - 117 + 1 = 9 > 8
                    for (size_t i = 0; i < 64u; ++i) b_span9[i] = bf16_rne(-8.0f * bf16_f32(s_span9[i]));
                    uint16_t eb = 0u;
                    EXPECT(!mi::TileQ4Cache::check_tile272_eligible(
                               reinterpret_cast<const uint8_t*>(s_span9.data()),
                               reinterpret_cast<const uint8_t*>(b_span9.data()), 64u, 64u, eb),
                           "exp_span=9 MUST be rejected");
                }
            }

            // 9c. Exhaustive 0-bit-diff GPU parity: Tile272 vs Tile288 (12 linear + 2 head kernels) &
            //     Tile544 vs Tile576 (7 SwiGLU kernels, distinct exp_base0 != exp_base1).
            {
                constexpr uint32_t N = 128u, K = 512u, G = K / 64u, KW = K / 8u, MAX_M = 73u;
                uint64_t rng = 0x27205440BEEFCAFEull;
                auto next_u32 = [&]() -> uint32_t {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    return static_cast<uint32_t>(rng);
                };
                auto gen_eligible = [&](uint32_t exp_base, std::vector<uint32_t>& w,
                                        std::vector<uint16_t>& s, std::vector<uint16_t>& b) {
                    w.resize(N * KW); s.resize(N * G); b.resize(N * G);
                    for (auto& x : w) x = next_u32();
                    for (size_t i = 0; i < N * G; ++i) {
                        const uint32_t sign = next_u32() & 1u;
                        const uint32_t eo   = static_cast<uint32_t>(i & 7u); // full exp_span == 8
                        const uint32_t mant = next_u32() & 0x7Fu;
                        const uint32_t k    = 7u + (static_cast<uint32_t>(i / 8u) % 9u); // k in [7..15]
                        const int ulp       = static_cast<int>(next_u32() % 3u) - 1;      // {-1, 0, +1}
                        const uint16_t su   = static_cast<uint16_t>((sign << 15u) | ((exp_base + eo) << 7u) | mant);
                        const uint16_t brne = bf16_rne(-static_cast<float>(k) * bf16_f32(su));
                        s[i] = su;
                        b[i] = static_cast<uint16_t>(static_cast<uint32_t>(brne) + static_cast<uint32_t>(ulp));
                    }
                };
                std::vector<uint32_t> w0, w1;
                std::vector<uint16_t> s0, b0, s1, b1;
                gen_eligible(117u, w0, s0, b0);
                gen_eligible(121u, w1, s1, b1); // distinct exp_base1 != exp_base0

                uint16_t eb0 = 0u, eb1 = 0u;
                EXPECT(mi::TileQ4Cache::check_tile272_eligible(
                           reinterpret_cast<const uint8_t*>(s0.data()),
                           reinterpret_cast<const uint8_t*>(b0.data()), N, K, eb0) && eb0 == 117u,
                       "W0 must be Tile272-eligible with eb0=117 (got %u)", eb0);
                EXPECT(mi::TileQ4Cache::check_tile272_eligible(
                           reinterpret_cast<const uint8_t*>(s1.data()),
                           reinterpret_cast<const uint8_t*>(b1.data()), N, K, eb1) && eb1 == 121u,
                       "W1 must be Tile272-eligible with eb1=121 (got %u)", eb1);

                id<MTLBuffer> buf_t288 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE288)
                                                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_t272 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE272)
                                                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_t576 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE576)
                                                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_t544 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE544)
                                                          options:MTLResourceStorageModeShared];
                mi::TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(w0.data()),
                                                reinterpret_cast<const uint8_t*>(s0.data()),
                                                reinterpret_cast<const uint8_t*>(b0.data()),
                                                N, K, reinterpret_cast<uint8_t*>([buf_t288 contents]));
                EXPECT(mi::TileQ4Cache::repack_tile272(reinterpret_cast<const uint8_t*>(w0.data()),
                                                       reinterpret_cast<const uint8_t*>(s0.data()),
                                                       reinterpret_cast<const uint8_t*>(b0.data()),
                                                       N, K, eb0, reinterpret_cast<uint8_t*>([buf_t272 contents])),
                       "repack_tile272 failed on eligible W0");
                mi::TileQ4Cache::repack_tile576(reinterpret_cast<const uint8_t*>(w0.data()),
                                                reinterpret_cast<const uint8_t*>(s0.data()),
                                                reinterpret_cast<const uint8_t*>(b0.data()),
                                                reinterpret_cast<const uint8_t*>(w1.data()),
                                                reinterpret_cast<const uint8_t*>(s1.data()),
                                                reinterpret_cast<const uint8_t*>(b1.data()),
                                                N, K, reinterpret_cast<uint8_t*>([buf_t576 contents]));
                EXPECT(mi::TileQ4Cache::repack_tile544(reinterpret_cast<const uint8_t*>(w0.data()),
                                                       reinterpret_cast<const uint8_t*>(s0.data()),
                                                       reinterpret_cast<const uint8_t*>(b0.data()), eb0,
                                                       reinterpret_cast<const uint8_t*>(w1.data()),
                                                       reinterpret_cast<const uint8_t*>(s1.data()),
                                                       reinterpret_cast<const uint8_t*>(b1.data()), eb1,
                                                       N, K, reinterpret_cast<uint8_t*>([buf_t544 contents])),
                       "repack_tile544 failed on eligible (W0, W1)");

                id<MTLBuffer> bx   = [dev newBufferWithLength:MAX_M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by0  = [dev newBufferWithLength:MAX_M * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by1  = [dev newBufferWithLength:MAX_M * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> byh0 = [dev newBufferWithLength:MAX_M * N * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> byh1 = [dev newBufferWithLength:MAX_M * N * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bp0  = [dev newBufferWithLength:4u * MAX_M * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bp1  = [dev newBufferWithLength:4u * MAX_M * N * 4u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                for (uint32_t i = 0; i < MAX_M * K; ++i) {
                    xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
                }

                struct QmmP { uint32_t M, N, K, add_res; };
                struct QmmSkP { uint32_t M, N, K, add_res, sk; };
                struct ArgOut { uint32_t idx; float val; };
                const std::vector<std::pair<uint32_t, uint32_t>> nk   = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}};
                const std::vector<std::pair<uint32_t, uint32_t>> nk_p = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_QUANT_SCHEME, 1u}};
                auto pso_l = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u) {
                    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_t272", lin_lib, fn, u, {});
                };
                const uint32_t exp_u0 = eb0;
                const uint32_t exp_pk = static_cast<uint32_t>(eb0) | (static_cast<uint32_t>(eb1) << 8u);

                // Linear Tile272 vs Tile288 across all 7 direct kernels (0 bit diff!)
                const uint32_t l_ms[] = {1u, 5u, 9u, 10u, 13u, 21u, 73u};
                const char* l_fns[]   = {"tfc_lin_t288_gemv1", "tfc_lin_t288_nb1", "tfc_lin_t288_m9", "tfc_lin_t288_m10",
                                         "tfc_lin_t288_nb2", "tfc_lin_t288_nb3", "tfc_lin_t288_tiled"};
                for (int ci = 0; ci < 7; ++ci) {
                    const uint32_t M = l_ms[ci];
                    id<MTLComputePipelineState> p0 = pso_l(l_fns[ci], nk);
                    id<MTLComputePipelineState> p1 = pso_l(l_fns[ci], nk_p);
                    EXPECT(p0 != nil && p1 != nil, "failed %s (t288/t272)", l_fns[ci]);
                    float* y0p = reinterpret_cast<float*>([by0 contents]);
                    float* y1p = reinterpret_cast<float*>([by1 contents]);
                    for (uint32_t i = 0; i < M * N; ++i) { y0p[i] = 0.75f; y1p[i] = 0.75f; }
                    QmmP qp{M, N, K, 1u};
                    MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                    if (ci <= 3)      grid = MTLSizeMake(N / 32u, 1, 1);
                    else if (ci == 4) grid = MTLSizeMake(N / 32u, (M + 15u) / 16u, 1);
                    else if (ci == 5) grid = MTLSizeMake(N / 16u, (M + 23u) / 24u, 1);
                    else            { grid = MTLSizeMake(N / 64u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                    id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p0];
                    [enc setBuffer:buf_t288 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:by0 offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc setComputePipelineState:p1];
                    [enc setBuffer:buf_t272 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:by1 offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc setBytes:&exp_u0 length:4 atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    EXPECT(std::memcmp(y0p, y1p, static_cast<size_t>(M) * N * 4u) == 0,
                           "%s (t272 vs t288 M=%u) NOT bit-exact!", l_fns[ci], M);
                }

                // Linear Tile272 vs Tile288 split-K partial kernels (gemv1_part, nb1_part, m9_part, m10_part, nb2_part)
                {
                    constexpr uint32_t SK2 = 2u, SK4 = 4u;
                    // gemv1_part (SK=2)
                    {
                        const std::vector<std::pair<uint32_t, uint32_t>> nksk = {
                            {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SPLIT_K, SK2}};
                        const std::vector<std::pair<uint32_t, uint32_t>> nksk_p = {
                            {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SPLIT_K, SK2}, {mi::fc::FC_QUANT_SCHEME, 1u}};
                        id<MTLComputePipelineState> p0 = pso_l("tfc_lin_t288_gemv1_part", nksk);
                        id<MTLComputePipelineState> p1 = pso_l("tfc_lin_t288_gemv1_part", nksk_p);
                        EXPECT(p0 != nil && p1 != nil, "failed gemv1_part PSOs");
                        std::memset([bp0 contents], 0, SK2 * N * 4u);
                        std::memset([bp1 contents], 0, SK2 * N * 4u);
                        id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p0];
                        [enc setBuffer:buf_t288 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bp0 offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, SK2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:p1];
                        [enc setBuffer:buf_t272 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bp1 offset:0 atIndex:2];
                        [enc setBytes:&exp_u0 length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, SK2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        EXPECT(std::memcmp([bp0 contents], [bp1 contents], SK2 * N * 4u) == 0,
                               "tfc_lin_t288_gemv1_part (t272 vs t288) NOT bit-exact!");
                    }
                    const uint32_t p_ms[] = {7u, 9u, 10u, 13u};
                    const char* p_fns[]   = {"tfc_lin_t288_nb1", "tfc_lin_t288_m9", "tfc_lin_t288_m10", "tfc_lin_t288_nb2"};
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk4 = {
                        {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SPLIT_K, SK4}};
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk4_p = {
                        {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SPLIT_K, SK4}, {mi::fc::FC_QUANT_SCHEME, 1u}};
                    for (int si = 0; si < 4; ++si) {
                        const uint32_t M = p_ms[si];
                        id<MTLComputePipelineState> p0 = pso_l(p_fns[si], nksk4);
                        id<MTLComputePipelineState> p1 = pso_l(p_fns[si], nksk4_p);
                        EXPECT(p0 != nil && p1 != nil, "failed %s (t288/t272)", p_fns[si]);
                        QmmP qp{M, N, K, 0u};
                        std::memset([bp0 contents], 0, SK4 * M * N * 4u);
                        std::memset([bp1 contents], 0, SK4 * M * N * 4u);
                        id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p0];
                        [enc setBuffer:buf_t288 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bp0 offset:0 atIndex:2];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, SK4) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:p1];
                        [enc setBuffer:buf_t272 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bp1 offset:0 atIndex:2];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc setBytes:&exp_u0 length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, SK4) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        EXPECT(std::memcmp([bp0 contents], [bp1 contents], SK4 * M * N * 4u) == 0,
                               "%s (t272 vs t288 M=%u) NOT bit-exact!", p_fns[si], M);
                    }
                }

                // SwiGLU Tile544 vs Tile576 across all 7 kernels (0 bit diff, distinct exp_base0=117, exp_base1=121!)
                {
                    const uint32_t s_ms[] = {1u, 7u, 9u, 10u, 13u, 21u, 73u};
                    const char* s_fns[]   = {"tfc_sw_t576_gemv1", "tfc_sw_t576_nb1", "tfc_sw_t576_m9", "tfc_sw_t576_m10",
                                             "tfc_sw_t576_nb2", "tfc_sw_t576_nb3", "tfc_sw_t576_tiled"};
                    for (int ci = 0; ci < 7; ++ci) {
                        const uint32_t M = s_ms[ci];
                        id<MTLComputePipelineState> p0 = pso_l(s_fns[ci], nk);
                        id<MTLComputePipelineState> p1 = pso_l(s_fns[ci], nk_p);
                        EXPECT(p0 != nil && p1 != nil, "failed %s (t576/t544)", s_fns[ci]);
                        QmmP qp{M, N, K, 0u};
                        MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                        if (ci <= 1)      grid = MTLSizeMake(N / 32u, 1, 1);
                        else if (ci <= 3) grid = MTLSizeMake(N / 16u, 1, 1);
                        else if (ci == 4) grid = MTLSizeMake(N / 16u, (M + 15u) / 16u, 1);
                        else if (ci == 5) grid = MTLSizeMake(N / 8u,  (M + 23u) / 24u, 1);
                        else            { grid = MTLSizeMake(N / 32u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                        std::memset([byh0 contents], 0, static_cast<size_t>(M) * N * 2u);
                        std::memset([byh1 contents], 0, static_cast<size_t>(M) * N * 2u);
                        id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p0];
                        [enc setBuffer:buf_t576 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:byh0 offset:0 atIndex:2];
                        if (ci > 0) [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                        [enc setComputePipelineState:p1];
                        [enc setBuffer:buf_t544 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:byh1 offset:0 atIndex:2];
                        if (ci == 0) {
                            [enc setBytes:&exp_pk length:4 atIndex:3];
                        } else {
                            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                            [enc setBytes:&exp_pk length:4 atIndex:4];
                        }
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        EXPECT(std::memcmp([byh0 contents], [byh1 contents], static_cast<size_t>(M) * N * 2u) == 0,
                               "%s (t544 vs t576 M=%u) NOT bit-exact!", s_fns[ci], M);
                    }
                }

                // LM head Tile272 vs Tile288 (tfc_head_t288_max M=5 & tfc_head_t288_max_m16 M=13, 0 bit diff on logits + argmax parts!)
                {
                    const uint32_t h_ms[] = {5u, 13u};
                    const char* h_fns[]   = {"tfc_head_t288_max", "tfc_head_t288_max_m16"};
                    id<MTLBuffer> ba0 = [dev newBufferWithLength:16u * (N / 32u) * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> ba1 = [dev newBufferWithLength:16u * (N / 32u) * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                    for (int hi = 0; hi < 2; ++hi) {
                        const uint32_t M = h_ms[hi];
                        id<MTLComputePipelineState> p0 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                            dev, "test_tfc_t272", head_lib, h_fns[hi], nk, {});
                        id<MTLComputePipelineState> p1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                            dev, "test_tfc_t272", head_lib, h_fns[hi], nk_p, {});
                        EXPECT(p0 != nil && p1 != nil, "failed %s (t288/t272)", h_fns[hi]);
                        QmmP qp{M, N, K, 0u};
                        std::memset([by0 contents], 0, static_cast<size_t>(M) * N * 4u);
                        std::memset([by1 contents], 0, static_cast<size_t>(M) * N * 4u);
                        std::memset([ba0 contents], 0, static_cast<size_t>(M) * (N / 32u) * sizeof(ArgOut));
                        std::memset([ba1 contents], 0, static_cast<size_t>(M) * (N / 32u) * sizeof(ArgOut));
                        id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p0];
                        [enc setBuffer:buf_t288 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                        [enc setBuffer:by0 offset:0 atIndex:2]; [enc setBuffer:ba0 offset:0 atIndex:3];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:p1];
                        [enc setBuffer:buf_t272 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                        [enc setBuffer:by1 offset:0 atIndex:2]; [enc setBuffer:ba1 offset:0 atIndex:3];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                        [enc setBytes:&exp_u0 length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        EXPECT(std::memcmp([by0 contents], [by1 contents], static_cast<size_t>(M) * N * 4u) == 0,
                               "%s (t272 vs t288) logits NOT bit-exact!", h_fns[hi]);
                        EXPECT(std::memcmp([ba0 contents], [ba1 contents], static_cast<size_t>(M) * (N / 32u) * sizeof(ArgOut)) == 0,
                               "%s (t272 vs t288) argmax parts NOT bit-exact!", h_fns[hi]);
                    }
                }
            }

            // 9d. TileQ4Cache::open_or_build auto-upgrade (TILE272/TILE544), fallback (TILE288/TILE576),
            //     disk-cache reopen validation, and release() registry cleanup.
            {
                namespace fs = std::filesystem;
                const std::string dir = "/tmp/mometal_tile272_ut_" + std::to_string(::getpid());
                std::error_code ec;
                fs::remove_all(dir, ec);
                fs::create_directories(dir, ec);

                constexpr uint32_t N = 64u, K = 128u, KW = K / 8u, G = K / 64u;
                struct RawTensor {
                    std::string name;
                    std::string dtype;
                    std::vector<uint64_t> shape;
                    std::vector<uint8_t> bytes;
                };
                std::vector<RawTensor> tensors;
                auto add_q4 = [&](const std::string& pfx, uint32_t eb, bool bad_span, bool bad_bias) {
                    std::vector<uint32_t> w(N * KW, 0x76543210u);
                    std::vector<uint16_t> s(N * G), b(N * G);
                    for (size_t i = 0; i < N * G; ++i) {
                        const uint32_t eo = bad_span && (i == N * G - 1u) ? 8u : static_cast<uint32_t>(i & 7u);
                        const uint16_t su = static_cast<uint16_t>(((eb + eo) << 7u) | static_cast<uint32_t>(i & 127u));
                        s[i] = su;
                        const float k = bad_bias ? 7.5f : static_cast<float>(7u + (i % 9u));
                        b[i] = bf16_rne(-k * bf16_f32(su));
                    }
                    auto push = [&](const std::string& nm, const std::string& dt, std::vector<uint64_t> sh,
                                    const void* ptr, size_t nbytes) {
                        RawTensor rt{nm, dt, std::move(sh), std::vector<uint8_t>(nbytes)};
                        std::memcpy(rt.bytes.data(), ptr, nbytes);
                        tensors.push_back(std::move(rt));
                    };
                    push(pfx + ".weight", "U32", {N, KW}, w.data(), w.size() * 4u);
                    push(pfx + ".scales", "BF16", {N, G}, s.data(), s.size() * 2u);
                    push(pfx + ".biases", "BF16", {N, G}, b.data(), b.size() * 2u);
                };
                add_q4("ok_lin",   117u, false, false);
                add_q4("ok_g",     118u, false, false);
                add_q4("ok_u",     122u, false, false);
                add_q4("bad_span", 117u, true,  false);
                add_q4("bad_bias", 117u, false, true);
                add_q4("lm_head",  119u, false, false);

                // Write a minimal valid safetensors file (8B header len + JSON header + contiguous payload).
                size_t cur_off = 0u;
                std::string hdr = "{";
                for (size_t i = 0; i < tensors.size(); ++i) {
                    if (i > 0u) hdr += ",";
                    const size_t nxt = cur_off + tensors[i].bytes.size();
                    hdr += "\"" + tensors[i].name + "\":{\"dtype\":\"" + tensors[i].dtype + "\",\"shape\":[";
                    for (size_t d = 0; d < tensors[i].shape.size(); ++d) {
                        if (d > 0u) hdr += ",";
                        hdr += std::to_string(tensors[i].shape[d]);
                    }
                    hdr += "],\"data_offsets\":[" + std::to_string(cur_off) + "," + std::to_string(nxt) + "]}";
                    cur_off = nxt;
                }
                hdr += "}";
                {
                    std::ofstream ofs(dir + "/model.safetensors", std::ios::binary);
                    const uint64_t hlen = static_cast<uint64_t>(hdr.size());
                    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
                    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
                    for (const auto& t : tensors) {
                        ofs.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
                    }
                }

                std::vector<mi::TileSpec> specs = {
                    {"L0.ok_lin",   "ok_lin",   "",     N, K, mi::TileKind::TILE288},
                    {"L0.ok_gu",    "ok_g",     "ok_u", N, K, mi::TileKind::TILE576},
                    {"L0.bad_span", "bad_span", "",     N, K, mi::TileKind::TILE288},
                    {"L0.bad_bias", "bad_bias", "",     N, K, mi::TileKind::TILE288},
                    {"lm_head",     "lm_head",  "",     N, K, mi::TileKind::TILE288},
                    {"lm_head_272", "lm_head",  "",     N, K, mi::TileKind::TILE272},
                };
                // Also verify ANE-split permuted G64 group_perm auto-upgrades to TILE544 / TILE272 with 0 bit diffs!
                mi::TileSpec sp_perm_gu{"L0.perm_gu", "ok_g", "ok_u", N, K, mi::TileKind::TILE576};
                sp_perm_gu.group_perm = {0u}; // N=64 -> 1 row-group (perm of size N/64)
                mi::TileSpec sp_perm_dn{"L0.perm_dn", "ok_lin", "", N, K, mi::TileKind::TILE288};
                sp_perm_dn.group_perm = {1u, 0u}; // K=128 -> 2 col-groups swapped (perm of size K/64)
                specs.push_back(sp_perm_gu);
                specs.push_back(sp_perm_dn);

                std::string cache_file;
                for (int pass = 0; pass < 2; ++pass) {
                    mi::TileQ4Cache tc;
                    const bool ok = tc.open_or_build(dev, dir, specs, /*prefetch_now=*/false);
                    EXPECT(ok && tc.ready(), "TileQ4Cache::open_or_build pass=%d failed", pass);
                    if (ok && tc.ready()) {
                        cache_file = tc.cache_path();
                        const mi::TileMeta m_lin  = tc.meta("L0.ok_lin");
                        const mi::TileMeta m_gu   = tc.meta("L0.ok_gu");
                        const mi::TileMeta m_span = tc.meta("L0.bad_span");
                        const mi::TileMeta m_bias = tc.meta("L0.bad_bias");
                        const mi::TileMeta m_lmh  = tc.meta("lm_head");
                        const mi::TileMeta m_lm2  = tc.meta("lm_head_272");
                        const mi::TileMeta m_pgu  = tc.meta("L0.perm_gu");
                        const mi::TileMeta m_pdn  = tc.meta("L0.perm_dn");
                        EXPECT(m_lin.kind == mi::TileKind::TILE272 && m_lin.exp_base0 == 117u,
                               "pass=%d L0.ok_lin expected TILE272/117 got kind=%u eb=%u", pass, uint32_t(m_lin.kind), m_lin.exp_base0);
                        EXPECT(m_gu.kind == mi::TileKind::TILE544 && m_gu.exp_base0 == 118u && m_gu.exp_base1 == 122u,
                               "pass=%d L0.ok_gu expected TILE544/118/122", pass);
                        EXPECT(m_span.kind == mi::TileKind::TILE288, "pass=%d L0.bad_span must fall back to TILE288", pass);
                        EXPECT(m_bias.kind == mi::TileKind::TILE288, "pass=%d L0.bad_bias must fall back to TILE288", pass);
                        EXPECT(m_lmh.kind == mi::TileKind::TILE288, "pass=%d lm_head must stay TILE288 for non-LinearExec callers", pass);
                        EXPECT(m_lm2.kind == mi::TileKind::TILE272 && m_lm2.exp_base0 == 119u,
                               "pass=%d explicit TILE272 lm_head_272 must build TILE272/119", pass);
                        EXPECT(m_pgu.kind == mi::TileKind::TILE544 && m_pgu.exp_base0 == 118u && m_pgu.exp_base1 == 122u,
                               "pass=%d permuted L0.perm_gu must auto-upgrade to TILE544/118/122", pass);
                        EXPECT(m_pdn.kind == mi::TileKind::TILE272 && m_pdn.exp_base0 == 117u,
                               "pass=%d permuted L0.perm_dn must auto-upgrade to TILE272/117", pass);

                        const mi::TensorView v_lin = tc.get("L0.ok_lin");
                        const mi::TensorView v_gu  = tc.get("L0.ok_gu");
                        const mi::TensorView v_pdn = tc.get("L0.perm_dn");
                        EXPECT(v_lin.nbytes == mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE272), "v_lin nbytes");
                        EXPECT(v_gu.nbytes  == mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE544), "v_gu nbytes");
                        EXPECT(v_pdn.nbytes == mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE272), "v_pdn nbytes");
                        mi::TileMeta reg{};
                        EXPECT(mi::TileQ4Cache::lookup_view_meta(v_lin, reg) && reg.kind == mi::TileKind::TILE272 && reg.exp_base0 == 117u,
                               "lookup_view_meta v_lin");
                        EXPECT(mi::TileQ4Cache::lookup_view_meta(v_gu, reg) && reg.kind == mi::TileKind::TILE544 &&
                               reg.exp_base0 == 118u && reg.exp_base1 == 122u, "lookup_view_meta v_gu");
                        EXPECT(mi::TileQ4Cache::lookup_view_meta(v_pdn, reg) && reg.kind == mi::TileKind::TILE272 &&
                               reg.exp_base0 == 117u, "lookup_view_meta v_pdn");
                        tc.release();
                        EXPECT(!mi::TileQ4Cache::lookup_view_meta(v_lin, reg), "lookup_view_meta must clear after release()");
                    }
                }
                if (!cache_file.empty()) fs::remove(cache_file, ec);
                fs::remove_all(dir, ec);
            }

            // 9e. Permuted group_perm Tile544 vs Tile576 and Tile272 vs Tile288 GPU 0-bit-diff parity,
            //     plus Qwen4 Tile272 GPU kernels (seg4 incl. mixed T272+T288, out_inj, hc_down, hc_up).
            {
                id<MTLLibrary> lin_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
                id<MTLLibrary> q4d_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
                id<MTLLibrary> hc_lib  = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m30.metallib");
                EXPECT(lin_lib != nil && q4d_lib != nil && hc_lib != nil, "libs required for 9e");

                struct QmmP { uint32_t M, N, K, add_res; };
                uint32_t rs = 0x51A7F00Du;
                auto rnd = [&]() -> uint32_t { rs ^= rs << 13u; rs ^= rs >> 17u; rs ^= rs << 5u; return rs; };
                auto mk_pair_tiles = [&](uint32_t N, uint32_t K, uint16_t eb,
                                         __strong id<MTLBuffer>& b288, __strong id<MTLBuffer>& b272,
                                         const uint32_t* col_perm = nullptr) {
                    const uint32_t KW = K / 8u, G = K / 64u;
                    std::vector<uint32_t> w(size_t(N) * KW);
                    std::vector<uint16_t> s(size_t(N) * G), b(size_t(N) * G);
                    for (auto& v : w) v = rnd();
                    for (size_t i = 0; i < size_t(N) * G; ++i) {
                        const uint32_t eo = rnd() & 7u;
                        const uint32_t mt = rnd() & 127u;
                        const uint16_t su = static_cast<uint16_t>(((uint32_t(eb) + eo) << 7u) | mt);
                        s[i] = su;
                        const float k = static_cast<float>(6u + (rnd() % 11u));
                        b[i] = bf16_rne(-k * bf16_f32(su));
                    }
                    b288 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE288)
                                            options:MTLResourceStorageModeShared];
                    b272 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE272)
                                            options:MTLResourceStorageModeShared];
                    mi::TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(w.data()),
                                                    reinterpret_cast<const uint8_t*>(s.data()),
                                                    reinterpret_cast<const uint8_t*>(b.data()),
                                                    N, K, reinterpret_cast<uint8_t*>([b288 contents]), col_perm);
                    const bool ok = mi::TileQ4Cache::repack_tile272(reinterpret_cast<const uint8_t*>(w.data()),
                                                                    reinterpret_cast<const uint8_t*>(s.data()),
                                                                    reinterpret_cast<const uint8_t*>(b.data()),
                                                                    N, K, eb, reinterpret_cast<uint8_t*>([b272 contents]), col_perm);
                    EXPECT(ok, "repack_tile272 failed for N=%u K=%u eb=%u", N, K, eb);
                };

                // 9e-1: Permuted Tile544 (row_group_perm) & Tile272 (col_group_perm) 0-bit-diff GPU parity.
                {
                    constexpr uint32_t N = 256u, K = 256u, M = 7u, KW = K / 8u, G = K / 64u;
                    const uint32_t row_perm[4] = {2u, 0u, 3u, 1u};
                    const uint32_t col_perm[4] = {3u, 1u, 0u, 2u};
                    id<MTLBuffer> bx = [dev newBufferWithLength:size_t(M) * K * 2u options:MTLResourceStorageModeShared];
                    __fp16* xh = reinterpret_cast<__fp16*>([bx contents]);
                    for (uint32_t i = 0; i < M * K; ++i) xh[i] = static_cast<__fp16>(-0.75f + 1.5f * ((rnd() & 1023u) / 1023.0f));

                    id<MTLBuffer> pd288 = nil, pd272 = nil;
                    mk_pair_tiles(N, K, 117u, pd288, pd272, col_perm);
                    id<MTLBuffer> by0 = [dev newBufferWithLength:size_t(M) * N * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by1 = [dev newBufferWithLength:size_t(M) * N * 4u options:MTLResourceStorageModeShared];
                    id<MTLComputePipelineState> pl0 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_9e", lin_lib, "tfc_lin_t288_nb1", {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}}, {});
                    id<MTLComputePipelineState> pl1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_9e", lin_lib, "tfc_lin_t288_nb1",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_QUANT_SCHEME, 1u}}, {});
                    QmmP qp{M, N, K, 0u}; uint32_t eb0 = 117u;
                    id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pl0];
                    [enc setBuffer:pd288 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:by0 offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pl1];
                    [enc setBuffer:pd272 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:by1 offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3]; [enc setBytes:&eb0 length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    EXPECT(std::memcmp([by0 contents], [by1 contents], size_t(M) * N * 4u) == 0,
                           "permuted col_group_perm Tile272 vs Tile288 NOT bit-exact!");

                    std::vector<uint32_t> wg(N * KW), wu(N * KW);
                    std::vector<uint16_t> sg(N * G), bg(N * G), su(N * G), bu(N * G);
                    for (auto& v : wg) v = rnd();
                    for (auto& v : wu) v = rnd();
                    for (size_t i = 0; i < N * G; ++i) {
                        sg[i] = static_cast<uint16_t>(((118u + (rnd() & 7u)) << 7u) | (rnd() & 127u));
                        bg[i] = bf16_rne(-float(6u + (rnd() % 11u)) * bf16_f32(sg[i]));
                        su[i] = static_cast<uint16_t>(((121u + (rnd() & 7u)) << 7u) | (rnd() & 127u));
                        bu[i] = bf16_rne(-float(6u + (rnd() % 11u)) * bf16_f32(su[i]));
                    }
                    id<MTLBuffer> p576 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE576)
                                                          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> p544 = [dev newBufferWithLength:mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE544)
                                                          options:MTLResourceStorageModeShared];
                    mi::TileQ4Cache::repack_tile576(reinterpret_cast<const uint8_t*>(wg.data()),
                                                    reinterpret_cast<const uint8_t*>(sg.data()),
                                                    reinterpret_cast<const uint8_t*>(bg.data()),
                                                    reinterpret_cast<const uint8_t*>(wu.data()),
                                                    reinterpret_cast<const uint8_t*>(su.data()),
                                                    reinterpret_cast<const uint8_t*>(bu.data()),
                                                    N, K, reinterpret_cast<uint8_t*>([p576 contents]), row_perm);
                    EXPECT(mi::TileQ4Cache::repack_tile544(reinterpret_cast<const uint8_t*>(wg.data()),
                                                           reinterpret_cast<const uint8_t*>(sg.data()),
                                                           reinterpret_cast<const uint8_t*>(bg.data()), 118u,
                                                           reinterpret_cast<const uint8_t*>(wu.data()),
                                                           reinterpret_cast<const uint8_t*>(su.data()),
                                                           reinterpret_cast<const uint8_t*>(bu.data()), 121u,
                                                           N, K, reinterpret_cast<uint8_t*>([p544 contents]), row_perm),
                           "permuted repack_tile544 failed");
                    id<MTLBuffer> bh0 = [dev newBufferWithLength:size_t(M) * N * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bh1 = [dev newBufferWithLength:size_t(M) * N * 2u options:MTLResourceStorageModeShared];
                    id<MTLComputePipelineState> ps0 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_9e", lin_lib, "tfc_sw_t576_nb1", {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}}, {});
                    id<MTLComputePipelineState> ps1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_9e", lin_lib, "tfc_sw_t576_nb1",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_QUANT_SCHEME, 1u}}, {});
                    uint32_t epk = 118u | (121u << 8u);
                    cb = [shared_q commandBuffer]; enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps0];
                    [enc setBuffer:p576 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bh0 offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:ps1];
                    [enc setBuffer:p544 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bh1 offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3]; [enc setBytes:&epk length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    EXPECT(std::memcmp([bh0 contents], [bh1 contents], size_t(M) * N * 2u) == 0,
                           "permuted row_group_perm Tile544 vs Tile576 NOT bit-exact!");
                }

                // 9e-2: Qwen4 Tile272 GPU kernels (seg4 all-T272 + mixed T272/T288, out_inj, hc_down, hc_up) memcmp == 0.
                for (uint32_t M : {7u, 13u}) {
                    const bool is16 = (M > 8u);
                    // seg4 (all-T272 AND mixed seg0/2=T272, seg1/3=T288)
                    {
                        constexpr uint32_t K = 256u, N0 = 128u, N1 = 64u, N2 = 64u, N3 = 32u, NT = N0 + N1 + N2 + N3;
                        id<MTLBuffer> w288[4], w272[4];
                        const uint16_t ebs[4] = {116u, 118u, 120u, 122u};
                        const uint32_t ns[4] = {N0, N1, N2, N3};
                        for (int s = 0; s < 4; ++s) mk_pair_tiles(ns[s], K, ebs[s], w288[s], w272[s]);
                        id<MTLBuffer> bx = [dev newBufferWithLength:size_t(M) * K * 2u options:MTLResourceStorageModeShared];
                        __fp16* xh = reinterpret_cast<__fp16*>([bx contents]);
                        for (uint32_t i = 0; i < M * K; ++i) xh[i] = static_cast<__fp16>(-0.5f + ((rnd() & 1023u) / 1023.0f));
                        id<MTLBuffer> o0[4], o1[4], o2[4];
                        for (int s = 0; s < 4; ++s) {
                            o0[s] = [dev newBufferWithLength:size_t(M) * ns[s] * 4u options:MTLResourceStorageModeShared];
                            o1[s] = [dev newBufferWithLength:size_t(M) * ns[s] * 4u options:MTLResourceStorageModeShared];
                            o2[s] = [dev newBufferWithLength:size_t(M) * ns[s] * 4u options:MTLResourceStorageModeShared];
                        }
                        const std::vector<std::pair<uint32_t, uint32_t>> sc = {
                            {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SEG_N0, N0}, {mi::fc::FC_SEG_N1, N1},
                            {mi::fc::FC_SEG_N2, N2}, {mi::fc::FC_SEG_N3, N3}};
                        auto sc272 = sc; sc272.emplace_back(mi::fc::FC_QUANT_SCHEME, 1u);
                        const char* fn = is16 ? "tfc_q4d_seg4_t288_m16_tn4" : "tfc_q4d_seg4_t288_m8_tn4";
                        id<MTLComputePipelineState> p0 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", q4d_lib, fn, sc, {});
                        id<MTLComputePipelineState> p1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", q4d_lib, fn, sc272, {});
                        EXPECT(p0 != nil && p1 != nil, "seg4 PSOs M=%u", M);
                        QmmP qp{M, NT, K, 0u};
                        const uint32_t eb_all[4] = {ebs[0], ebs[1], ebs[2], ebs[3]};
                        const uint32_t eb_mix[4] = {ebs[0], 0u, ebs[2], 0u};
                        id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p0];
                        for (int s = 0; s < 4; ++s) [enc setBuffer:w288[s] offset:0 atIndex:s];
                        [enc setBuffer:bx offset:0 atIndex:4];
                        for (int s = 0; s < 4; ++s) [enc setBuffer:o0[s] offset:0 atIndex:5 + s];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(NT / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:p1];
                        for (int s = 0; s < 4; ++s) [enc setBuffer:w272[s] offset:0 atIndex:s];
                        [enc setBuffer:bx offset:0 atIndex:4];
                        for (int s = 0; s < 4; ++s) [enc setBuffer:o1[s] offset:0 atIndex:5 + s];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                        [enc setBytes:eb_all length:sizeof(eb_all) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(NT / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:w272[0] offset:0 atIndex:0]; [enc setBuffer:w288[1] offset:0 atIndex:1];
                        [enc setBuffer:w272[2] offset:0 atIndex:2]; [enc setBuffer:w288[3] offset:0 atIndex:3];
                        for (int s = 0; s < 4; ++s) [enc setBuffer:o2[s] offset:0 atIndex:5 + s];
                        [enc setBytes:eb_mix length:sizeof(eb_mix) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(NT / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        for (int s = 0; s < 4; ++s) {
                            EXPECT(std::memcmp([o0[s] contents], [o1[s] contents], size_t(M) * ns[s] * 4u) == 0,
                                   "seg4 all-T272 vs T288 seg=%d M=%u NOT bit-exact!", s, M);
                            EXPECT(std::memcmp([o0[s] contents], [o2[s] contents], size_t(M) * ns[s] * 4u) == 0,
                                   "seg4 mixed T272/T288 seg=%d M=%u NOT bit-exact!", s, M);
                        }
                    }
                    // out_inj
                    {
                        constexpr uint32_t N = 128u, K = 256u, HC = 4u;
                        id<MTLBuffer> w288 = nil, w272 = nil;
                        mk_pair_tiles(N, K, 118u, w288, w272);
                        id<MTLBuffer> bx = [dev newBufferWithLength:size_t(M) * K * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> binj = [dev newBufferWithLength:size_t(M) * HC * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by0 = [dev newBufferWithLength:size_t(M) * N * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by1 = [dev newBufferWithLength:size_t(M) * N * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bh0 = [dev newBufferWithLength:size_t(M) * HC * N * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bh1 = [dev newBufferWithLength:size_t(M) * HC * N * 4u options:MTLResourceStorageModeShared];
                        __fp16* xh = reinterpret_cast<__fp16*>([bx contents]);
                        for (uint32_t i = 0; i < M * K; ++i) xh[i] = static_cast<__fp16>(-0.5f + ((rnd() & 1023u) / 1023.0f));
                        float* ip = reinterpret_cast<float*>([binj contents]);
                        for (uint32_t i = 0; i < M * HC; ++i) ip[i] = 0.25f + ((rnd() & 255u) / 255.0f);
                        float* h0p = reinterpret_cast<float*>([bh0 contents]);
                        float* h1p = reinterpret_cast<float*>([bh1 contents]);
                        for (uint32_t i = 0; i < M * HC * N; ++i) { h0p[i] = h1p[i] = -1.0f + 2.0f * ((rnd() & 1023u) / 1023.0f); }
                        const char* fn = is16 ? "tfc_q4d_out_inj_t288_m16_tn1" : "tfc_q4d_out_inj_t288_m8_tn1";
                        const std::vector<std::pair<uint32_t, uint32_t>> ic = {
                            {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_HC_BRANCHES, HC}};
                        auto ic272 = ic; ic272.emplace_back(mi::fc::FC_QUANT_SCHEME, 1u);
                        id<MTLComputePipelineState> p0 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", q4d_lib, fn, ic, {});
                        id<MTLComputePipelineState> p1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", q4d_lib, fn, ic272, {});
                        QmmP qp{M, N, K, 0u}; uint32_t eb = 118u;
                        id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p0];
                        [enc setBuffer:w288 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                        [enc setBuffer:by0 offset:0 atIndex:2]; [enc setBuffer:bh0 offset:0 atIndex:3]; [enc setBuffer:binj offset:0 atIndex:4];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:p1];
                        [enc setBuffer:w272 offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                        [enc setBuffer:by1 offset:0 atIndex:2]; [enc setBuffer:bh1 offset:0 atIndex:3]; [enc setBuffer:binj offset:0 atIndex:4];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:5]; [enc setBytes:&eb length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        EXPECT(std::memcmp([by0 contents], [by1 contents], size_t(M) * N * 4u) == 0, "out_inj y T272 M=%u NOT bit-exact!", M);
                        EXPECT(std::memcmp([bh0 contents], [bh1 contents], size_t(M) * HC * N * 4u) == 0, "out_inj h T272 M=%u NOT bit-exact!", M);
                    }
                    // hc_down (N = R + HC = 68 non-multiple of 8/32!) & hc_up
                    {
                        constexpr uint32_t D = 256u, HC = 4u, R = 64u, K = HC * D, N_DN = R + HC;
                        constexpr float eps = 1e-6f;
                        id<MTLBuffer> wd288 = nil, wd272 = nil, wu288 = nil, wu272 = nil;
                        mk_pair_tiles(N_DN, K, 116u, wd288, wd272);
                        mk_pair_tiles(K, R, 119u, wu288, wu272);
                        id<MTLBuffer> bh = [dev newBufferWithLength:size_t(M) * K * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bwn = [dev newBufferWithLength:K * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> ba0 = [dev newBufferWithLength:size_t(M) * R * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> ba1 = [dev newBufferWithLength:size_t(M) * R * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bi0 = [dev newBufferWithLength:size_t(M) * HC * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bi1 = [dev newBufferWithLength:size_t(M) * HC * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> br0 = [dev newBufferWithLength:size_t(M) * HC * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> br1 = [dev newBufferWithLength:size_t(M) * HC * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bx0 = [dev newBufferWithLength:size_t(M) * D * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bx1 = [dev newBufferWithLength:size_t(M) * D * 2u options:MTLResourceStorageModeShared];
                        float* hp = reinterpret_cast<float*>([bh contents]);
                        uint16_t* wnp = reinterpret_cast<uint16_t*>([bwn contents]);
                        for (uint32_t i = 0; i < M * K; ++i) hp[i] = -3.0f + 6.0f * ((rnd() & 1023u) / 1023.0f);
                        for (uint32_t i = 0; i < K; ++i) wnp[i] = bf16_rne(0.5f + ((rnd() & 255u) / 255.0f));
                        const std::vector<std::pair<uint32_t, uint32_t>> hcc = {
                            {mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}};
                        auto hcc272 = hcc; hcc272.emplace_back(mi::fc::FC_QUANT_SCHEME, 1u);
                        const char* fdn = is16 ? "tfc_hc_down_t288_m16" : "tfc_hc_down_t288_m8";
                        const char* fup = is16 ? "tfc_hc_up_t288_m16_ks4_hc4" : "tfc_hc_up_t288_m8_ks4_hc4";
                        id<MTLComputePipelineState> pd0 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", hc_lib, fdn, hcc, {{mi::fc::FC_ADD_RESIDUAL, true}});
                        id<MTLComputePipelineState> pd1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", hc_lib, fdn, hcc272, {{mi::fc::FC_ADD_RESIDUAL, true}});
                        id<MTLComputePipelineState> pu0 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", hc_lib, fup, hcc, {});
                        id<MTLComputePipelineState> pu1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_9e", hc_lib, fup, hcc272, {});
                        uint32_t m_a = M, ebd = 116u, ebu = 119u; float eps_a = eps;
                        id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pd0];
                        [enc setBuffer:wd288 offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1]; [enc setBuffer:bwn offset:0 atIndex:2];
                        [enc setBuffer:ba0 offset:0 atIndex:3]; [enc setBuffer:bi0 offset:0 atIndex:4]; [enc setBuffer:br0 offset:0 atIndex:5];
                        [enc setBytes:&m_a length:4 atIndex:6]; [enc setBytes:&eps_a length:4 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((N_DN + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        [enc setComputePipelineState:pu0];
                        [enc setBuffer:wu288 offset:0 atIndex:0]; [enc setBuffer:ba0 offset:0 atIndex:1]; [enc setBuffer:bh offset:0 atIndex:2];
                        [enc setBuffer:bwn offset:0 atIndex:3]; [enc setBuffer:br0 offset:0 atIndex:4]; [enc setBuffer:bx0 offset:0 atIndex:5];
                        [enc setBytes:&m_a length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:pd1];
                        [enc setBuffer:wd272 offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1]; [enc setBuffer:bwn offset:0 atIndex:2];
                        [enc setBuffer:ba1 offset:0 atIndex:3]; [enc setBuffer:bi1 offset:0 atIndex:4]; [enc setBuffer:br1 offset:0 atIndex:5];
                        [enc setBytes:&m_a length:4 atIndex:6]; [enc setBytes:&eps_a length:4 atIndex:7]; [enc setBytes:&ebd length:4 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((N_DN + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        [enc setComputePipelineState:pu1];
                        [enc setBuffer:wu272 offset:0 atIndex:0]; [enc setBuffer:ba1 offset:0 atIndex:1]; [enc setBuffer:bh offset:0 atIndex:2];
                        [enc setBuffer:bwn offset:0 atIndex:3]; [enc setBuffer:br1 offset:0 atIndex:4]; [enc setBuffer:bx1 offset:0 atIndex:5];
                        [enc setBytes:&m_a length:4 atIndex:6]; [enc setBytes:&ebu length:4 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        EXPECT(std::memcmp([ba0 contents], [ba1 contents], size_t(M) * R * 2u) == 0, "hc_down a T272 M=%u NOT bit-exact!", M);
                        EXPECT(std::memcmp([bi0 contents], [bi1 contents], size_t(M) * HC * 4u) == 0, "hc_down inj T272 M=%u NOT bit-exact!", M);
                        EXPECT(std::memcmp([bx0 contents], [bx1 contents], size_t(M) * D * 2u) == 0, "hc_up x T272 M=%u NOT bit-exact!", M);
                    }
                }
            }

            std::printf("test_tfc_shaders: Tile272/Tile544 bit-exact codec + permuted group_perm + Qwen4 seg4/out_inj/hc (memcmp==0) + TileQ4Cache auto-upgrade OK\n");
        }

        // 10. Exact FP32 GDN Tree-WY (FC_GDN_STATE_BF16=false, FC_GATE_SIGMOID=true) + non-contiguous commit + fused prev commit
        //     on branching M=8 trees vs exact sequential CPU FP64/FP32 reference.
        {
            id<MTLLibrary> gdn_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_gdn_m30.metallib");
            EXPECT(gdn_lib != nil, "tfc_gdn_m30.metallib required for Test 10");
            if (gdn_lib != nil) {
                constexpr uint32_t HK = 2u, HV = 4u, DK = 128u, DV = 128u, KEY = HK * DK, C = 2u * KEY + HV * DV;
                constexpr uint32_t M = 8u;
                const int32_t parents[8] = {-1, 0, 1, 2, 0, 4, 1, 6}; // spine 0-1-2-3, fork 0-4-5, fork 0-1-6-7
                const uint32_t win_path[3] = {0u, 4u, 5u};            // non-contiguous off-spine winner!

                struct GdnPrepRt { uint32_t M, Hk, Dk, Hv, C; float eps; };
                struct GdnTreeTp {
                    uint32_t is_tree, n_nodes, mask_base_pos, pad0;
                    uint32_t mask[16];
                    uint32_t depth[16];
                    int32_t parent[16];
                    int32_t gdn_load[16];
                    int32_t gdn_save[16];
                };
                struct GdnWyP {
                    uint32_t M, Hk, Hv, Dk, Dv, v_stride, v_offset, slot_base, out_base, pad0, pad1, pad2;
                    int32_t parent[8];
                    uint32_t mask[8];
                };
                struct GdnPrevConv { uint32_t prev_len, p0, p1, p2; uint32_t prev_path[8]; };
                struct GdnFusedCommit { uint32_t prev_len, sr_salt; float norm_eps; uint32_t p0; uint32_t prev_path[8]; };
                struct GdnCommitRt { uint32_t len, Hk, Hv, Dk, Dv, k_sb, u_sb, sr_salt; uint16_t path[192]; };

                const std::vector<std::pair<uint32_t, uint32_t>> gu = {
                    {mi::fc::FC_GDN_HK, HK}, {mi::fc::FC_GDN_HV, HV}, {mi::fc::FC_HEAD_DIM, DV}};
                id<MTLComputePipelineState> p_pre   = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_gdn_f32", gdn_lib, "tfc_gdn_prework_tree", gu, {{mi::fc::FC_ADD_RESIDUAL, false}});
                id<MTLComputePipelineState> p_prec  = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_gdn_f32", gdn_lib, "tfc_gdn_prework_tree", gu, {{mi::fc::FC_ADD_RESIDUAL, true}});
                id<MTLComputePipelineState> p_wy    = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_gdn_f32", gdn_lib, "tfc_gdn_tree_wy_verify_norm_m8", gu,
                    {{mi::fc::FC_GATE_SIGMOID, true}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_GDN_STATE_BF16, false}});
                id<MTLComputePipelineState> p_wyc   = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_gdn_f32", gdn_lib, "tfc_gdn_tree_wy_verify_norm_m8", gu,
                    {{mi::fc::FC_GATE_SIGMOID, true}, {mi::fc::FC_ADD_RESIDUAL, true}, {mi::fc::FC_GDN_STATE_BF16, false}});
                id<MTLComputePipelineState> p_com   = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_gdn_f32", gdn_lib, "tfc_gdn_tree_wy_commit", gu, {{mi::fc::FC_GDN_STATE_BF16, false}});
                EXPECT(p_pre != nil && p_prec != nil && p_wy != nil && p_wyc != nil && p_com != nil, "FP32 GDN Tree-WY PSOs");

                uint32_t rs = 0x71E3D001u;
                auto rndf = [&](float lo, float hi) -> float {
                    rs ^= rs << 13u; rs ^= rs >> 17u; rs ^= rs << 5u;
                    return lo + (hi - lo) * (static_cast<float>(rs & 0xFFFFu) / 65535.0f);
                };
                auto f2bf = [](float f) -> uint16_t {
                    uint32_t u = 0; std::memcpy(&u, &f, 4);
                    u += 0x7FFFu + ((u >> 16u) & 1u);
                    return static_cast<uint16_t>(u >> 16u);
                };
                auto bf2f = [](uint16_t b) -> float {
                    uint32_t u = static_cast<uint32_t>(b) << 16u;
                    float f = 0; std::memcpy(&f, &u, 4); return f;
                };
                auto silu_f = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
                auto sig_f  = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
                auto sp_f   = [](float x) -> float { return x > 20.0f ? x : std::log1p(std::exp(x)); };

                auto mkbuf = [&](size_t bytes) {
                    return [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
                };
                id<MTLBuffer> b_qkv[2] = {mkbuf(M * C * 4u), mkbuf(M * C * 4u)};
                id<MTLBuffer> b_cw     = mkbuf(C * 4u * 2u);
                id<MTLBuffer> b_cs[2]  = {mkbuf(3u * C * 4u), mkbuf(3u * C * 4u)};
                id<MTLBuffer> b_qkvc   = mkbuf(M * C * 4u);
                id<MTLBuffer> b_q      = mkbuf(M * KEY * 4u);
                id<MTLBuffer> b_k[2]   = {mkbuf(M * KEY * 4u), mkbuf(M * KEY * 4u)};
                id<MTLBuffer> b_u[2]   = {mkbuf(M * HV * DV * 4u), mkbuf(M * HV * DV * 4u)};
                id<MTLBuffer> b_gm[2]  = {mkbuf(M * HV * 8u), mkbuf(M * HV * 8u)};
                id<MTLBuffer> b_a      = mkbuf(M * HV * 4u);
                id<MTLBuffer> b_b      = mkbuf(M * HV * 4u);
                id<MTLBuffer> b_alog   = mkbuf(HV * 2u);
                id<MTLBuffer> b_dtb    = mkbuf(HV * 2u);
                id<MTLBuffer> b_g      = mkbuf(M * HV * 4u);
                id<MTLBuffer> b_beta   = mkbuf(M * HV * 4u);
                id<MTLBuffer> b_ssm    = mkbuf(HV * DV * DK * 4u);
                id<MTLBuffer> b_z[2]   = {mkbuf(M * HV * DV * 4u), mkbuf(M * HV * DV * 4u)};
                id<MTLBuffer> b_nw     = mkbuf(DV * 2u);
                id<MTLBuffer> b_out    = mkbuf(M * HV * DV * 2u);
                id<MTLBuffer> b_dum    = mkbuf(256u);

                uint16_t* cwp = reinterpret_cast<uint16_t*>([b_cw contents]);
                uint16_t* alp = reinterpret_cast<uint16_t*>([b_alog contents]);
                uint16_t* dtp = reinterpret_cast<uint16_t*>([b_dtb contents]);
                uint16_t* nwp = reinterpret_cast<uint16_t*>([b_nw contents]);
                for (uint32_t i = 0; i < C * 4u; ++i) cwp[i] = f2bf(rndf(-0.3f, 0.3f));
                for (uint32_t i = 0; i < HV; ++i) { alp[i] = f2bf(rndf(-2.0f, -0.5f)); dtp[i] = f2bf(rndf(-1.0f, 0.5f)); }
                for (uint32_t i = 0; i < DV; ++i) nwp[i] = f2bf(rndf(0.5f, 1.5f));
                float* cs0 = reinterpret_cast<float*>([b_cs[0] contents]);
                for (uint32_t i = 0; i < 3u * C; ++i) cs0[i] = rndf(-0.4f, 0.4f);
                float* ssm0 = reinterpret_cast<float*>([b_ssm contents]);
                for (uint32_t i = 0; i < HV * DV * DK; ++i) ssm0[i] = rndf(-0.2f, 0.2f);
                for (int r = 0; r < 2; ++r) {
                    float* qp = reinterpret_cast<float*>([b_qkv[r] contents]);
                    float* zp = reinterpret_cast<float*>([b_z[r] contents]);
                    for (uint32_t i = 0; i < M * C; ++i) qp[i] = rndf(-0.5f, 0.5f);
                    for (uint32_t i = 0; i < M * HV * DV; ++i) zp[i] = rndf(-1.0f, 1.0f);
                }
                std::vector<float> a_r[2], b_r[2];
                for (int r = 0; r < 2; ++r) {
                    a_r[r].resize(M * HV); b_r[r].resize(M * HV);
                    for (uint32_t i = 0; i < M * HV; ++i) { a_r[r][i] = rndf(-0.8f, 0.8f); b_r[r][i] = rndf(-0.8f, 0.8f); }
                }

                // CPU reference stepping along a root-to-node chain in FP64 -> FP32.
                std::vector<float> cpu_cs(cs0, cs0 + 3u * C);
                std::vector<float> cpu_ssm(ssm0, ssm0 + HV * DV * DK);
                auto cpu_eval_node = [&](const std::vector<float>& base_cs, const std::vector<float>& base_ssm,
                                         const float* qkv_all, const float* a_all, const float* b_all, const float* z_all,
                                         const std::vector<uint32_t>& chain,
                                         std::vector<float>& out_y, std::vector<float>& out_cs, std::vector<float>& out_ssm) {
                    out_cs = base_cs;
                    out_ssm = base_ssm;
                    out_y.assign(HV * DV, 0.0f);
                    for (uint32_t idx : chain) {
                        std::vector<float> qc(C);
                        for (uint32_t c = 0; c < C; ++c) {
                            const float s = out_cs[0u * C + c] * bf2f(cwp[c * 4u + 0u])
                                          + out_cs[1u * C + c] * bf2f(cwp[c * 4u + 1u])
                                          + out_cs[2u * C + c] * bf2f(cwp[c * 4u + 2u])
                                          + qkv_all[idx * C + c] * bf2f(cwp[c * 4u + 3u]);
                            qc[c] = silu_f(s);
                            out_cs[0u * C + c] = out_cs[1u * C + c];
                            out_cs[1u * C + c] = out_cs[2u * C + c];
                            out_cs[2u * C + c] = qkv_all[idx * C + c];
                        }
                        std::vector<float> qn(KEY), kn(KEY);
                        for (uint32_t hk = 0; hk < HK; ++hk) {
                            double sqq = 0.0, sqk = 0.0;
                            for (uint32_t d = 0; d < DK; ++d) {
                                sqq += double(qc[hk * DK + d]) * qc[hk * DK + d];
                                sqk += double(qc[KEY + hk * DK + d]) * qc[KEY + hk * DK + d];
                            }
                            const float mq = float(1.0 / std::sqrt(sqq + 1e-6)) / std::sqrt(float(DK));
                            const float mk = float(1.0 / std::sqrt(sqk + 1e-6));
                            for (uint32_t d = 0; d < DK; ++d) {
                                qn[hk * DK + d] = qc[hk * DK + d] * mq;
                                kn[hk * DK + d] = qc[KEY + hk * DK + d] * mk;
                            }
                        }
                        for (uint32_t hv = 0; hv < HV; ++hv) {
                            const uint32_t hk = hv / (HV / HK);
                            const float g = std::exp(-std::exp(bf2f(alp[hv])) * sp_f(a_all[idx * HV + hv] + bf2f(dtp[hv])));
                            const float beta = sig_f(b_all[idx * HV + hv]);
                            float yv[DV];
                            double sq = 0.0;
                            for (uint32_t dv = 0; dv < DV; ++dv) {
                                float* st = out_ssm.data() + (hv * DV + dv) * DK;
                                double sk = 0.0;
                                for (uint32_t dk = 0; dk < DK; ++dk) { st[dk] *= g; sk += double(st[dk]) * kn[hk * DK + dk]; }
                                const float delta = (qc[2u * KEY + hv * DV + dv] - float(sk)) * beta;
                                double sy = 0.0;
                                for (uint32_t dk = 0; dk < DK; ++dk) { st[dk] += delta * kn[hk * DK + dk]; sy += double(st[dk]) * qn[hk * DK + dk]; }
                                yv[dv] = float(sy);
                                sq += sy * sy;
                            }
                            const float ir = float(1.0 / std::sqrt(sq / double(DV) + 1e-6));
                            for (uint32_t dv = 0; dv < DV; ++dv) {
                                out_y[hv * DV + dv] = yv[dv] * ir * bf2f(nwp[dv]) * sig_f(z_all[(idx * HV + hv) * DV + dv]);
                            }
                        }
                    }
                };

                GdnTreeTp tp{}; tp.is_tree = 1u; tp.n_nodes = M;
                GdnWyP wyp{}; wyp.M = M; wyp.Hk = HK; wyp.Hv = HV; wyp.Dk = DK; wyp.Dv = DV;
                wyp.v_stride = C; wyp.v_offset = 2u * KEY;
                for (uint32_t t = 0; t < M; ++t) { tp.parent[t] = parents[t]; wyp.parent[t] = parents[t]; }
                GdnPrepRt pp{M, HK, DK, HV, C, 1e-6f / float(DK)};
                GdnFusedCommit fcp{}; fcp.norm_eps = 1e-6f;

                // Round 0: verify branching M=8 tree (non-fused)
                std::memcpy([b_a contents], a_r[0].data(), M * HV * 4u);
                std::memcpy([b_b contents], b_r[0].data(), M * HV * 4u);
                id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_pre];
                [enc setBuffer:b_qkv[0] offset:0 atIndex:0]; [enc setBuffer:b_cw offset:0 atIndex:1];
                [enc setBuffer:b_cs[0] offset:0 atIndex:2]; [enc setBuffer:b_cs[0] offset:0 atIndex:3];
                [enc setBuffer:b_qkvc offset:0 atIndex:4]; [enc setBuffer:b_q offset:0 atIndex:5];
                [enc setBuffer:b_k[0] offset:0 atIndex:6]; [enc setBuffer:b_a offset:0 atIndex:7];
                [enc setBuffer:b_b offset:0 atIndex:8]; [enc setBuffer:b_alog offset:0 atIndex:9];
                [enc setBuffer:b_dtb offset:0 atIndex:10]; [enc setBuffer:b_g offset:0 atIndex:11];
                [enc setBuffer:b_beta offset:0 atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13]; [enc setBytes:&tp length:sizeof(tp) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(2u * HK + HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_wy];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k[0] offset:0 atIndex:1];
                [enc setBuffer:b_qkvc offset:0 atIndex:2]; [enc setBuffer:b_g offset:0 atIndex:3];
                [enc setBuffer:b_beta offset:0 atIndex:4]; [enc setBuffer:b_ssm offset:0 atIndex:5];
                [enc setBuffer:b_z[0] offset:0 atIndex:6]; [enc setBuffer:b_nw offset:0 atIndex:7];
                [enc setBuffer:b_out offset:0 atIndex:8]; [enc setBytes:&wyp length:sizeof(wyp) atIndex:9];
                [enc setBuffer:b_u[0] offset:0 atIndex:10]; [enc setBuffer:b_gm[0] offset:0 atIndex:11];
                [enc setBuffer:b_dum offset:0 atIndex:12]; [enc setBuffer:b_dum offset:0 atIndex:13];
                [enc setBuffer:b_dum offset:0 atIndex:14]; [enc setBytes:&fcp length:sizeof(fcp) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(1, HV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const __fp16* go0 = reinterpret_cast<const __fp16*>([b_out contents]);
                float r0_max_err = 0.0f;
                for (uint32_t t = 0; t < M; ++t) {
                    std::vector<uint32_t> chain;
                    for (int32_t c = static_cast<int32_t>(t); c >= 0; c = parents[c]) chain.push_back(static_cast<uint32_t>(c));
                    std::reverse(chain.begin(), chain.end());
                    std::vector<float> ry, rcs, rssm;
                    cpu_eval_node(cpu_cs, cpu_ssm, reinterpret_cast<const float*>([b_qkv[0] contents]),
                                  a_r[0].data(), b_r[0].data(), reinterpret_cast<const float*>([b_z[0] contents]),
                                  chain, ry, rcs, rssm);
                    for (uint32_t i = 0; i < HV * DV; ++i)
                        r0_max_err = std::max(r0_max_err, std::fabs(float(go0[t * HV * DV + i]) - ry[i]));
                }
                EXPECT(r0_max_err < 2e-3f, "FP32 GDN Tree-WY round 0 max_err=%.5f", r0_max_err);

                // Round 1: FUSED commit of non-contiguous winning path {0, 4, 5} from Round 0 + verify Round 1 branching tree!
                std::vector<float> dummy_y, cpu_cs1, cpu_ssm1;
                cpu_eval_node(cpu_cs, cpu_ssm, reinterpret_cast<const float*>([b_qkv[0] contents]),
                              a_r[0].data(), b_r[0].data(), reinterpret_cast<const float*>([b_z[0] contents]),
                              {0u, 4u, 5u}, dummy_y, cpu_cs1, cpu_ssm1);

                GdnPrevConv pcp{}; pcp.prev_len = 3u;
                fcp.prev_len = 3u;
                for (uint32_t j = 0; j < 3u; ++j) { pcp.prev_path[j] = win_path[j]; fcp.prev_path[j] = win_path[j]; }
                std::memcpy([b_a contents], a_r[1].data(), M * HV * 4u);
                std::memcpy([b_b contents], b_r[1].data(), M * HV * 4u);
                cb = [shared_q commandBuffer]; enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_prec];
                [enc setBuffer:b_qkv[1] offset:0 atIndex:0]; [enc setBuffer:b_cw offset:0 atIndex:1];
                [enc setBuffer:b_cs[0] offset:0 atIndex:2]; [enc setBuffer:b_cs[1] offset:0 atIndex:3];
                [enc setBuffer:b_qkvc offset:0 atIndex:4]; [enc setBuffer:b_q offset:0 atIndex:5];
                [enc setBuffer:b_k[1] offset:0 atIndex:6]; [enc setBuffer:b_a offset:0 atIndex:7];
                [enc setBuffer:b_b offset:0 atIndex:8]; [enc setBuffer:b_alog offset:0 atIndex:9];
                [enc setBuffer:b_dtb offset:0 atIndex:10]; [enc setBuffer:b_g offset:0 atIndex:11];
                [enc setBuffer:b_beta offset:0 atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13]; [enc setBytes:&tp length:sizeof(tp) atIndex:14];
                [enc setBuffer:b_qkv[0] offset:0 atIndex:15]; [enc setBytes:&pcp length:sizeof(pcp) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(2u * HK + HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_wyc];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k[1] offset:0 atIndex:1];
                [enc setBuffer:b_qkvc offset:0 atIndex:2]; [enc setBuffer:b_g offset:0 atIndex:3];
                [enc setBuffer:b_beta offset:0 atIndex:4]; [enc setBuffer:b_ssm offset:0 atIndex:5];
                [enc setBuffer:b_z[1] offset:0 atIndex:6]; [enc setBuffer:b_nw offset:0 atIndex:7];
                [enc setBuffer:b_out offset:0 atIndex:8]; [enc setBytes:&wyp length:sizeof(wyp) atIndex:9];
                [enc setBuffer:b_u[1] offset:0 atIndex:10]; [enc setBuffer:b_gm[1] offset:0 atIndex:11];
                [enc setBuffer:b_k[0] offset:0 atIndex:12]; [enc setBuffer:b_u[0] offset:0 atIndex:13];
                [enc setBuffer:b_gm[0] offset:0 atIndex:14]; [enc setBytes:&fcp length:sizeof(fcp) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(1, HV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                float cs_err = 0.0f, ssm_err = 0.0f, r1_max_err = 0.0f;
                const float* gpu_cs1 = reinterpret_cast<const float*>([b_cs[1] contents]);
                const float* gpu_ssm1 = reinterpret_cast<const float*>([b_ssm contents]);
                for (uint32_t i = 0; i < 3u * C; ++i) cs_err = std::max(cs_err, std::fabs(gpu_cs1[i] - cpu_cs1[i]));
                for (uint32_t i = 0; i < HV * DV * DK; ++i) ssm_err = std::max(ssm_err, std::fabs(gpu_ssm1[i] - cpu_ssm1[i]));
                for (uint32_t t = 0; t < M; ++t) {
                    std::vector<uint32_t> chain;
                    for (int32_t c = static_cast<int32_t>(t); c >= 0; c = parents[c]) chain.push_back(static_cast<uint32_t>(c));
                    std::reverse(chain.begin(), chain.end());
                    std::vector<float> ry, rcs, rssm;
                    cpu_eval_node(cpu_cs1, cpu_ssm1, reinterpret_cast<const float*>([b_qkv[1] contents]),
                                  a_r[1].data(), b_r[1].data(), reinterpret_cast<const float*>([b_z[1] contents]),
                                  chain, ry, rcs, rssm);
                    for (uint32_t i = 0; i < HV * DV; ++i)
                        r1_max_err = std::max(r1_max_err, std::fabs(float(go0[t * HV * DV + i]) - ry[i]));
                }
                EXPECT(cs_err == 0.0f && ssm_err < 1e-5f && r1_max_err < 2e-3f,
                       "FP32 GDN Tree-WY fused round 1 cs=%.2e ssm=%.2e out=%.5f", cs_err, ssm_err, r1_max_err);

                // Standalone FP32 tfc_gdn_tree_wy_commit on Round 1 winning path {0, 1, 6, 7}
                const uint32_t win2[4] = {0u, 1u, 6u, 7u};
                std::vector<float> cpu_cs2, cpu_ssm2;
                cpu_eval_node(cpu_cs1, cpu_ssm1, reinterpret_cast<const float*>([b_qkv[1] contents]),
                              a_r[1].data(), b_r[1].data(), reinterpret_cast<const float*>([b_z[1] contents]),
                              {0u, 1u, 6u, 7u}, dummy_y, cpu_cs2, cpu_ssm2);
                GdnCommitRt crp{}; crp.len = 4u; crp.Hk = HK; crp.Hv = HV; crp.Dk = DK; crp.Dv = DV;
                for (uint32_t j = 0; j < 4u; ++j) crp.path[j] = static_cast<uint16_t>(win2[j]);
                cb = [shared_q commandBuffer]; enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_com];
                [enc setBuffer:b_k[1] offset:0 atIndex:0]; [enc setBuffer:b_u[1] offset:0 atIndex:1];
                [enc setBuffer:b_gm[1] offset:0 atIndex:2]; [enc setBuffer:b_ssm offset:0 atIndex:3];
                [enc setBuffer:b_ssm offset:0 atIndex:4]; [enc setBytes:&crp length:sizeof(crp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(DV / 32u, HV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                float ssm2_err = 0.0f;
                for (uint32_t i = 0; i < HV * DV * DK; ++i) ssm2_err = std::max(ssm2_err, std::fabs(gpu_ssm1[i] - cpu_ssm2[i]));
                EXPECT(ssm2_err < 1e-5f, "FP32 standalone tfc_gdn_tree_wy_commit ssm_err=%.2e", ssm2_err);
                std::printf("test_tfc_shaders: FP32 GDN Tree-WY (non-fused=%.2e, fused_nc_ssm=%.2e, commit_nc_ssm=%.2e) OK\n",
                            r0_max_err, ssm_err, ssm2_err);
            }
        }

        // 11. tfc_ple_conv_tree (M=8 branching tree verify + non-contiguous path commit) vs sequential tfc_ple_conv (0 bit diffs!).
        {
            id<MTLLibrary> ops_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
            EXPECT(ops_lib != nil, "tfc_ops_m30.metallib required for Test 11");
            if (ops_lib != nil) {
                constexpr uint32_t D = 256u, HC = 4u, C = HC * D, TAPS = 4u, DIL = 3u, NS = (TAPS - 1u) * DIL, M = 8u;
                const int32_t parents[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
                const uint32_t win_path[3] = {0u, 4u, 5u};
                struct PleRt { uint32_t M; float eps; uint32_t state_valid; uint32_t dil; };
                struct PleTreeRt {
                    uint32_t M; float eps; uint32_t state_valid; uint32_t dil; uint32_t n_st; uint32_t write_state;
                    int32_t tap_src[8][4]; int32_t st_src[16];
                };
                const std::vector<std::pair<uint32_t, uint32_t>> pc = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_CONV_WIDTH, TAPS}};
                id<MTLComputePipelineState> p_lin  = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_ple_tree", ops_lib, "tfc_ple_conv", pc, {});
                id<MTLComputePipelineState> p_tree = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_ple_tree", ops_lib, "tfc_ple_conv_tree", pc, {});
                EXPECT(p_lin != nil && p_tree != nil, "PLE conv/tree PSOs");

                auto mkbuf = [&](size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
                id<MTLBuffer> b_nc  = mkbuf(M * C * 4u);
                id<MTLBuffer> b_v   = mkbuf(M * D * 4u);
                id<MTLBuffer> b_sig = mkbuf(M * HC * 4u);
                id<MTLBuffer> b_cw  = mkbuf(C * TAPS * 4u);
                id<MTLBuffer> b_st0 = mkbuf(NS * C * 4u);
                id<MTLBuffer> b_st1 = mkbuf(NS * C * 4u);
                id<MTLBuffer> b_ht  = mkbuf(M * C * 4u);
                id<MTLBuffer> b_hl  = mkbuf(M * C * 4u);
                id<MTLBuffer> b_ncl = mkbuf(M * C * 4u);
                id<MTLBuffer> b_vl  = mkbuf(M * D * 4u);
                id<MTLBuffer> b_sgl = mkbuf(M * HC * 4u);
                id<MTLBuffer> b_stl = mkbuf(NS * C * 4u);

                uint32_t rs = 0x91E7C0DEu;
                auto rndf = [&]() -> float { rs ^= rs << 13u; rs ^= rs >> 17u; rs ^= rs << 5u; return -1.0f + 2.0f * ((rs & 0xFFFFu) / 65535.0f); };
                for (id<MTLBuffer> b : {b_nc, b_v, b_sig, b_cw, b_st0}) {
                    float* p = reinterpret_cast<float*>([b contents]);
                    const size_t n = [b length] / 4u;
                    for (size_t i = 0; i < n; ++i) p[i] = rndf();
                }
                std::vector<float> h_init(M * C);
                for (auto& v : h_init) v = rndf();

                for (uint32_t sv : {0u, 1u}) {
                    std::memcpy([b_ht contents], h_init.data(), M * C * 4u);
                    PleTreeRt rt{}; rt.M = M; rt.eps = 1e-6f; rt.state_valid = sv; rt.dil = DIL; rt.n_st = NS; rt.write_state = 0u;
                    for (uint32_t r = 0; r < M; ++r) {
                        for (uint32_t j = 0; j < TAPS; ++j) {
                            uint32_t back = (TAPS - 1u - j) * DIL;
                            int32_t cur = static_cast<int32_t>(r);
                            while (back > 0u && cur >= 0) { cur = parents[cur]; --back; }
                            rt.tap_src[r][j] = (cur >= 0) ? cur : -static_cast<int32_t>(back + 1u);
                        }
                    }
                    PleTreeRt rtc = rt; rtc.write_state = 1u;
                    for (uint32_t s = 0; s < NS; ++s) {
                        const int idx = static_cast<int>(s) + 3 - static_cast<int>(NS);
                        rtc.st_src[s] = (idx >= 0) ? static_cast<int32_t>(win_path[idx]) : idx;
                    }
                    id<MTLCommandBuffer> cb = [shared_q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_tree];
                    [enc setBuffer:b_ht offset:0 atIndex:0]; [enc setBuffer:b_nc offset:0 atIndex:1];
                    [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_sig offset:0 atIndex:3];
                    [enc setBuffer:b_cw offset:0 atIndex:4]; [enc setBuffer:b_st0 offset:0 atIndex:5];
                    [enc setBuffer:b_st1 offset:0 atIndex:6]; [enc setBytes:&rt length:sizeof(rt) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(C / 256u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBytes:&rtc length:sizeof(rtc) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(C / 256u, NS, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    // Compare every tree node AND winning-path committed state against linear tfc_ple_conv (0 bit diffs!).
                    for (uint32_t t = 0; t < M; ++t) {
                        std::vector<uint32_t> chain;
                        for (int32_t c = static_cast<int32_t>(t); c >= 0; c = parents[c]) chain.push_back(static_cast<uint32_t>(c));
                        std::reverse(chain.begin(), chain.end());
                        const uint32_t L = static_cast<uint32_t>(chain.size());
                        for (uint32_t k = 0; k < L; ++k) {
                            const uint32_t u = chain[k];
                            std::memcpy(reinterpret_cast<uint8_t*>([b_hl contents]) + k * C * 4u, h_init.data() + u * C, C * 4u);
                            std::memcpy(reinterpret_cast<uint8_t*>([b_ncl contents]) + k * C * 4u, reinterpret_cast<const uint8_t*>([b_nc contents]) + u * C * 4u, C * 4u);
                            std::memcpy(reinterpret_cast<uint8_t*>([b_vl contents]) + k * D * 4u, reinterpret_cast<const uint8_t*>([b_v contents]) + u * D * 4u, D * 4u);
                            std::memcpy(reinterpret_cast<uint8_t*>([b_sgl contents]) + k * HC * 4u, reinterpret_cast<const uint8_t*>([b_sig contents]) + u * HC * 4u, HC * 4u);
                        }
                        PleRt lr{L, 1e-6f, sv, DIL};
                        cb = [shared_q commandBuffer]; enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_lin];
                        [enc setBuffer:b_hl offset:0 atIndex:0]; [enc setBuffer:b_ncl offset:0 atIndex:1];
                        [enc setBuffer:b_vl offset:0 atIndex:2]; [enc setBuffer:b_sgl offset:0 atIndex:3];
                        [enc setBuffer:b_cw offset:0 atIndex:4]; [enc setBuffer:b_st0 offset:0 atIndex:5];
                        [enc setBuffer:b_stl offset:0 atIndex:6]; [enc setBytes:&lr length:sizeof(lr) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(C / 256u, L + NS, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        EXPECT(std::memcmp(reinterpret_cast<const uint8_t*>([b_ht contents]) + t * C * 4u,
                                           reinterpret_cast<const uint8_t*>([b_hl contents]) + (L - 1u) * C * 4u, C * 4u) == 0,
                               "tfc_ple_conv_tree node=%u sv=%u NOT bit-exact vs linear!", t, sv);
                        if (t == 5u) {
                            EXPECT(std::memcmp([b_st1 contents], [b_stl contents], NS * C * 4u) == 0,
                                   "tfc_ple_conv_tree winning-path {0,4,5} state commit sv=%u NOT bit-exact!", sv);
                        }
                    }
                }
                std::printf("test_tfc_shaders: tfc_ple_conv_tree (branching M=8 + non-contig {0,4,5} commit, memcmp==0) OK\n");
            }
        }

        return (g_fails == 0) ? 0 : 1;
    }
}
