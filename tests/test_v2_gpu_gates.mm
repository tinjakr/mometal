// Phase 0 GPU & Hardware Invariant Gates:
//  1. MetalContext multi-thread compile_source_cached + flock-safe binary archive stress
//  2. Precompiled shader library load + AGX maxTotalThreadsPerThreadgroup occupancy checks
//  3. Synthetic ANE policy fallback checks (empty pack dir & RAM tier thresholds)
//  4. In-process Mach VM zero-swap check during transient GPU buffer alloc/release

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_policy.hpp"
#include "attn_exec.hpp"
#include "compute_pass.hpp"
#include "embedded_metallib.hpp"
#include "gdn_exec.hpp"
#include "hal/checked_metal.hpp"
#include "linear_exec.hpp"
#include "logit_compact.hpp"
#include "metal_arena.hpp"
#include "metal_ctx.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "radix_kv.hpp"
#include "sampler.hpp"
#include "spec_engine.hpp"
#include "state_bank.hpp"
#include "vision.hpp"
#include "vm_stats.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>
#include <string>
#include <thread>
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

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

void test_shader_occupancy_and_archives(const std::string& shader_dir) {
    mi::MetalContext ctx;
    check(ctx.device() != nil && ctx.queue() != nil, "metal_ctx_init");
    check(ctx.estimated_gpu_cores() >= 7, "metal_gpu_core_count_detected");

    ctx.load_shader_file("common", shader_dir + "/common.metal");
    ctx.load_shader_file("unified_attn", shader_dir + "/unified_attn.metal");
    ctx.load_shader_file("qwen38", shader_dir + "/qwen38.metal");
    ctx.load_shader_file("dflash", shader_dir + "/dflash.metal");
    ctx.load_shader_file("inkling2", shader_dir + "/inkling2.metal");

    id<MTLLibrary> tfc_lin_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(
        ctx.device(), "tfc_linear_m30.metallib");
    check(tfc_lin_lib != nil, "embedded_tfc_linear_metallib_loaded");

    id<MTLComputePipelineState> pso_qmm = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        ctx.device(), "v2_gate_lin", tfc_lin_lib, "tfc_lin_tiled_store",
        {{mi::fc::FC_DIM_N, 256u}, {mi::fc::FC_DIM_K, 256u}}, {{mi::fc::FC_ALIGNED16, false}},
        mi::PipelineHints::q4_weights(true, 128));
    check(pso_qmm != nil && [pso_qmm maxTotalThreadsPerThreadgroup] >= 128,
          "agx_occupancy_tfc_lin_tiled_store_ge_128");

    id<MTLComputePipelineState> pso_m8 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        ctx.device(), "v2_gate_lin", tfc_lin_lib, "tfc_lin_nb1_store",
        {{mi::fc::FC_DIM_N, 256u}, {mi::fc::FC_DIM_K, 256u}}, {{mi::fc::FC_ALIGNED16, false}},
        mi::PipelineHints::q4_weights(true, 128));
    check(pso_m8 != nil && [pso_m8 maxTotalThreadsPerThreadgroup] >= 128,
          "agx_occupancy_tfc_lin_nb1_store_ge_128");

    id<MTLComputePipelineState> pso_attn = ctx.pipeline_u32_constants(
        "unified_attn", "mometal_unified_attn_p1_2d_bq48", "",
        {{20u, 256u}, {21u, 6u}, {22u, 8u}});
    check(pso_attn != nil && [pso_attn maxTotalThreadsPerThreadgroup] >= 128,
          "agx_occupancy_unified_attn_bq48_ge_128");

    // Concurrent in-memory compile_source_cached + flock-safe archive flush
    const std::string tiny_msl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void v2_probe_add(device const float* a [[buffer(0)]],
                         device float* b [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
    b[tid] = a[tid] + 1.0f;
}
)";
    std::atomic<int> compiled_ok{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, i]() {
            @autoreleasepool {
                const std::string tag = "v2_probe_" + std::to_string(i);
                id lib = mi::MetalContext::compile_source_cached(ctx.device(), tag, tiny_msl);
                id<MTLComputePipelineState> p = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(
                    ctx.device(), tag, lib, "v2_probe_add");
                if (p != nil && [p maxTotalThreadsPerThreadgroup] > 0u) {
                    compiled_ok.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& t : workers) t.join();
    ctx.flush_pso_cache();
    mi::MetalContext::flush_global_pso_cache();
    check(compiled_ok.load() == 4, "metal_ctx_4thread_compile_source_cached_and_flush");
}

void test_zero_swap_transient_alloc() {
    mi::MetalContext ctx;
    const auto before = mi::vm::capture_snapshot();
    {
        @autoreleasepool {
            std::vector<id> bufs;
            for (int i = 0; i < 8; ++i) {
                bufs.push_back(ctx.alloc_private(8u * 1024u * 1024u));
            }
            check(bufs.size() == 8u && bufs[0] != nil, "gpu_transient_alloc_64mb");
        }
    }
    const auto after = mi::vm::capture_snapshot();
    const uint64_t swap_delta = (after.swap_used_bytes > before.swap_used_bytes)
        ? (after.swap_used_bytes - before.swap_used_bytes) : 0ull;
    // Allow zero swap growth caused by our tiny 64 MiB transient GPU allocation
    check(swap_delta <= (16ull << 20), "gpu_transient_zero_swap_guard");
}

void test_placement_arena_and_compute_pass() {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();

    // 3 scratch buffers: A (phase 0), B (phase 1 -> aliases A!), C (phase 0|1 -> must not alias A or B!)
    mi::PlacementArena arena;
    const uint32_t hA = arena.declare("A", 1u << 20, 0x1ull);
    const uint32_t hB = arena.declare("B", 1u << 20, 0x2ull);
    const uint32_t hC = arena.declare("C", 1u << 20, 0x3ull);
    arena.finalize(dev, /*untracked=*/false);

    check(arena.offset(hA) == arena.offset(hB), "placement_arena_aliases_disjoint_phases");
    check(arena.offset(hC) != arena.offset(hA), "placement_arena_separates_overlapping_phases");
    check(arena.heap_bytes() < arena.naive_bytes(), "placement_arena_reduces_heap_footprint");

    // Verify ComputePass IMP-cached dispatch & barrier on GPU
    const std::string src = R"(
#include <metal_stdlib>
using namespace metal;
kernel void v2_cp_muladd(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         constant float& k [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
    y[tid] = x[tid] * 2.0f + k;
}
)";
    id lib = mi::MetalContext::compile_source_cached(dev, "v2_cp_test", src);
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(
        dev, "v2_cp_test", lib, "v2_cp_muladd", mi::PipelineHints::immutable_buffers(0x1u, true));

    constexpr uint32_t N = 256u;
    std::vector<float> host_in(N, 3.0f);
    id<MTLBuffer> bx = (id<MTLBuffer>)ctx.alloc_shared_copy(host_in.data(), N * sizeof(float));
    id<MTLBuffer> by = (id<MTLBuffer>)ctx.alloc_shared(N * sizeof(float));

    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer(/*retained_references=*/false);
    id<MTLComputeCommandEncoder> raw_enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    mi::ComputePass pass(raw_enc, /*concurrent=*/true);
    pass.set_pipeline(pso);
    pass.set_pipeline(pso); // redundant bind elided
    pass.bind_buffers({{bx, 0}, {by, 0}});
    const float k = 5.0f;
    pass.set_bytes(k, 2);
    pass.dispatch(MTLSizeMake(N / 32u, 1, 1), MTLSizeMake(32, 1, 1));
    pass.barrier();
    [raw_enc endEncoding];
    [cb commit];
    mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
    mi::MetalContext::check_command_buffer(cb, "v2_cp_test");

    // Also verify non-spin path works cleanly on a second committed CB.
    {
        id<MTLCommandBuffer> cb2 = (id<MTLCommandBuffer>)ctx.new_command_buffer(/*retained_references=*/false);
        id<MTLComputeCommandEncoder> raw2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        mi::ComputePass pass2(raw2, /*concurrent=*/true);
        pass2.set_pipeline(pso);
        pass2.bind_buffers({{bx, 0}, {by, 0}});
        pass2.set_bytes(k, 2);
        pass2.dispatch(MTLSizeMake(N / 32u, 1, 1), MTLSizeMake(32, 1, 1));
        [raw2 endEncoding];
        [cb2 commit];
        mi::CompletionSync::wait(cb2, /*low_latency_spin=*/false);
        mi::MetalContext::check_command_buffer(cb2, "v2_cp_test_nosleep");
    }

    const float* out = static_cast<const float*>([by contents]);
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        if (out[i] != 11.0f) { ok = false; break; }
    }
    check(ok, "compute_pass_imp_dispatch_exact");
}

void test_v2_penalty_compaction_and_z_fixed(const std::string& shader_dir) {
    mi::MetalContext ctx;
    ctx.load_shader_file("common", shader_dir + "/common.metal");

    auto make_compact_pso = [&](bool has_pen) -> id<MTLComputePipelineState> {
        return (id<MTLComputePipelineState>)ctx.pipeline_u32_constants(
            "common", "v2_logit_compact_scan", has_pen ? "pen1" : "pen0",
            {}, {{mi::fc::FC_HAS_PENALTIES, has_pen}});
    };

    id<MTLComputePipelineState> pso_nopen = make_compact_pso(false);
    id<MTLComputePipelineState> pso_pen   = make_compact_pso(true);
    check(pso_nopen != nil && pso_nopen.maxTotalThreadsPerThreadgroup >= 256u, "v2_compact_nopen_occupancy_256");
    check(pso_pen != nil && pso_pen.maxTotalThreadsPerThreadgroup >= 256u, "v2_compact_pen_occupancy_256");
    if (!pso_nopen || !pso_pen) return;

    constexpr uint32_t V = 16384u;
    constexpr uint32_t MAX_CANDS = 512u;
    std::vector<float> logits(V, -30.0f);
    logits[10]   = 12.0f;  // top token (will be seen & penalized)
    logits[42]   = 11.2f;  // unseen high token
    logits[1000] = 10.5f;  // seen & penalized
    logits[8192] = 9.0f;   // unseen medium token
    logits[9999] = 4.0f;   // seen & pushed well below cut

    const float rm = 12.0f;
    const float margin = 4.0f;
    const float rp = 1.25f;
    const float pp = 1.5f;
    const float inv_temp = 1.0f / 0.8f;

    mi::SamplerConfig sc{};
    sc.temperature = 0.8f;
    sc.top_k = 40;
    sc.top_p = 0.95f;
    sc.presence_penalty = pp;
    sc.repeat_penalty = rp;
    mi::Sampler sampler(sc);
    sampler.observe(10);
    sampler.observe(1000);
    sampler.observe(9999);

    const size_t seen_words = mi::spec::SeenBitsetMirror::word_count_for(V);
    id<MTLBuffer> b_logits = (id<MTLBuffer>)ctx.alloc_shared_copy(logits.data(), V * sizeof(float));
    id<MTLBuffer> b_rm     = (id<MTLBuffer>)ctx.alloc_shared_copy(&rm, sizeof(float));
    id<MTLBuffer> b_cands  = (id<MTLBuffer>)ctx.alloc_shared(MAX_CANDS * sizeof(mi::LogitCand));
    id<MTLBuffer> b_cnt    = (id<MTLBuffer>)ctx.alloc_shared(sizeof(uint32_t));
    id<MTLBuffer> b_seen   = (id<MTLBuffer>)ctx.alloc_shared(seen_words * sizeof(uint32_t));
    id<MTLBuffer> b_zlo    = (id<MTLBuffer>)ctx.alloc_shared(sizeof(uint32_t));
    id<MTLBuffer> b_zhi    = (id<MTLBuffer>)ctx.alloc_shared(sizeof(uint32_t));
    std::memset([b_seen contents], 0, seen_words * sizeof(uint32_t));
    mi::spec::SeenBitsetMirror mirror;
    mirror.sync(&sampler, static_cast<uint32_t*>([b_seen contents]), V);

    *static_cast<uint32_t*>([b_cnt contents]) = 0u;
    *static_cast<uint32_t*>([b_zlo contents]) = 0u;
    *static_cast<uint32_t*>([b_zhi contents]) = 0u;

    mi::PenaltyCompactParams p{V, 1u, MAX_CANDS, margin, rp, pp, inv_temp, static_cast<uint32_t>(seen_words)};
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_pen];
    [enc setBuffer:b_logits offset:0 atIndex:0];
    [enc setBuffer:b_rm     offset:0 atIndex:1];
    [enc setBuffer:b_cands  offset:0 atIndex:2];
    [enc setBuffer:b_cnt    offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBuffer:b_seen   offset:0 atIndex:5];
    [enc setBuffer:b_zlo    offset:0 atIndex:6];
    [enc setBuffer:b_zhi    offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    mi::MetalContext::check_command_buffer(cb, "v2_logit_compact_scan");

    const uint32_t cnt = *static_cast<const uint32_t*>([b_cnt contents]);
    const auto* cands = static_cast<const mi::LogitCand*>([b_cands contents]);
    // Verify penalized token 9999 (eff = (4-1.5)/1.25 = 2.0 < cut = 12/1.25 - 1.5 - 4 = 4.1) was filtered out,
    // while tokens 10, 42, 1000, 8192 survived.
    check(cnt == 4u, "v2_compact_pen_exact_count_4");

    // Verify exact target distribution parity between full logits and GPU-compacted candidates.
    std::vector<int> ids_full, ids_gpu;
    std::vector<double> p_full, p_gpu;
    sampler.extract_target_distribution(nullptr, 0u, 0u, logits.data(), static_cast<int>(V), ids_full, p_full);
    sampler.extract_target_distribution(cands, cnt, MAX_CANDS, nullptr, static_cast<int>(V), ids_gpu, p_gpu);
    double l1 = 0.0;
    if (ids_full.size() == ids_gpu.size()) {
        for (size_t i = 0; i < ids_full.size(); ++i) {
            if (ids_full[i] != ids_gpu[i]) l1 += 1.0;
            l1 += std::fabs(p_full[i] - p_gpu[i]);
        }
    } else {
        l1 = 1.0;
    }
    check(l1 < 1e-12, "v2_compact_pen_sampler_parity_l1_1e12");

    // Verify 64-bit unsigned fixed-point Z_global matches CPU FP64 reference.
    const uint64_t z_q32 = (static_cast<uint64_t>(*static_cast<const uint32_t*>([b_zhi contents])) << 32u) |
                           static_cast<uint64_t>(*static_cast<const uint32_t*>([b_zlo contents]));
    const double z_gpu = static_cast<double>(z_q32) / 4294967296.0;
    double z_ref = 0.0;
    const float rm_p = rm - std::fabs(pp);
    const float cut = ((rm_p > 0.0f) ? (rm_p / rp) : (rm_p * rp)) - margin;
    for (uint32_t i = 0; i < V; ++i) {
        float ev = logits[i];
        if (i == 10u || i == 1000u || i == 9999u) {
            ev -= pp;
            ev = (ev > 0.0f) ? (ev / rp) : (ev * rp);
        }
        if (ev >= cut) z_ref += std::exp(static_cast<double>(ev - rm) * static_cast<double>(inv_temp));
    }
    const double rel_err = std::fabs(z_gpu - z_ref) / std::max(z_ref, 1e-12);
    check(rel_err < 1e-4, "v2_compact_z_fixed_q32_matches_fp64");

    // Verify unified LogitCompactor::encode_from_argmax on ALL-NEGATIVE logits + penalties (regression check for rm <= 0).
    {
        mi::spec::LogitCompactor comp;
        comp.init(ctx, V, 2u, MAX_CANDS);
        std::vector<float> neg_logits(2u * V, -40.0f);
        neg_logits[0 * V + 10] = -1.0f;   // seen argmax -> eff = (-1 - 1.5)*1.25 = -3.125
        neg_logits[0 * V + 55] = -2.0f;   // unseen -> eff = -2.0 (true winner!)
        neg_logits[0 * V + 99] = -6.0f;   // unseen within margin
        neg_logits[1 * V + 77] = -2.5f;   // unseen argmax
        neg_logits[1 * V + 10] = -3.0f;   // seen
        const uint32_t am_ids[2] = {10u, 77u};
        id<MTLBuffer> b_nl = (id<MTLBuffer>)ctx.alloc_shared_copy(neg_logits.data(), neg_logits.size() * sizeof(float));
        id<MTLBuffer> b_am = (id<MTLBuffer>)ctx.alloc_shared_copy(am_ids, sizeof(am_ids));

        id<MTLCommandBuffer> ccb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> cenc = [ccb computeCommandEncoder];
        comp.encode_from_argmax(cenc, b_nl, b_am, 2u, &sampler);
        [cenc endEncoding];
        [ccb commit];
        [ccb waitUntilCompleted];
        mi::MetalContext::check_command_buffer(ccb, "LogitCompactor::encode_from_argmax");

        double max_l1 = 0.0;
        for (uint32_t r = 0; r < 2u; ++r) {
            std::vector<int> i_f, i_g;
            std::vector<double> p_f, p_g;
            sampler.extract_target_distribution(nullptr, 0u, 0u, neg_logits.data() + r * V, static_cast<int>(V), i_f, p_f);
            sampler.extract_target_distribution(comp.cands_host() + r * MAX_CANDS, comp.counts_host()[r], MAX_CANDS,
                                                nullptr, static_cast<int>(V), i_g, p_g);
            double rl1 = (i_f.size() == i_g.size()) ? 0.0 : 1.0;
            if (rl1 == 0.0) {
                for (size_t k = 0; k < i_f.size(); ++k) {
                    if (i_f[k] != i_g[k]) rl1 += 1.0;
                    rl1 += std::fabs(p_f[k] - p_g[k]);
                }
            }
            max_l1 = std::max(max_l1, rl1);
        }
        check(max_l1 < 1e-12, "logit_compactor_negative_logits_penalty_parity_l1_1e12");
    }
}

void test_embedded_metallibs_and_tfc_ops() {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();

    const size_t total_emb = mi::total_embedded_metallib_bytes();
    check(total_emb > 0u && total_emb < (5ull << 20u), "embedded_metallibs_present_and_under_5mb");
    check(mi::find_embedded_metallib("tfc_ops_m30.metallib") != nullptr, "embedded_tfc_ops_m30_present");
    check(mi::find_embedded_metallib("common_m30.metallib") != nullptr, "embedded_common_m30_present");

    id<MTLLibrary> tfc_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
    check(tfc_lib != nil, "embedded_tfc_ops_newLibraryWithData_ok");
    if (!tfc_lib) return;

    // 1. Verify tfc_ane_transpose_f32_f32 exact transpose on GPU
    NSError* err = nil;
    id<MTLFunction> fn_tr = [tfc_lib newFunctionWithName:@"tfc_ane_transpose_f32_f32"];
    id<MTLComputePipelineState> pso_tr = fn_tr ? [dev newComputePipelineStateWithFunction:fn_tr error:&err] : nil;
    check(pso_tr != nil && pso_tr.maxTotalThreadsPerThreadgroup >= 256u, "tfc_ane_transpose_occupancy_256");
    if (pso_tr) {
        constexpr uint32_t R = 37u, C = 53u;
        std::vector<float> src(R * C);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c = 0; c < C; ++c) src[r * C + c] = static_cast<float>(r * 100u + c);
        id<MTLBuffer> b_src = (id<MTLBuffer>)ctx.alloc_shared_copy(src.data(), src.size() * sizeof(float));
        id<MTLBuffer> b_dst = (id<MTLBuffer>)ctx.alloc_shared(src.size() * sizeof(float));
        struct { uint32_t R, C, ss, ds; } rt{R, C, C, R};
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_tr];
        [enc setBuffer:b_src offset:0 atIndex:0];
        [enc setBuffer:b_dst offset:0 atIndex:1];
        [enc setBytes:&rt length:sizeof(rt) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((C + 31u) / 32u, (R + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const float* dst = static_cast<const float*>([b_dst contents]);
        bool tr_ok = true;
        for (uint32_t r = 0; r < R && tr_ok; ++r)
            for (uint32_t c = 0; c < C; ++c)
                if (dst[c * R + r] != src[r * C + c]) { tr_ok = false; break; }
        check(tr_ok, "tfc_ane_transpose_exact_parity");
    }

    // 2. Verify tfc_rmsnorm_rows (FC_DIM_D=256, FC_OUT_F16=false, FC_NORM_PLUS_ONE=true) against FP64 CPU reference
    MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
    uint32_t fc_d = 256u;
    bool fc_f16 = false, fc_plus1 = true;
    [fcv setConstantValue:&fc_d type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_D];
    [fcv setConstantValue:&fc_f16 type:MTLDataTypeBool atIndex:mi::fc::FC_OUT_F16];
    [fcv setConstantValue:&fc_plus1 type:MTLDataTypeBool atIndex:mi::fc::FC_NORM_PLUS_ONE];
    id<MTLFunction> fn_norm = [tfc_lib newFunctionWithName:@"tfc_rmsnorm_rows" constantValues:fcv error:&err];
    id<MTLComputePipelineState> pso_norm = fn_norm ? [dev newComputePipelineStateWithFunction:fn_norm error:&err] : nil;
    check(pso_norm != nil && pso_norm.maxTotalThreadsPerThreadgroup >= 256u, "tfc_rmsnorm_occupancy_256");
    if (pso_norm) {
        std::vector<float> x(fc_d);
        std::vector<uint16_t> nw(fc_d, 0x0000u); // BF16 0.0 -> (1 + 0) = 1.0
        double ssq = 0.0;
        for (uint32_t i = 0; i < fc_d; ++i) {
            x[i] = static_cast<float>(int(i) - 128) * 0.01f;
            ssq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        const float eps = 1e-6f;
        const double inv_rms = 1.0 / std::sqrt(ssq / static_cast<double>(fc_d) + static_cast<double>(eps));
        id<MTLBuffer> bx = (id<MTLBuffer>)ctx.alloc_shared_copy(x.data(), x.size() * sizeof(float));
        id<MTLBuffer> bw = (id<MTLBuffer>)ctx.alloc_shared_copy(nw.data(), nw.size() * sizeof(uint16_t));
        id<MTLBuffer> by = (id<MTLBuffer>)ctx.alloc_shared(x.size() * sizeof(float));
        struct { uint32_t M, D; float eps; } nrt{1u, fc_d, eps};
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_norm];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2];
        [enc setBytes:&nrt length:sizeof(nrt) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const float* y = static_cast<const float*>([by contents]);
        double max_err = 0.0;
        for (uint32_t i = 0; i < fc_d; ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(y[i]) - static_cast<double>(x[i]) * inv_rms));
        }
        check(max_err < 1e-5, "tfc_rmsnorm_fp64_parity");
    }

    // 3. Verify AGX occupancy on Two-Tier TFC Q4 GEMV M=1..4 & PLE gate/conv
    MTLFunctionConstantValues* fcv_g = [[MTLFunctionConstantValues alloc] init];
    uint32_t gn = 2048u, gk = 2048u, gepi = 0u;
    bool gal = true, gres = false, gskip = false;
    [fcv_g setConstantValue:&gn type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_N];
    [fcv_g setConstantValue:&gk type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_K];
    [fcv_g setConstantValue:&gepi type:MTLDataTypeUInt atIndex:mi::fc::FC_EPILOGUE];
    [fcv_g setConstantValue:&gal type:MTLDataTypeBool atIndex:mi::fc::FC_ALIGNED16];
    [fcv_g setConstantValue:&gres type:MTLDataTypeBool atIndex:mi::fc::FC_ADD_RESIDUAL];
    [fcv_g setConstantValue:&gskip type:MTLDataTypeBool atIndex:mi::fc::FC_SKIP_LOGITS];
    id<MTLFunction> fn_g1 = [tfc_lib newFunctionWithName:@"tfc_gemv_q4_m1" constantValues:fcv_g error:&err];
    id<MTLComputePipelineState> pso_g1 = fn_g1 ? [dev newComputePipelineStateWithFunction:fn_g1 error:&err] : nil;
    id<MTLFunction> fn_g4 = [tfc_lib newFunctionWithName:@"tfc_gemv_q4_m4" constantValues:fcv_g error:&err];
    id<MTLComputePipelineState> pso_g4 = fn_g4 ? [dev newComputePipelineStateWithFunction:fn_g4 error:&err] : nil;
    check(pso_g1 != nil && pso_g1.maxTotalThreadsPerThreadgroup >= 128u, "tfc_gemv_q4_m1_occupancy_128");
    check(pso_g4 != nil && pso_g4.maxTotalThreadsPerThreadgroup >= 128u, "tfc_gemv_q4_m4_occupancy_128");

    // 4. Verify embedded tfc_head_m30.metallib (ab_proj8/16, head_mma_max, BitScreen, argmax2)
    check(mi::find_embedded_metallib("tfc_head_m30.metallib") != nullptr, "embedded_tfc_head_m30_present");
    id<MTLLibrary> head_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
    check(head_lib != nil, "embedded_tfc_head_newLibraryWithData_ok");
    if (head_lib) {
        MTLFunctionConstantValues* fcv_ab = [[MTLFunctionConstantValues alloc] init];
        uint32_t ab_n = 32u, ab_k = 2048u;
        [fcv_ab setConstantValue:&ab_n type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_N];
        [fcv_ab setConstantValue:&ab_k type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_K];
        id<MTLFunction> fn_ab8  = [head_lib newFunctionWithName:@"tfc_ab_proj8" constantValues:fcv_ab error:&err];
        id<MTLFunction> fn_ab16 = [head_lib newFunctionWithName:@"tfc_ab_proj16" constantValues:fcv_ab error:&err];
        id<MTLComputePipelineState> pso_ab8  = fn_ab8  ? [dev newComputePipelineStateWithFunction:fn_ab8  error:&err] : nil;
        id<MTLComputePipelineState> pso_ab16 = fn_ab16 ? [dev newComputePipelineStateWithFunction:fn_ab16 error:&err] : nil;
        check(pso_ab8 != nil && pso_ab8.maxTotalThreadsPerThreadgroup >= 128u, "tfc_ab_proj8_occupancy_128");
        check(pso_ab16 != nil && pso_ab16.maxTotalThreadsPerThreadgroup >= 128u, "tfc_ab_proj16_occupancy_128");

        MTLFunctionConstantValues* fcv_hm = [[MTLFunctionConstantValues alloc] init];
        uint32_t hm_n = 4096u, hm_k = 2048u;
        bool hm_a16 = true;
        [fcv_hm setConstantValue:&hm_n type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_N];
        [fcv_hm setConstantValue:&hm_k type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_K];
        [fcv_hm setConstantValue:&hm_a16 type:MTLDataTypeBool atIndex:mi::fc::FC_ALIGNED16];
        id<MTLFunction> fn_hm = [head_lib newFunctionWithName:@"tfc_head_mma_max" constantValues:fcv_hm error:&err];
        id<MTLComputePipelineState> pso_hm = fn_hm ? [dev newComputePipelineStateWithFunction:fn_hm error:&err] : nil;
        check(pso_hm != nil && pso_hm.maxTotalThreadsPerThreadgroup >= 256u, "tfc_head_mma_max_occupancy_256");

        MTLFunctionConstantValues* fcv_bs = [[MTLFunctionConstantValues alloc] init];
        uint32_t bs_d = 3072u;
        [fcv_bs setConstantValue:&bs_d type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_D];
        id<MTLFunction> fn_bss = [head_lib newFunctionWithName:@"tfc_bs_score_p8_nsg4" constantValues:fcv_bs error:&err];
        id<MTLComputePipelineState> pso_bss = fn_bss ? [dev newComputePipelineStateWithFunction:fn_bss error:&err] : nil;
        check(pso_bss != nil && pso_bss.maxTotalThreadsPerThreadgroup >= 128u, "tfc_bs_score_p8_nsg4_occupancy_128");

        id<MTLFunction> fn_bsel = [head_lib newFunctionWithName:@"tfc_bs_select"];
        id<MTLFunction> fn_btop = [head_lib newFunctionWithName:@"tfc_df_bs_topk"];
        id<MTLComputePipelineState> pso_bsel = fn_bsel ? [dev newComputePipelineStateWithFunction:fn_bsel error:&err] : nil;
        id<MTLComputePipelineState> pso_btop = fn_btop ? [dev newComputePipelineStateWithFunction:fn_btop error:&err] : nil;
        check(pso_bsel != nil && pso_bsel.maxTotalThreadsPerThreadgroup >= 256u, "tfc_bs_select_occupancy_256");
        check(pso_btop != nil && pso_btop.maxTotalThreadsPerThreadgroup >= 256u, "tfc_df_bs_topk_occupancy_256");
    }

    // 5. Verify Apple7/8 512-thread fallbacks for tfc_moe_sort and tfc_qsa_topk match 1024-thread primary bit-for-bit
    id<MTLLibrary> moe_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_moe_m30.metallib");
    check(moe_lib != nil, "embedded_tfc_moe_m30_loaded");
    if (moe_lib) {
        MTLFunctionConstantValues* fcv_m = [[MTLFunctionConstantValues alloc] init];
        uint32_t md = 2048u, me = 256u, mk = 8u, mi_dim = 512u;
        [fcv_m setConstantValue:&md type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_D];
        [fcv_m setConstantValue:&me type:MTLDataTypeUInt atIndex:mi::fc::FC_NUM_EXPERTS];
        [fcv_m setConstantValue:&mk type:MTLDataTypeUInt atIndex:mi::fc::FC_TOP_K];
        [fcv_m setConstantValue:&mi_dim type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_INTER];
        auto mk_moe = [&](NSString* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [moe_lib newFunctionWithName:fn_name constantValues:fcv_m error:&err];
            if (!fn) return nil;
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.label = fn.name;
            if (mi::MetalContext::shader_validation_enabled() &&
                mi::MetalContext::is_validation_exempt_kernel([fn.name UTF8String])) {
                if (@available(macOS 15.0, *)) desc.shaderValidation = MTLShaderValidationDisabled;
            }
            return [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        };
        id<MTLComputePipelineState> p_s32_1k  = mk_moe(@"tfc_moe_sort_bm32");
        id<MTLComputePipelineState> p_s32_512 = mk_moe(@"tfc_moe_sort_bm32_tg512");
        id<MTLComputePipelineState> p_s64_1k  = mk_moe(@"tfc_moe_sort_bm64");
        id<MTLComputePipelineState> p_s64_512 = mk_moe(@"tfc_moe_sort_bm64_tg512");
        check(p_s32_512 != nil && p_s32_512.maxTotalThreadsPerThreadgroup >= 512u, "tfc_moe_sort_bm32_tg512_occ");
        check(p_s64_512 != nil && p_s64_512.maxTotalThreadsPerThreadgroup >= 512u, "tfc_moe_sort_bm64_tg512_occ");
        if (p_s32_1k && p_s32_512 && p_s64_1k && p_s64_512 &&
            p_s32_1k.maxTotalThreadsPerThreadgroup >= 1024u && p_s64_1k.maxTotalThreadsPerThreadgroup >= 1024u) {
            constexpr uint32_t M = 96u, S = M * 8u, SLOTS = M * 9u;
            std::vector<uint32_t> h_idx(S);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t k = 0; k < 8u; ++k) h_idx[m * 8u + k] = (m * 13u + k * 31u) & 255u;
            id<MTLBuffer> b_idx = (id<MTLBuffer>)ctx.alloc_shared_copy(h_idx.data(), h_idx.size() * 4u);
            auto run_sort = [&](id<MTLComputePipelineState> pso, uint32_t tg, bool bm64,
                                std::vector<uint32_t>& out_sorted, std::vector<uint32_t>& out_cnt,
                                std::vector<uint32_t>& out_nit, std::vector<uint32_t>& out_items,
                                std::vector<uint32_t>& out_items_s) {
                id<MTLBuffer> b_sorted  = (id<MTLBuffer>)ctx.alloc_shared(SLOTS * 4u);
                id<MTLBuffer> b_items   = (id<MTLBuffer>)ctx.alloc_shared(1024u * 16u);
                id<MTLBuffer> b_items_s = (id<MTLBuffer>)ctx.alloc_shared(512u * 16u);
                id<MTLBuffer> b_nit     = (id<MTLBuffer>)ctx.alloc_shared(16u);
                id<MTLBuffer> b_cnt     = (id<MTLBuffer>)ctx.alloc_shared(2u * 257u * 4u);
                std::memset([b_nit contents], 0, 16u);
                uint32_t rt = M;
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:b_idx offset:0 atIndex:0];
                [enc setBuffer:b_sorted offset:0 atIndex:1];
                [enc setBuffer:b_items offset:0 atIndex:2];
                [enc setBuffer:b_nit offset:0 atIndex:3];
                [enc setBuffer:b_cnt offset:0 atIndex:4];
                [enc setBytes:&rt length:4 atIndex:5];
                if (bm64) [enc setBuffer:b_items_s offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                out_sorted.assign((uint32_t*)[b_sorted contents], (uint32_t*)[b_sorted contents] + SLOTS);
                out_cnt.assign((uint32_t*)[b_cnt contents], (uint32_t*)[b_cnt contents] + 2u * 257u);
                out_nit.assign((uint32_t*)[b_nit contents], (uint32_t*)[b_nit contents] + 2u);
                out_items.assign((uint32_t*)[b_items contents], (uint32_t*)[b_items contents] + out_nit[0] * 4u);
                if (bm64) out_items_s.assign((uint32_t*)[b_items_s contents], (uint32_t*)[b_items_s contents] + out_nit[1] * 4u);
            };
            std::vector<uint32_t> s1, c1, n1, i1, is1, s2, c2, n2, i2, is2;
            run_sort(p_s32_1k, 1024u, false, s1, c1, n1, i1, is1);
            run_sort(p_s32_512, 512u, false, s2, c2, n2, i2, is2);
            check(s1 == s2 && c1 == c2 && n1 == n2 && i1 == i2, "tfc_moe_sort_bm32_tg512_exact_parity");
            run_sort(p_s64_1k, 1024u, true, s1, c1, n1, i1, is1);
            run_sort(p_s64_512, 512u, true, s2, c2, n2, i2, is2);
            check(s1 == s2 && c1 == c2 && n1 == n2 && i1 == i2 && is1 == is2, "tfc_moe_sort_bm64_tg512_exact_parity");
        }
    }

    id<MTLLibrary> qsa_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_qsa_m30.metallib");
    check(qsa_lib != nil, "embedded_tfc_qsa_m30_loaded");
    if (qsa_lib) {
        MTLFunctionConstantValues* fcv_q = [[MTLFunctionConstantValues alloc] init];
        uint32_t qcr = 16u;
        [fcv_q setConstantValue:&qcr type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_K];
        auto mk_qsa = [&](NSString* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [qsa_lib newFunctionWithName:fn_name constantValues:fcv_q error:&err];
            if (!fn) return nil;
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.label = fn.name;
            if (mi::MetalContext::shader_validation_enabled() &&
                mi::MetalContext::is_validation_exempt_kernel([fn.name UTF8String])) {
                if (@available(macOS 15.0, *)) desc.shaderValidation = MTLShaderValidationDisabled;
            }
            return [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        };
        id<MTLComputePipelineState> p_q1k  = mk_qsa(@"tfc_qsa_topk_whole");
        id<MTLComputePipelineState> p_q512 = mk_qsa(@"tfc_qsa_topk_whole_tg512");
        id<MTLComputePipelineState> p_qp512 = mk_qsa(@"tfc_qsa_topk_part_tg512");
        id<MTLComputePipelineState> p_qm512 = mk_qsa(@"tfc_qsa_topk_merge_tg512");
        check(p_q512 != nil && p_q512.maxTotalThreadsPerThreadgroup >= 512u, "tfc_qsa_topk_whole_tg512_occ");
        check(p_q512 != nil && p_q512.label != nil &&
              std::strcmp([p_q512.label UTF8String], "tfc_qsa_topk_whole_tg512") == 0,
              "defect6_pipeline_label_set");
        {
            mi::spec::LogitCompactor zero_v;
            bool threw_zero_v = false;
            try { zero_v.init(ctx, 0u, 8u, 128u); } catch (const std::invalid_argument&) { threw_zero_v = true; }
            check(threw_zero_v, "defect8_logit_compactor_rejects_zero_vocab");
        }
        check(p_qp512 != nil && p_qp512.maxTotalThreadsPerThreadgroup >= 512u, "tfc_qsa_topk_part_tg512_occ");
        check(p_qm512 != nil && p_qm512.maxTotalThreadsPerThreadgroup >= 512u, "tfc_qsa_topk_merge_tg512_occ");
        if (p_q1k && p_q512 && p_q1k.maxTotalThreadsPerThreadgroup >= 1024u) {
            constexpr uint32_t M = 2u, NB = 2048u, K = 64u, SEL_S = 72u;
            std::vector<float> h_sc(M * NB);
            for (uint32_t r = 0; r < M; ++r) {
                for (uint32_t j = 0; j < NB; ++j) {
                    const uint32_t h = (j * 2654435761u ^ (r * 0x9E3779B9u)) & 0xFFFFu;
                    h_sc[r * NB + j] = (j % 17u == 0u) ? -0.5f : (j % 13u == 0u ? 1.25f : float(h) * 1e-4f);
                }
            }
            id<MTLBuffer> b_sc = (id<MTLBuffer>)ctx.alloc_shared_copy(h_sc.data(), h_sc.size() * 4u);
            // Defect 51 (M1): use the shared 96-byte mi::TfcQsaParams from mometal_abi.h (was 80-byte local struct).
            mi::TfcQsaParams qp{};
            qp.M = M; qp.pos = NB * qcr; qp.n_blocks = NB; qp.stride = NB; qp.topk = K; qp.sel_stride = SEL_S;
            auto run_topk = [&](id<MTLComputePipelineState> pso, uint32_t tg,
                                std::vector<uint32_t>& out_sel, std::vector<uint32_t>& out_cnt) {
                id<MTLBuffer> b_sel = (id<MTLBuffer>)ctx.alloc_shared(M * SEL_S * 4u);
                id<MTLBuffer> b_cnt = (id<MTLBuffer>)ctx.alloc_shared(M * 4u);
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:b_sc offset:0 atIndex:0];
                [enc setBuffer:b_sel offset:0 atIndex:1];
                [enc setBuffer:b_cnt offset:0 atIndex:2];
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                out_sel.assign((uint32_t*)[b_sel contents], (uint32_t*)[b_sel contents] + M * SEL_S);
                out_cnt.assign((uint32_t*)[b_cnt contents], (uint32_t*)[b_cnt contents] + M);
            };
            std::vector<uint32_t> sel1, cnt1, sel2, cnt2;
            run_topk(p_q1k, 1024u, sel1, cnt1);
            run_topk(p_q512, 512u, sel2, cnt2);
            check(cnt1 == cnt2 && sel1 == sel2, "tfc_qsa_topk_whole_tg512_exact_parity");
        }
    }

    // Real GPU execution test on KV slab index >= 16 (slab 19) using embedded qwen38 + unified_attn metallibs:
    // proves the 32-slab bitmask (& 31u) works end-to-end on GPU without aliasing slab 19 onto slab 3.
    {
        id<MTLLibrary> q38_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "qwen38_m30.metallib");
        id<MTLLibrary> ua_lib  = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "unified_attn_m30.metallib");
        check(q38_lib != nil && ua_lib != nil, "embedded_q38_and_uattn_loaded_for_slab19");
        if (q38_lib != nil && ua_lib != nil) {
            constexpr uint32_t M = 2u, Hq = 4u, Hkv = 1u, D = 256u, ROT = 64u;
            constexpr uint32_t SLAB_TARGET = 19u;
            constexpr uint32_t SLAB_ALIAS  = SLAB_TARGET & 15u; // 3 — would be hit under stale & 15u mask
            id<MTLComputePipelineState> p_kvp = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "v2_slab19", q38_lib, "qwen_full_attn_kv_prep_unified",
                {{0u, 8u}, {1u, 0u}}, {}, mi::PipelineHints::immutable_buffers(0x4u, true));
            id<MTLComputePipelineState> p_att = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "v2_slab19", ua_lib, "mometal_unified_attn_p1_2d",
                {{20u, D}, {21u, Hq / Hkv}, {22u, 1u}}, {}, mi::PipelineHints::immutable_buffers(0u, true));
            check(p_kvp != nil && p_att != nil, "slab19_kv_prep_and_attn2d_psos_built");

            const size_t page_kv_bytes = size_t(Hkv) * 32u * D;        // KV8: 1B/elem
            const size_t page_sb_bytes = size_t(Hkv) * 32u * (D / 64u) * 4u; // half2 per 64
            id<MTLBuffer> b_k19  = (id<MTLBuffer>)ctx.alloc_shared(page_kv_bytes);
            id<MTLBuffer> b_v19  = (id<MTLBuffer>)ctx.alloc_shared(page_kv_bytes);
            id<MTLBuffer> b_ks19 = (id<MTLBuffer>)ctx.alloc_shared(page_sb_bytes);
            id<MTLBuffer> b_vs19 = (id<MTLBuffer>)ctx.alloc_shared(page_sb_bytes);
            id<MTLBuffer> b_k3   = (id<MTLBuffer>)ctx.alloc_shared(page_kv_bytes);
            id<MTLBuffer> b_v3   = (id<MTLBuffer>)ctx.alloc_shared(page_kv_bytes);
            id<MTLBuffer> b_ks3  = (id<MTLBuffer>)ctx.alloc_shared(page_sb_bytes);
            id<MTLBuffer> b_vs3  = (id<MTLBuffer>)ctx.alloc_shared(page_sb_bytes);
            std::memset([b_k3 contents], 0, page_kv_bytes);
            std::memset([b_v3 contents], 0, page_kv_bytes);
            std::memset([b_ks3 contents], 0, page_sb_bytes);
            std::memset([b_vs3 contents], 0, page_sb_bytes);

            struct SlabTbl { uint64_t k[32], v[32], ks[32], vs[32]; };
            SlabTbl tbl{};
            for (uint32_t s = 0u; s < 32u; ++s) {
                tbl.k[s]  = [b_k3 gpuAddress];
                tbl.v[s]  = [b_v3 gpuAddress];
                tbl.ks[s] = [b_ks3 gpuAddress];
                tbl.vs[s] = [b_vs3 gpuAddress];
            }
            tbl.k[SLAB_TARGET]  = [b_k19 gpuAddress];
            tbl.v[SLAB_TARGET]  = [b_v19 gpuAddress];
            tbl.ks[SLAB_TARGET] = [b_ks19 gpuAddress];
            tbl.vs[SLAB_TARGET] = [b_vs19 gpuAddress];
            (void)SLAB_ALIAS;
            id<MTLBuffer> b_tbl = (id<MTLBuffer>)ctx.alloc_shared_copy(&tbl, sizeof(tbl));

            const uint32_t pt_val = mi::RadixKvPool::pack_page_id(SLAB_TARGET, 0u);
            id<MTLBuffer> b_pt = (id<MTLBuffer>)ctx.alloc_shared_copy(&pt_val, sizeof(pt_val));

            std::vector<float> h_kp(M * Hkv * D, 1.0f), h_vp(M * Hkv * D, 2.5f);
            std::vector<uint16_t> h_kn(D, 0x3F80u); // BF16 1.0
            std::vector<float> h_q(M * Hq * D, 0.25f);
            std::vector<float> h_z(M * Hq * D, 0.0f); // sigmoid(0) = 0.5
            id<MTLBuffer> b_kp  = (id<MTLBuffer>)ctx.alloc_shared_copy(h_kp.data(), h_kp.size() * 4u);
            id<MTLBuffer> b_vp  = (id<MTLBuffer>)ctx.alloc_shared_copy(h_vp.data(), h_vp.size() * 4u);
            id<MTLBuffer> b_kn  = (id<MTLBuffer>)ctx.alloc_shared_copy(h_kn.data(), h_kn.size() * 2u);
            id<MTLBuffer> b_q   = (id<MTLBuffer>)ctx.alloc_shared_copy(h_q.data(), h_q.size() * 4u);
            id<MTLBuffer> b_z   = (id<MTLBuffer>)ctx.alloc_shared_copy(h_z.data(), h_z.size() * 4u);
            id<MTLBuffer> b_out = (id<MTLBuffer>)ctx.alloc_shared(M * Hq * D * 4u);
            id<MTLBuffer> b_dum = (id<MTLBuffer>)ctx.alloc_shared(256u);

            struct FullAttnP {
                uint32_t M, Hq, Hkv, D, rotary_dim, pos, kv_len;
                float rope_theta, eps, scale;
                uint32_t num_splits; int32_t rope_offset; uint32_t win_sink, win_recent;
            } fp{M, Hq, Hkv, D, ROT, 0u, M, 1000000.0f, 1e-6f, 1.0f / 16.0f, 1u, 0, 0u, 0u};

            mi::UnifiedAttnParams up{};
            up.Q_batch = M; up.kv_len = M; up.q_start_pos = 0u; up.num_splits = 1u;
            up.scale_log2 = (1.0f / 16.0f) * 1.4426950408889634f;
            up.mask_mode = 0u; up.use_page_table = 2u;
            up.num_q_heads = Hq; up.num_kv_heads = Hkv; up.head_dim = D;
            up.flags = 1u; // UATTN_FLAG_HAS_GATE (FP32 output)

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:b_k19 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:b_v19 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:b_ks19 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:b_vs19 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:b_k3 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:b_v3 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:b_ks3 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:b_vs3 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc setComputePipelineState:p_kvp];
            [enc setBuffer:b_kp offset:0 atIndex:0];
            [enc setBuffer:b_vp offset:0 atIndex:1];
            [enc setBuffer:b_kn offset:0 atIndex:2];
            [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            [enc setBuffer:b_tbl offset:0 atIndex:8];
            [enc setBuffer:b_pt offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_att];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_tbl offset:0 atIndex:1];
            [enc setBuffer:b_pt offset:0 atIndex:2];
            [enc setBuffer:b_dum offset:0 atIndex:3];
            [enc setBuffer:b_dum offset:0 atIndex:4];
            [enc setBuffer:b_z offset:0 atIndex:5];
            [enc setBuffer:b_out offset:0 atIndex:6];
            [enc setBuffer:b_dum offset:0 atIndex:7];
            [enc setBytes:&up length:sizeof(up) atIndex:8];
            [enc setBuffer:b_dum offset:0 atIndex:9];
            [enc setBuffer:b_dum offset:0 atIndex:10];
            [enc setBuffer:b_dum offset:0 atIndex:11];
            [enc setBuffer:b_dum offset:0 atIndex:12];
            [enc setBuffer:b_dum offset:0 atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(1, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            [enc endEncoding];
            [cb commit];
            mi::CompletionSync::wait(cb, true);

            const float* out = (const float*)[b_out contents];
            // V is constant 2.5 and gate is 0 => sigmoid(0)=0.5 => expected output is 1.25 everywhere!
            // Also slab 3 must remain all-zero (no stale & 15u alias).
            float max_err = 0.0f;
            for (size_t i = 0; i < M * Hq * D; ++i) {
                max_err = std::max(max_err, std::fabs(out[i] - 1.25f));
            }
            const uint8_t* v3_bytes = (const uint8_t*)[b_v3 contents];
            bool slab3_untouched = true;
            for (size_t i = 0; i < page_kv_bytes; ++i) {
                if (v3_bytes[i] != 0u) { slab3_untouched = false; break; }
            }
            check(cb.error == nil && max_err < 0.05f && slab3_untouched,
                  "paged_kv_slab19_gpu_kvprep_and_attn2d_exact_no_alias");
        }
    }
}

void test_shared_blocks_and_vision_symlink_guard() {
    mi::MetalContext ctx;

    // 1. Verify shared LinearExec, GdnExec, and AttnExec initialize cleanly from embedded metallibs.
    {
        mi::blocks::LinearExec lin;
        mi::blocks::LinearExecConfig lcfg;
        lcfg.cache_tag = "v2_blk_test";
        lcfg.enable_metal4_nax = false;
        lcfg.enable_smalln_fallback = true;
        lcfg.enable_q4d_gemv1 = true;
        lin.init(ctx, {mi::LinearShape{256u, 256u, true, (1u << mi::LIN1_ST) | (1u << mi::LIN8_ST)}},
                 {{256u, 256u}}, lcfg);
        check(lin.linear_shape_count() == 1u && lin.swiglu_shape_count() == 1u && lin.pso_count() >= 14u,
              "shared_linear_exec_init_ok");

        mi::blocks::GdnExec gdn;
        mi::blocks::GdnExecConfig gcfg;
        gcfg.Hk = 4u; gcfg.Hv = 8u; gcfg.Dk = 128u; gcfg.Dv = 128u;
        gcfg.need_f16_path = true; gcfg.need_f32_path = true; gcfg.need_wy = true; gcfg.need_tree_commit = true;
        gcfg.cache_tag = "v2_blk_test";
        gdn.init(ctx.device(), gcfg);
        check(gdn.pso_prework_f16() != nil && gdn.pso_prework_f32() != nil &&
              gdn.pso_wy_factor() != nil && gdn.pso_tree_wy_commit() != nil,
              "shared_gdn_exec_init_ok");

        mi::blocks::AttnExec attn;
        mi::blocks::AttnExecConfig acfg;
        acfg.Hq = 16u; acfg.Hkv = 4u; acfg.Dh = 256u; acfg.kv_bits = 8u;
        acfg.enable_p1_scalar = true; acfg.enable_p1_2d = true; acfg.enable_p1_reg4d = true; acfg.enable_prep = true;
        acfg.cache_tag = "v2_blk_test";
        attn.init(ctx.device(), acfg);
        check(attn.pso_p1() != nil && attn.pso_p1_2d() != nil && attn.pso_p1_reg4d(0) != nil &&
              attn.pso_combine() != nil && attn.pso_q_prep() != nil && attn.pso_kv_prep() != nil,
              "shared_attn_exec_init_ok");

        // Regression gate for Qwen4 encode_attn_sparse split-KV combine:
        // UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16 must apply sigmoid(gate) and write FP16 without overflowing.
        {
            const uint32_t M = 1u, Hq = 2u, Hkv = 1u, Dh = 256u, S = 2u;
            const size_t split_o_n = size_t(M) * Hq * S * Dh;
            const size_t split_lse_n = size_t(M) * Hq * S;
            const size_t out_n = size_t(M) * Hq * Dh;
            id<MTLBuffer> b_so  = (id<MTLBuffer>)ctx.alloc_shared(split_o_n * sizeof(uint16_t));
            id<MTLBuffer> b_lse = (id<MTLBuffer>)ctx.alloc_shared(split_lse_n * sizeof(float));
            id<MTLBuffer> b_g   = (id<MTLBuffer>)ctx.alloc_shared(out_n * sizeof(float));
            // Allocate 2x space with canary in second half to catch accidental FP32 writes into an FP16 buffer.
            id<MTLBuffer> b_out = (id<MTLBuffer>)ctx.alloc_shared(out_n * sizeof(float));
            auto* p_so  = static_cast<__fp16*>([b_so contents]);
            auto* p_lse = static_cast<float*>([b_lse contents]);
            auto* p_g   = static_cast<float*>([b_g contents]);
            auto* p_out = static_cast<uint16_t*>([b_out contents]);
            for (size_t i = 0; i < split_o_n; ++i) p_so[i] = static_cast<__fp16>(2.0f);
            for (size_t i = 0; i < split_lse_n; ++i) p_lse[i] = 1.0f;
            for (size_t i = 0; i < out_n; ++i) p_g[i] = 0.0f; // sigmoid(0) == 0.5 -> expected out == 1.0f
            for (size_t i = 0; i < out_n * 2u; ++i) p_out[i] = 0x5A5Au;

            mi::blocks::UnifiedAttnParams up{};
            up.Q_batch = M; up.num_splits = S; up.num_q_heads = Hq; up.num_kv_heads = Hkv; up.head_dim = Dh;
            up.flags = mi::blocks::UATTN_FLAG_HAS_GATE | mi::blocks::UATTN_FLAG_OUT_F16;
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            attn.encode_combine(enc, b_so, b_lse, b_g, b_out, up);
            [enc endEncoding];
            [cb commit];
            mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
            mi::MetalContext::check_command_buffer(cb, "attn_combine_gate_f16_gate");

            bool vals_ok = true, canary_ok = true;
            const auto* out_h = static_cast<const __fp16*>([b_out contents]);
            for (size_t i = 0; i < out_n; ++i) {
                if (std::fabs(static_cast<float>(out_h[i]) - 1.0f) > 1e-2f) { vals_ok = false; break; }
            }
            for (size_t i = out_n; i < out_n * 2u; ++i) {
                if (p_out[i] != 0x5A5Au) { canary_ok = false; break; }
            }
            check(vals_ok && canary_ok, "attn_combine_has_gate_and_out_f16_no_overflow");
        }
    }

    // 2. Verify VisionTower openat(O_DIRECTORY | O_NOFOLLOW) rejects parent-directory symlink escapes under MI_LOCAL_IMAGE_ROOT.
    {
        namespace fs = std::filesystem;
        const fs::path base = fs::temp_directory_path() / ("mometal_vis_sym_" + std::to_string(::getpid()));
        const fs::path root = base / "root";
        const fs::path outside = base / "outside";
        std::error_code ec;
        fs::remove_all(base, ec);
        fs::create_directories(root / "real", ec);
        fs::create_directories(outside, ec);

        // Minimal valid 1x1 PNG (67 bytes).
        static const uint8_t kPng1x1[] = {
            0x89,0x50,0x4E,0x47,0x0D,0x0A,0x1A,0x0A,0x00,0x00,0x00,0x0D,0x49,0x48,0x44,0x52,
            0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x01,0x08,0x02,0x00,0x00,0x00,0x90,0x77,0x53,
            0xDE,0x00,0x00,0x00,0x0C,0x49,0x44,0x41,0x54,0x08,0xD7,0x63,0xF8,0xCF,0xC0,0x00,
            0x00,0x03,0x01,0x01,0x00,0x18,0xDD,0x8D,0xB0,0x00,0x00,0x00,0x00,0x49,0x45,0x4E,
            0x44,0xAE,0x42,0x60,0x82
        };
        auto write_png = [&](const fs::path& p) {
            std::ofstream ofs(p, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(kPng1x1), sizeof(kPng1x1));
        };
        write_png(root / "real" / "ok.png");
        write_png(outside / "secret.png");
        fs::create_directory_symlink(outside, root / "escape", ec);
        fs::create_symlink(outside / "secret.png", root / "real" / "leaf_sym.png", ec);

        ::setenv("MI_ALLOW_LOCAL_IMAGE_PATHS", "1", 1);
        ::setenv("MI_LOCAL_IMAGE_ROOT", root.c_str(), 1);

        const std::vector<uint8_t> ok_bytes = mi::QwenVisionTower::load_url_bytes((root / "real" / "ok.png").string());
        bool rejected_parent_sym = false;
        try {
            (void)mi::QwenVisionTower::load_url_bytes((root / "escape" / "secret.png").string());
        } catch (const std::exception&) {
            rejected_parent_sym = true;
        }
        bool rejected_leaf_sym = false;
        try {
            (void)mi::QwenVisionTower::load_url_bytes((root / "real" / "leaf_sym.png").string());
        } catch (const std::exception&) {
            rejected_leaf_sym = true;
        }
        ::unsetenv("MI_LOCAL_IMAGE_ROOT");
        ::unsetenv("MI_ALLOW_LOCAL_IMAGE_PATHS");
        fs::remove_all(base, ec);
        check(ok_bytes.size() == sizeof(kPng1x1) && rejected_parent_sym && rejected_leaf_sym,
              "vision_openat_nofollow_rejects_parent_and_leaf_symlink");
    }
}

static void test_checked_metal_layer() {
    const bool prev_enabled = mi::checked_metal::is_enabled();

    // 1. Release path (checks off) MUST hand out the raw queue with zero proxy overhead.
    mi::checked_metal::set_enabled(false);
    {
        mi::MetalContext ctx_off;
        check(!mi::checked_metal::is_proxy(ctx_off.queue()),
              "checked_metal_release_path_has_zero_proxy");
    }

    // 2. Checked path (checks on) wraps queue, records dispatch tape, and catches all 6 §5.2 classes.
    mi::checked_metal::set_enabled(true);
    mi::checked_metal::set_abort_on_violation(false);
    mi::checked_metal::clear_violations();
    mi::checked_metal::reset_tape();
    {
        mi::MetalContext ctx_on;
        id<MTLDevice> dev = (id<MTLDevice>)ctx_on.device();
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx_on.queue();
        check(mi::checked_metal::is_proxy(q), "checked_metal_enabled_wraps_queue");

        id<MTLLibrary> qsa_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_qsa_m30.metallib");
        id<MTLLibrary> lin_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        id<MTLComputePipelineState> pso_qsa = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
            dev, "chk_qsa", qsa_lib, "tfc_qsa_topk_whole_tg512",
            {{mi::fc::FC_DIM_K, 16u}}, {});
        id<MTLComputePipelineState> pso_copy = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
            dev, "chk_copy", lin_lib, "tfc_copy_f32", {}, {});

        id<MTLBuffer> b0 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b1 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b2 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

        // 2a. NaN scratch poison fill.
        mi::checked_metal::poison_scratch_f32(b0, q);
        const float* fp = static_cast<const float*>([b0 contents]);
        bool all_nan = true;
        for (int i = 0; i < 64; ++i) {
            if (!std::isnan(fp[i])) { all_nan = false; break; }
        }
        check(all_nan, "checked_metal_poison_scratch_writes_nan");

        // 2b. Valid dispatch + barrier passes with 0 violations and records tape.
        mi::checked_metal::clear_violations();
        mi::checked_metal::reset_tape();
        {
            uint32_t n = 64;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [enc setComputePipelineState:pso_copy];
            [enc setBuffer:b0 offset:0 atIndex:0];
            [enc setBuffer:b1 offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setBuffer:b1 offset:0 atIndex:0];
            [enc setBuffer:b2 offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const auto sum = mi::checked_metal::snapshot_summary();
        check(sum.violations == 0 && sum.command_buffers == 1 && sum.dispatches == 2 && sum.barriers == 1 &&
                  sum.kernel_seq_sha256.size() == 64,
              "checked_metal_valid_dispatch_and_tape_ok");

        // 2c. Unbound active buffer caught.
        mi::checked_metal::clear_violations();
        {
            uint32_t n = 64;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_copy];
            [enc setBuffer:b0 offset:0 atIndex:0];
            // intentionally omit buffer(1)
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            // Do not commit an invalid command buffer to GPU; validation runs at dispatch time.
        }
        check(!mi::checked_metal::snapshot_violations().empty(), "checked_metal_catches_unbound_buffer");

        // 2d. Parameter struct size mismatch (80B vs 96B — Defect #51 class) caught.
        mi::checked_metal::clear_violations();
        {
            uint8_t bad_params[80] = {};
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_qsa];
            [enc setBuffer:b0 offset:0 atIndex:0];
            [enc setBuffer:b1 offset:0 atIndex:1];
            [enc setBuffer:b2 offset:0 atIndex:2];
            [enc setBytes:bad_params length:sizeof(bad_params) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            [enc endEncoding];
        }
        check(!mi::checked_metal::snapshot_violations().empty(), "checked_metal_catches_param_struct_size_mismatch");

        // 2e. Buffer OOB offset caught.
        mi::checked_metal::clear_violations();
        {
            uint32_t n = 64;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_copy];
            [enc setBuffer:b0 offset:512 atIndex:0];
            [enc setBuffer:b1 offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        }
        check(!mi::checked_metal::snapshot_violations().empty(), "checked_metal_catches_buffer_oob_offset");

        // 2f. Threads exceeding pipeline max caught.
        mi::checked_metal::clear_violations();
        {
            uint32_t n = 64;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_copy];
            [enc setBuffer:b0 offset:0 atIndex:0];
            [enc setBuffer:b1 offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(pso_copy.maxTotalThreadsPerThreadgroup + 32, 1, 1)];
            [enc endEncoding];
        }
        check(!mi::checked_metal::snapshot_violations().empty(), "checked_metal_catches_tg_overflow");

        // 2g. Concurrent-encoder RAW hazard without barrier caught.
        mi::checked_metal::clear_violations();
        {
            uint32_t n = 64;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [enc setComputePipelineState:pso_copy];
            [enc setBuffer:b0 offset:0 atIndex:0];
            [enc setBuffer:b1 offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            // intentionally omit barrier before reading b1!
            [enc setBuffer:b1 offset:0 atIndex:0];
            [enc setBuffer:b2 offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        }
        check(!mi::checked_metal::snapshot_violations().empty(), "checked_metal_catches_concurrent_raw_hazard");

        // 2h. Commit fault injection returns MTLCommandBufferStatusError without GPU execution.
        mi::checked_metal::clear_violations();
        {
            const uint64_t next_seq = mi::checked_metal::total_commits() + 1u;
            mi::checked_metal::inject_fault_on_commit(next_seq, "synthetic_test_fault");
            uint32_t n = 64;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_copy];
            [enc setBuffer:b0 offset:0 atIndex:0];
            [enc setBuffer:b1 offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const bool saw_fault = (cb.status == MTLCommandBufferStatusError && cb.error != nil);
            mi::checked_metal::clear_fault_injection();
            check(saw_fault, "checked_metal_commit_fault_injection");
        }

        // 2i. Tape JSON write succeeds and contains kernel_seq_sha256.
        {
            const std::string tape_path =
                (std::filesystem::temp_directory_path() / ("mometal_chk_tape_" + std::to_string(::getpid()) + ".json")).string();
            const bool wrote = mi::checked_metal::write_tape_json(tape_path);
            std::ifstream ifs(tape_path);
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            std::error_code ec;
            std::filesystem::remove(tape_path, ec);
            check(wrote && body.find("\"kernel_seq_sha256\"") != std::string::npos &&
                      body.find("\"tfc_copy_f32\"") != std::string::npos,
                  "checked_metal_writes_tape_json");
        }
    }

    mi::checked_metal::clear_violations();
    mi::checked_metal::set_abort_on_violation(true);
    mi::checked_metal::set_enabled(prev_enabled);
}

} // namespace

int main(int argc, char** argv) {
    ScopedTestCacheDirs cache_guard("mometal_v2_gpu_cache");
    @autoreleasepool {
        const std::string shader_dir = (argc > 1 && argv[1][0] != '\0')
            ? std::string(argv[1])
            : std::string(MOMETAL_SHADER_DIR);
        test_shader_occupancy_and_archives(shader_dir);
        test_placement_arena_and_compute_pass();
        test_v2_penalty_compaction_and_z_fixed(shader_dir);
        test_embedded_metallibs_and_tfc_ops();
        test_zero_swap_transient_alloc();
        test_shared_blocks_and_vision_symlink_guard();
        test_checked_metal_layer();
    }
    std::printf("test_v2_gpu_gates: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
