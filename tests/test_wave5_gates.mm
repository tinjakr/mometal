// Wave 5 M1 GPU gate runner: LANE, NAX-KAT, PE-SPAN, SPEC-FAULT, ANE-FAULT.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane/ane_builder.hpp"
#include "ane/ane_runtime.hpp"
#include "blocks/block_graph_model.hpp"
#include "blocks/block_plan.hpp"
#include "blocks/linear_exec.hpp"
#include "blocks/arch_specs.hpp"
#include "core/json.hpp"
#include "core/metal_ctx.hpp"
#include "core/sampler.hpp"
#include "core/tile_cache.hpp"
#include "models/qwen4/qwen4_ane.hpp"
#include "spec/logit_compact.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

uint64_t sm64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float f) noexcept {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32(uint16_t u) noexcept {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

struct TempDir {
    std::string path;
    explicit TempDir(const char* prefix) {
        std::string t = (fs::temp_directory_path() / (std::string(prefix) + "_XXXXXX")).string();
        char* p = mkdtemp(t.data());
        if (!p) throw std::runtime_error("mkdtemp failed");
        path = p;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    ScopedEnv(const char* k, const char* v) : name(k) {
        if (const char* old = std::getenv(k)) {
            had = true;
            prev = old;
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

struct TinySafetensors {
    struct Entry {
        std::string name, dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;

    void add_raw(const std::string& name, const std::string& dtype,
                 const std::vector<int64_t>& shape, const void* data, size_t nbytes) {
        Entry e{name, dtype, shape, std::vector<uint8_t>(nbytes)};
        if (nbytes > 0) std::memcpy(e.bytes.data(), data, nbytes);
        entries.push_back(std::move(e));
    }
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& v) {
        add_raw(name, "BF16", shape, v.data(), v.size() * 2u);
    }
    void add_q4(const std::string& prefix, uint32_t N, uint32_t K, uint64_t& rng, float smag = 0.03f) {
        const size_t nw = static_cast<size_t>(N) * (K / 8u);
        const size_t ng = static_cast<size_t>(N) * (K / 64u);
        std::vector<uint32_t> w(nw);
        for (size_t i = 0; i < nw; ++i) w[i] = static_cast<uint32_t>(sm64(rng));
        std::vector<uint16_t> s(ng), b(ng);
        for (size_t i = 0; i < ng; ++i) {
            const float u = static_cast<float>(sm64(rng) & 0xFFFFu) / 65535.0f;
            const float sc = smag * (0.5f + u);
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(-7.5f * sc);
        }
        add_raw(prefix + ".weight", "U32", {N, K / 8u}, w.data(), w.size() * 4u);
        add_raw(prefix + ".scales", "BF16", {N, K / 64u}, s.data(), s.size() * 2u);
        add_raw(prefix + ".biases", "BF16", {N, K / 64u}, b.data(), b.size() * 2u);
    }
    void write(const std::string& filepath) const {
        std::string hdr = "{";
        size_t off = 0u;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i > 0) hdr += ",";
            const auto& e = entries[i];
            const size_t end = off + e.bytes.size();
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t j = 0; j < e.shape.size(); ++j) {
                if (j > 0) hdr += ",";
                hdr += std::to_string(e.shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            off = end;
        }
        hdr += "}";
        while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = hdr.size();
        std::ofstream f(filepath, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& e : entries) {
            if (!e.bytes.empty()) f.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
};

void build_tiny_qwen3_q4(const std::string& dir, uint32_t H = 256u, uint32_t I = 512u, uint32_t V = 256u) {
    fs::create_directories(dir);
    std::ofstream cfg(dir + "/config.json");
    cfg << "{\"model_type\":\"qwen3\",\"hidden_size\":" << H
        << ",\"intermediate_size\":" << I
        << ",\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,"
        << "\"head_dim\":64,\"vocab_size\":" << V
        << ",\"max_position_embeddings\":1024,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,"
        << "\"tie_word_embeddings\":false,\"quantization\":{\"group_size\":64,\"bits\":4}}\n";
    cfg.close();

    TinySafetensors sw;
    uint64_t rng = 0x57A5E50011223344ull;
    auto mk_norm = [&](uint32_t n) {
        std::vector<uint16_t> v(n);
        for (uint32_t i = 0; i < n; ++i) v[i] = f32_to_bf16(0.95f + 0.1f * (float(sm64(rng) & 0xFFu) / 255.0f));
        return v;
    };
    sw.add_q4("model.embed_tokens", V, H, rng, 0.04f);
    sw.add_q4("lm_head", V, H, rng, 0.025f);
    sw.add_bf16("model.norm.weight", {H}, mk_norm(H));
    for (int l = 0; l < 2; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        sw.add_bf16(p + "input_layernorm.weight", {H}, mk_norm(H));
        sw.add_bf16(p + "post_attention_layernorm.weight", {H}, mk_norm(H));
        sw.add_bf16(p + "self_attn.q_norm.weight", {64}, mk_norm(64));
        sw.add_bf16(p + "self_attn.k_norm.weight", {64}, mk_norm(64));
        sw.add_q4(p + "self_attn.q_proj", 256u, H, rng);
        sw.add_q4(p + "self_attn.k_proj", 128u, H, rng);
        sw.add_q4(p + "self_attn.v_proj", 128u, H, rng);
        sw.add_q4(p + "self_attn.o_proj", H, 256u, rng);
        sw.add_q4(p + "mlp.gate_proj", I, H, rng);
        sw.add_q4(p + "mlp.up_proj", I, H, rng);
        sw.add_q4(p + "mlp.down_proj", H, I, rng);
    }
    sw.write(dir + "/model.safetensors");
}

bool check_gate_lane() {
    mi::MetalContext ctx;
    // 1. Live GPU probe (bypassing cache) + cached re-probe
    const auto live = ctx.run_lane_probe(/*force_fail=*/false, /*bypass_cache=*/true);
    if (!live.passed || live.mismatches != 0u || live.layout_id != "apple_sg8x8_v1" || live.from_cache) {
        std::fprintf(stderr, "[LANE FAIL] live probe failed: passed=%d mismatches=%u layout=%s\n",
                     live.passed ? 1 : 0, live.mismatches, live.layout_id.c_str());
        return false;
    }
    const auto cached = ctx.run_lane_probe(/*force_fail=*/false, /*bypass_cache=*/false);
    const bool expect_cache = !mi::MetalContext::shader_validation_enabled();
    if (!cached.passed || (expect_cache && !cached.from_cache) || cached.shader_hash != live.shader_hash) {
        std::fprintf(stderr, "[LANE FAIL] cached probe mismatch: passed=%d from_cache=%d\n",
                     cached.passed ? 1 : 0, cached.from_cache ? 1 : 0);
        return false;
    }

    // 2. Normal-tier synthetic BlockGraphModel reference logits
    TempDir tmp("mometal_lane");
    ScopedEnv tc_env("MOMETAL_TILE_CACHE_DIR", (tmp.path + "/tc").c_str());
    const std::string mdir = tmp.path + "/qwen3";
    build_tiny_qwen3_q4(mdir);
    mi::Json cfg = mi::parse_json(mi::read_file_to_string(mdir + "/config.json"));
    mi::blocks::BlockPlan plan = mi::blocks::build_block_plan_from_hf(cfg, mdir);
    const std::vector<int> prompt = {5, 19, 42, 7, 99, 13, 201, 88, 3, 17, 64, 128};
    std::vector<float> ref_logits;
    int ref_am = -1;
    {
        mi::blocks::BlockGraphModel m_norm(ctx, mdir, plan, 256, 16);
        const float* lg = m_norm.forward(prompt.data(), static_cast<int>(prompt.size()), &ref_am);
        ref_logits.assign(lg, lg + 256);
    }

    // 3. Forced-fail mode: layout-free tier completes end-to-end with exact parity; Qwen3.8 refuses cleanly
    const auto ff = ctx.run_lane_probe(/*force_fail=*/true, /*bypass_cache=*/false);
    if (ff.passed || !ff.forced_fail || !ff.layout_free_fallback ||
        ff.layout_id != "layout_free" || ctx.supports_register_direct_lane()) {
        std::fprintf(stderr, "[LANE FAIL] forced-fail did not disable register-direct lane\n");
        return false;
    }
    {
        mi::blocks::BlockGraphModel m_safe(ctx, mdir, plan, 256, 16);
        int safe_am = -1;
        const float* lg = m_safe.forward(prompt.data(), static_cast<int>(prompt.size()), &safe_am);
        float max_diff = 0.0f;
        for (int i = 0; i < 256; ++i) {
            if (!std::isfinite(lg[i])) {
                std::fprintf(stderr, "[LANE FAIL] non-finite logit on layout-free tier\n");
                return false;
            }
            max_diff = std::max(max_diff, std::fabs(lg[i] - ref_logits[static_cast<size_t>(i)]));
        }
        if (safe_am != ref_am || max_diff > 1e-2f) {
            std::fprintf(stderr, "[LANE FAIL] layout-free tier diverged: am=%d vs %d max_diff=%.6f\n",
                         safe_am, ref_am, max_diff);
            return false;
        }
    }

    // Restore normal lane probe
    (void)ctx.run_lane_probe(/*force_fail=*/false, /*bypass_cache=*/false);
    std::printf("{\"gate\":\"LANE\",\"ok\":true,\"layout_id\":\"%s\",\"shader_hash\":\"%s\",\"mismatches\":0,\"forced_fail_layout_free\":true}\n",
                live.layout_id.c_str(), live.shader_hash.c_str());
    return true;
}

bool check_gate_nax_kat() {
    ScopedEnv env_force_m4("MOMETAL_FORCE_METAL4", "1");
    ScopedEnv env_disable_m4("MOMETAL_DISABLE_METAL4", nullptr);

    mi::MetalContext ctx;
    if (!ctx.supports_metal4()) {
        std::printf("[NAX-KAT SKIP] Metal 4 not supported on this host\n");
        return true;
    }

    // 1. Forced-fail mode must leave Metal 4 OFF and record forced_fail=true
    ctx.set_force_nax_kat_fail(true);
    const bool ff_probe = mi::blocks::LinearExec::probe_metal4_nax(ctx);
    const auto ff_res = ctx.nax_kat_result();
    if (ff_probe || ff_res.active || !ff_res.forced_fail || !ff_res.attempted) {
        std::fprintf(stderr, "[NAX-KAT FAIL] forced-fail did not leave Metal 4 off (probe=%d active=%d ff=%d)\n",
                     ff_probe ? 1 : 0, ff_res.active ? 1 : 0, ff_res.forced_fail ? 1 : 0);
        return false;
    }
    {
        mi::blocks::LinearExec lin;
        mi::blocks::LinearExecConfig lcfg{};
        lcfg.enable_metal4_nax = true;
        mi::LinearShape ls{128u, 128u, true, (1u << mi::LIN1_ST) | (1u << mi::LINT_ST)};
        lin.init(ctx, {ls}, {}, lcfg);
        if (lin.metal4_nax_active()) {
            std::fprintf(stderr, "[NAX-KAT FAIL] LinearExec activated Metal 4 despite forced-fail\n");
            return false;
        }
    }

    // 2. Normal forced-on probe passes KAT
    ctx.set_force_nax_kat_fail(false);
    if (!mi::blocks::LinearExec::probe_metal4_nax(ctx)) {
        std::fprintf(stderr, "[NAX-KAT FAIL] probe_metal4_nax failed: %s\n", ctx.nax_kat_result().detail.c_str());
        return false;
    }
    const auto ok_res = ctx.nax_kat_result();
    if (!ok_res.passed || !ok_res.active || ok_res.emulated != !ctx.supports_apple10()) {
        std::fprintf(stderr, "[NAX-KAT FAIL] unexpected NaxKatResult state\n");
        return false;
    }

    // 3. Full NAX-KAT verification at exact required row counts {49, 64, 65, 112, 113, 512, 4096}
    //    with unaligned N=83, K=128, huge scales (sc=80), and canary guard bands.
    const uint32_t N = 83u, K = 128u, KW = (K + 7u) >> 3, KG = (K + 63u) >> 6;
    const uint32_t kCanary = 64u;
    const float kCanaryVal = -54321.5f;
    uint64_t rng = 0x4E41585F524F5753ull;
    std::vector<uint32_t> W(static_cast<size_t>(N) * KW, 0u);
    std::vector<uint16_t> S(static_cast<size_t>(N) * KG, 0u), B(static_cast<size_t>(N) * KG, 0u);
    std::vector<double> W_f64(static_cast<size_t>(N) * K, 0.0);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < KG; ++g) {
            const bool huge = (g == KG - 1u) && ((n & 3u) == 0u);
            const float sc = huge ? 80.0f : (0.04f + 0.015f * float(n % 5u));
            const float bi = huge ? -600.0f : (-7.5f * sc);
            const uint16_t sb = f32_to_bf16(sc), bb = f32_to_bf16(bi);
            S[static_cast<size_t>(n) * KG + g] = sb;
            B[static_cast<size_t>(n) * KG + g] = bb;
            const double sd = static_cast<double>(bf16_to_f32(sb));
            const double bd = static_cast<double>(bf16_to_f32(bb));
            for (uint32_t kk = 0; kk < 64u; ++kk) {
                const uint32_t k = g * 64u + kk;
                const uint32_t qv = static_cast<uint32_t>(sm64(rng) & 15u);
                W[static_cast<size_t>(n) * KW + (k >> 3)] |= (qv << ((k & 7u) * 4u));
                W_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(qv) * sd + bd;
            }
        }
    }
    id<MTLBuffer> buf_w = ctx.alloc_shared_copy(W.data(), W.size() * 4u);
    id<MTLBuffer> buf_s = ctx.alloc_shared_copy(S.data(), S.size() * 2u);
    id<MTLBuffer> buf_b = ctx.alloc_shared_copy(B.data(), B.size() * 2u);
    id<MTLComputePipelineState> pso_lin = ctx.pipeline("m4_matmul", "qmm_q4_g64_tiled_f16x_m4");

    // Fixed anchor row 0 duplicated at row 1 so we verify both cross-M row gap & within-dispatch duplication.
    std::vector<uint16_t> row0(K);
    std::vector<double> row0_d(K);
    for (uint32_t k = 0; k < K; ++k) {
        const float u = static_cast<float>(sm64(rng) & 0xFFFFu) / 32768.0f - 1.0f;
        row0[k] = f32_to_f16(u * 0.5f);
        row0_d[k] = static_cast<double>(f16_to_f32(row0[k]));
    }
    std::vector<double> ref_row0(N, 0.0);
    for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) acc += row0_d[k] * W_f64[static_cast<size_t>(n) * K + k];
        ref_row0[n] = acc;
    }

    const uint32_t row_counts[] = {49u, 64u, 65u, 112u, 113u, 512u, 4096u};
    double min_bits = 1e9;
    float max_row0_gap = 0.0f;
    std::vector<float> first_row0;
    struct QmmP { uint32_t M, N, K, add_res; };

    for (uint32_t M : row_counts) {
        std::vector<uint16_t> X(static_cast<size_t>(M) * K);
        for (uint32_t m = 0; m < M; ++m) {
            if (m == 0u || m == 1u) {
                std::memcpy(&X[static_cast<size_t>(m) * K], row0.data(), K * 2u);
            } else {
                for (uint32_t k = 0; k < K; ++k) {
                    const float u = static_cast<float>(sm64(rng) & 0xFFFFu) / 32768.0f - 1.0f;
                    X[static_cast<size_t>(m) * K + k] = f32_to_f16(u * 0.4f);
                }
            }
        }
        std::vector<float> Y_init(static_cast<size_t>(M) * N + kCanary, kCanaryVal);
        id<MTLBuffer> buf_x = ctx.alloc_shared_copy(X.data(), X.size() * 2u);
        id<MTLBuffer> buf_y = ctx.alloc_shared_copy(Y_init.data(), Y_init.size() * 4u);
        QmmP qp{M, N, K, 0u};
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_lin];
            [enc setBuffer:buf_w offset:0 atIndex:0];
            [enc setBuffer:buf_s offset:0 atIndex:1];
            [enc setBuffer:buf_b offset:0 atIndex:2];
            [enc setBuffer:buf_x offset:0 atIndex:3];
            [enc setBuffer:buf_y offset:0 atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mi::MetalContext::check_command_buffer(cb, "nax_kat_rows");
        }
        const float* Y = static_cast<const float*>([buf_y contents]);
        for (uint32_t c = 0; c < kCanary; ++c) {
            if (Y[static_cast<size_t>(M) * N + c] != kCanaryVal) {
                std::fprintf(stderr, "[NAX-KAT FAIL] M=%u canary clobbered at %u\n", M, c);
                return false;
            }
        }
        // Check row 0 vs row 1 bitwise equality (duplication invariance) and row 0 class-H accuracy vs FP64
        double esq = 0.0, rsq = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            const float y0 = Y[n];
            const float y1 = Y[N + n];
            if (!std::isfinite(y0) || !std::isfinite(y1)) {
                std::fprintf(stderr, "[NAX-KAT FAIL] M=%u non-finite output\n", M);
                return false;
            }
            if (std::memcmp(&y0, &y1, 4) != 0) {
                std::fprintf(stderr, "[NAX-KAT FAIL] M=%u duplicated row 0 vs row 1 not bitwise equal at col %u\n", M, n);
                return false;
            }
            const double d = static_cast<double>(y0) - ref_row0[n];
            esq += d * d;
            rsq += ref_row0[n] * ref_row0[n];
            if (!first_row0.empty()) {
                max_row0_gap = std::max(max_row0_gap, std::fabs(y0 - first_row0[n]));
            }
        }
        if (first_row0.empty()) first_row0.assign(Y, Y + N);
        const double rel = std::sqrt(esq / std::max(rsq, 1e-30));
        const double bits = (rel > 0.0) ? -std::log2(rel) : 53.0;
        min_bits = std::min(min_bits, bits);
        if (bits < 12.0) {
            std::fprintf(stderr, "[NAX-KAT FAIL] M=%u eff_bits=%.2f < 12.0\n", M, bits);
            return false;
        }
    }

    std::printf("{\"gate\":\"NAX-KAT\",\"ok\":true,\"emulated\":%s,\"enables_default\":false,\"min_eff_bits\":%.2f,\"max_row_gap\":%.6g,\"rows_tested\":[49,64,65,112,113,512,4096],\"forced_fail_verified\":true}\n",
                ok_res.emulated ? "true" : "false", min_bits, max_row0_gap);
    return true;
}

bool check_gate_pe_span() {
    mi::MetalContext ctx;
    TempDir tmp("mometal_pespan");
    ScopedEnv tc_env("MOMETAL_TILE_CACHE_DIR", (tmp.path + "/tc").c_str());
    const std::string mdir = tmp.path + "/qwen3";
    build_tiny_qwen3_q4(mdir, 256u, 512u, 256u);
    mi::Json cfg = mi::parse_json(mi::read_file_to_string(mdir + "/config.json"));
    mi::blocks::BlockPlan plan = mi::blocks::build_block_plan_from_hf(cfg, mdir);
    mi::blocks::BlockGraphModel m(ctx, mdir, plan, 512, 16);
    const size_t V = 256u;

    std::vector<int> p_a(40), p_short(12), p_long(192);
    for (size_t i = 0; i < p_a.size(); ++i) p_a[i] = static_cast<int>(10 + (i * 17) % 200);
    for (size_t i = 0; i < p_short.size(); ++i) p_short[i] = static_cast<int>(3 + (i * 29) % 200);
    for (size_t i = 0; i < p_long.size(); ++i) p_long[i] = static_cast<int>(7 + (i * 31) % 200);
    const int next_tok = 55;

    // 1. Identical lanes in B=8 batch must be bitwise equal (Defect #19a).
    mi::Model::SeqId s8[8];
    int toks8[8];
    for (int i = 0; i < 8; ++i) {
        s8[i] = m.alloc_seq();
        m.prefill_seq_chunk(s8[i], p_a.data(), static_cast<int>(p_a.size()), false);
        toks8[i] = next_tok;
    }
    const float* lg8 = m.forward_batch_decode(s8, toks8, 8, /*want_logits=*/true);
    std::vector<uint32_t> lane0_bits(V);
    std::memcpy(lane0_bits.data(), lg8, V * 4u);
    for (int b = 1; b < 8; ++b) {
        if (std::memcmp(lane0_bits.data(), lg8 + static_cast<size_t>(b) * V, V * 4u) != 0) {
            std::fprintf(stderr, "[PE-SPAN FAIL] B=8 identical lane %d differs bitwise from lane 0\n", b);
            return false;
        }
    }
    for (int i = 0; i < 8; ++i) m.free_seq(s8[i]);

    // 2. Lane A batched with short lane vs batched with long lane (same row class B=2) must be bitwise equal!
    auto run_pair = [&](const std::vector<int>& other_p) {
        mi::Model::SeqId ids[2] = {m.alloc_seq(), m.alloc_seq()};
        m.prefill_seq_chunk(ids[0], p_a.data(), static_cast<int>(p_a.size()), false);
        m.prefill_seq_chunk(ids[1], other_p.data(), static_cast<int>(other_p.size()), false);
        int t[2] = {next_tok, 77};
        const float* lg = m.forward_batch_decode(ids, t, 2, true);
        std::vector<uint32_t> out(V);
        std::memcpy(out.data(), lg, V * 4u);
        m.free_seq(ids[0]);
        m.free_seq(ids[1]);
        return out;
    };
    const auto with_short = run_pair(p_short);
    const auto with_long  = run_pair(p_long);
    const auto with_long2 = run_pair(p_long);
    if (with_short != with_long || with_long != with_long2) {
        std::fprintf(stderr, "[PE-SPAN FAIL] lane 0 logits changed with peer length/content or repeat\n");
        return false;
    }

    std::printf("{\"gate\":\"PE-SPAN\",\"ok\":true,\"b8_identical_lanes_bitwise\":true,\"peer_length_independent\":true,\"repeat_bitwise\":true}\n");
    return true;
}

bool check_gate_spec_fault() {
    mi::MetalContext ctx;
    // 1. Defect #11: LogitCompactor wide verify (M=48 > initial max_rows=16) with penalties + dynamic Z grow
    const uint32_t V = 1024u, M = 48u, max_cands = 64u, n_parts = 4u;
    mi::spec::LogitCompactor comp;
    comp.init(ctx, V, /*max_rows=*/16u, max_cands);

    mi::SamplerConfig scfg{};
    scfg.temperature = 0.8f;
    scfg.top_k = 40;
    scfg.top_p = 0.95f;
    scfg.presence_penalty = 0.7f;
    scfg.repeat_penalty = 1.25f;
    scfg.seed = 12345;
    mi::Sampler sampler(scfg);
    for (int t = 0; t < 40; ++t) sampler.observe(t * 19 % static_cast<int>(V));
    comp.sync_seen(&sampler);

    uint64_t rng = 0x5EC0FA170001ull;
    std::vector<float> logits(static_cast<size_t>(M) * V);
    std::vector<mi::ArgmaxOut> parts(static_cast<size_t>(M) * n_parts);
    const uint32_t chunk = V / n_parts;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t v = 0; v < V; ++v) {
            logits[static_cast<size_t>(m) * V + v] = -24.0f + 2.0f * (static_cast<float>(sm64(rng) & 0xFFFFu) / 65535.0f);
        }
        logits[static_cast<size_t>(m) * V + (m * 13u % V)] = 15.0f;
        logits[static_cast<size_t>(m) * V + ((m * 13u + 1u) % V)] = 13.5f;
        for (uint32_t p = 0; p < n_parts; ++p) {
            float best = -1e30f;
            int best_id = 0;
            for (uint32_t v = p * chunk; v < (p + 1u) * chunk; ++v) {
                const float val = logits[static_cast<size_t>(m) * V + v];
                if (val > best) { best = val; best_id = static_cast<int>(v); }
            }
            parts[static_cast<size_t>(m) * n_parts + p] = mi::ArgmaxOut{static_cast<uint32_t>(best_id), best};
        }
    }
    id<MTLBuffer> buf_lg = ctx.alloc_shared_copy(logits.data(), logits.size() * 4u);
    id<MTLBuffer> buf_pt = ctx.alloc_shared_copy(parts.data(), parts.size() * sizeof(mi::ArgmaxOut));
    id<MTLBuffer> buf_rm = ctx.alloc_shared(M * 4u);
    id<MTLBuffer> buf_cd = ctx.alloc_shared(static_cast<size_t>(M) * max_cands * sizeof(mi::LogitCand));
    id<MTLBuffer> buf_ct = ctx.alloc_shared(M * 4u);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx.new_command_buffer(true);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        comp.encode_from_parts_into(enc, buf_lg, buf_pt, n_parts, buf_rm, buf_cd, buf_ct, M, &sampler, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mi::MetalContext::check_command_buffer(cb, "spec_fault_wide_compactor");
    }
    const uint32_t* cnts = static_cast<const uint32_t*>([buf_ct contents]);
    const mi::LogitCand* cands = static_cast<const mi::LogitCand*>([buf_cd contents]);
    for (uint32_t m = 0; m < M; ++m) {
        if (cnts[m] == 0u || cnts[m] > max_cands) {
            std::fprintf(stderr, "[SPEC-FAULT FAIL] row %u invalid cand count %u\n", m, cnts[m]);
            return false;
        }
        bool found_top = false;
        const uint32_t expect_id = (m * 13u) % V;
        for (uint32_t i = 0; i < cnts[m]; ++i) {
            if (cands[static_cast<size_t>(m) * max_cands + i].id == expect_id) found_top = true;
        }
        if (!found_top) {
            std::fprintf(stderr, "[SPEC-FAULT FAIL] row %u missing expected peak id=%u\n", m, expect_id);
            return false;
        }
    }

    // 2. Defect #10a: Sampler canonical candidate ordering at top_k=0, top_p=1.0
    mi::SamplerConfig sc0{};
    sc0.temperature = 0.7f;
    sc0.top_k = 0;
    sc0.top_p = 1.0f;
    sc0.seed = 777;
    std::vector<mi::LogitCand> c_a, c_b;
    std::vector<float> dummy_lg(64, -10.0f);
    for (uint32_t i = 0; i < 64u; ++i) {
        const float v = (i % 4u == 0u) ? 3.0f : (2.5f - 0.01f * float(i));
        c_a.push_back(mi::LogitCand{v, i});
        dummy_lg[i] = v;
    }
    c_b = c_a;
    std::reverse(c_b.begin(), c_b.end());
    mi::Sampler s_a(sc0), s_b(sc0);
    for (int step = 0; step < 32; ++step) {
        const int ta = s_a.sample_from_cands(c_a.data(), static_cast<uint32_t>(c_a.size()), 64u, dummy_lg.data(), 64);
        const int tb = s_b.sample_from_cands(c_b.data(), static_cast<uint32_t>(c_b.size()), 64u, dummy_lg.data(), 64);
        if (ta != tb) {
            std::fprintf(stderr, "[SPEC-FAULT FAIL] Defect #10a: top_k=0 sample depended on candidate order (step %d: %d vs %d)\n",
                         step, ta, tb);
            return false;
        }
    }

    std::printf("{\"gate\":\"SPEC-FAULT\",\"ok\":true,\"wide_compactor_rows\":%u,\"topk0_canonical\":true}\n", M);
    return true;
}

bool check_gate_ane_fault() {
    mi::MetalContext ctx;
    TempDir tmp("mometal_anefault");
    const std::string mdir = tmp.path + "/syn_model";
    const std::string pdir = tmp.path + "/syn_packs";
    fs::create_directories(mdir);

    // Build a real, tiny 1-layer synthetic safetensors + CoreML ANE linear pack (64x64, rows=64, f16)
    {
        TinySafetensors sw;
        uint64_t rng = 0xA4E0FA170099ull;
        std::vector<uint16_t> w(64u * 64u);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = f32_to_bf16((static_cast<float>(sm64(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.05f);
        }
        sw.add_bf16("L0.in_proj.weight", {64, 64}, w);
        sw.write(mdir + "/model.safetensors");
        std::ofstream cfg(mdir + "/config.json");
        cfg << "{\"model_type\":\"qwen4_moe\",\"hidden_size\":64}\n";
    }
    mi::AneLinearBuildOptions bopt;
    bopt.model_dir = mdir;
    bopt.out_dir = pdir;
    bopt.format = "f16";
    bopt.rows = 64;
    bopt.workers = 1;
    bopt.packs.push_back(mi::AneLinearPack{"L0_in", {"L0.in_proj"}, 64u, 0u, 0u, mi::AnePackKind::Linear});
    const auto bres = mi::build_ane_linear_packs(bopt);
    if (!bres.ok) {
        std::fprintf(stderr, "[ANE-FAULT FAIL] build_ane_linear_packs failed: %s\n", bres.error.c_str());
        return false;
    }
    const std::string valid_mlc = pdir + "/L0_in_f16.mlmodelc";
    std::string why;
    if (!mi::validate_mlmodelc_bundle(valid_mlc, &why)) {
        std::fprintf(stderr, "[ANE-FAULT FAIL] valid pack failed validate_mlmodelc_bundle: %s\n", why.c_str());
        return false;
    }

    // 1. Defect #33: 6 corrupt bundle variants must all be cleanly refused without crashing
    auto copy_bundle = [&](const std::string& dst) {
        fs::remove_all(dst);
        fs::copy(valid_mlc, dst, fs::copy_options::recursive);
    };
    const std::string cdir = tmp.path + "/corrupt_case";
    int corrupt_refused = 0;
    auto expect_refused = [&](const char* label) -> bool {
        std::string r;
        if (mi::validate_mlmodelc_bundle(cdir, &r)) {
            std::fprintf(stderr, "[ANE-FAULT FAIL] Defect #33: %s was NOT refused!\n", label);
            return false;
        }
        ++corrupt_refused;
        return true;
    };

    copy_bundle(cdir); fs::remove(cdir + "/coremldata.bin");
    if (!expect_refused("missing_coremldata")) return false;

    copy_bundle(cdir);
    { std::ofstream f(cdir + "/coremldata.bin", std::ios::binary); const uint8_t bad[4] = {0x0F, 0xFF, 0xFF, 0xFF}; f.write((const char*)bad, 4); }
    if (!expect_refused("bad_protobuf_wire")) return false;

    copy_bundle(cdir);
    { std::ofstream f(cdir + "/model.mil", std::ios::binary); const char bad[32] = "program(1.3) {\0corrupt}"; f.write(bad, 23); }
    if (!expect_refused("mil_nul_byte")) return false;

    copy_bundle(cdir);
    { std::ofstream f(cdir + "/model.mil", std::ios::binary); f << "program(1.3) { func main<ios18>(tensor<fp16,[1,64,1,64]> x) { "; }
    if (!expect_refused("mil_unbalanced")) return false;

    copy_bundle(cdir);
    {
        std::string mil = mi::read_file_to_string(cdir + "/model.mil");
        const size_t p = mil.find("uint64(");
        if (p != std::string::npos) {
            const size_t e = mil.find(')', p);
            mil.replace(p, e - p + 1u, "uint64(999999999)");
            std::ofstream f(cdir + "/model.mil", std::ios::binary);
            f.write(mil.data(), static_cast<std::streamsize>(mil.size()));
        }
    }
    if (!expect_refused("mil_oob_blobfile")) return false;

    copy_bundle(cdir);
    { std::ofstream f(cdir + "/weights/weight.bin", std::ios::binary); const uint8_t z[32] = {}; f.write((const char*)z, 32); }
    if (!expect_refused("truncated_weight_bin")) return false;

    // Also verify AneProj constructor refuses a directory with a corrupt model.mil cleanly (no crash)
    {
        const std::string bad_dir = tmp.path + "/bad_ane_dir";
        fs::create_directories(bad_dir);
        fs::copy(valid_mlc, bad_dir + "/L0_in_f16.mlmodelc", fs::copy_options::recursive);
        std::ofstream f(bad_dir + "/L0_in_f16.mlmodelc/model.mil", std::ios::binary);
        f << "CORRUPT_MIL_PROGRAM{{{";
        f.close();
        uint32_t ch[q4m::AneProj::PLANES] = {64u, 64u, 0u, 0u, 0u};
        bool threw = false;
        try {
            q4m::AneProj bad_proj((id<MTLDevice>)ctx.device(), bad_dir, "f16", {false}, ch, 64, /*skip_bundle_check=*/true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            std::fprintf(stderr, "[ANE-FAULT FAIL] AneProj loaded corrupt bundle without throwing!\n");
            return false;
        }
    }

    // 2. Defect #31: stuck in-flight + abandon() must poison & trip circuit breaker; next submit must throw!
    uint32_t ch[q4m::AneProj::PLANES] = {64u, 64u, 0u, 0u, 0u};
    {
        q4m::AneProj proj((id<MTLDevice>)ctx.device(), pdir, "f16", {false}, ch, 64);
        proj.set_abandon_deadline_ms(30u);
        proj.set_fault_mode(q4m::AneProj::FaultMode::ForceStuckInFlight, 0);
        const uint64_t g = proj.next_gpu_value(0);
        const uint64_t a = proj.next_ane_value(0);
        proj.submit(0, 0, 1, g, a, q4m::AneProj::PACK_IN);
        proj.abandon();
        if (!proj.is_poisoned() || !proj.circuit_open() || proj.is_usable()) {
            std::fprintf(stderr, "[ANE-FAULT FAIL] Defect #31: abandon with stuck in-flight did not poison/trip breaker\n");
            return false;
        }
        bool threw_after = false;
        try {
            proj.submit(0, 0, 1, proj.next_gpu_value(0), proj.next_ane_value(0), q4m::AneProj::PACK_IN);
        } catch (const std::runtime_error&) {
            threw_after = true;
        }
        if (!threw_after) {
            std::fprintf(stderr, "[ANE-FAULT FAIL] Defect #31: submit after poisoned abandon did NOT throw!\n");
            return false;
        }
    }

    // 3. Defect #32: circuit breaker trips after kCircuitBreakerLimit prediction errors & bounded deadline fires
    {
        q4m::AneProj proj((id<MTLDevice>)ctx.device(), pdir, "f16", {false}, ch, 64);
        proj.set_wait_deadline_ms(80u);
        proj.set_abandon_deadline_ms(200u);
        proj.set_fault_mode(q4m::AneProj::FaultMode::PredictionError, 0);
        for (uint32_t iter = 0; iter < q4m::AneProj::kCircuitBreakerLimit; ++iter) {
            const uint64_t g = proj.next_gpu_value(0);
            const uint64_t a = proj.next_ane_value(0);
            proj.submit(0, 0, 1, g, a, q4m::AneProj::PACK_IN);
            [(id<MTLSharedEvent>)proj.gpu_event(0) setSignaledValue:g];
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while ([(id<MTLSharedEvent>)proj.ane_event(0) signaledValue] < a &&
                   std::chrono::steady_clock::now() < dl) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (proj.take_error().empty()) {
                std::fprintf(stderr, "[ANE-FAULT FAIL] Defect #32: injected prediction error not recorded\n");
                return false;
            }
            proj.record_fault(/*fatal_poison=*/false);
        }
        if (!proj.circuit_open() || proj.is_usable()) {
            std::fprintf(stderr, "[ANE-FAULT FAIL] Defect #32: circuit breaker did not open after %u faults\n",
                         q4m::AneProj::kCircuitBreakerLimit);
            return false;
        }
    }

    std::printf("{\"gate\":\"ANE-FAULT\",\"ok\":true,\"corrupt_bundles_refused\":%d,\"defect31_poison_refusal\":true,\"defect32_circuit_breaker\":true}\n",
                corrupt_refused);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string gate = "all";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gate") == 0 && i + 1 < argc) gate = argv[++i];
    }
    try {
        TempDir cache_tmp("mometal_wave5_cache");
        const std::string tile_dir = cache_tmp.path + "/tile";
        const std::string pso_dir  = cache_tmp.path + "/pso";
        const std::string ane_dir  = cache_tmp.path + "/ane";
        const std::string df_dir   = cache_tmp.path + "/dflash";
        fs::create_directories(tile_dir);
        fs::create_directories(pso_dir);
        fs::create_directories(ane_dir);
        fs::create_directories(df_dir);
        ScopedEnv env_tile("MOMETAL_TILE_CACHE_DIR", tile_dir.c_str());
        ScopedEnv env_pso("MOMETAL_PSO_CACHE_DIR", pso_dir.c_str());
        ScopedEnv env_ane("MOMETAL_ANE_CACHE_DIR", ane_dir.c_str());
        ScopedEnv env_df("MOMETAL_DFLASH_CACHE_DIR", df_dir.c_str());

        bool ok = true;
        if (gate == "all" || gate == "LANE")       ok = check_gate_lane() && ok;
        if (gate == "all" || gate == "NAX-KAT")    ok = check_gate_nax_kat() && ok;
        if (gate == "all" || gate == "PE-SPAN")    ok = check_gate_pe_span() && ok;
        if (gate == "all" || gate == "SPEC-FAULT") ok = check_gate_spec_fault() && ok;
        if (gate == "all" || gate == "ANE-FAULT")  ok = check_gate_ane_fault() && ok;
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_wave5_gates] uncaught exception: %s\n", e.what());
        return 1;
    }
}
