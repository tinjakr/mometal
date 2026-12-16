// Unit test for Qwen4 recurrent-depth loop adapter kernels (WorkspaceEntry, CrossPassMixer, LoopCD-Hidden).
// Checks synthetic bundles (v3 & v4 delta_rms_match, rms_match & mul_ref_rms, per_stream & global LoopCD, M=1..300)
// against an exact CPU FP32/BF16 reference, and if sliderforthewin/Looped-Qwen4-35B-A3B is cached locally, checks both
// mlx/default_t3 and sushi/default_t3 for exact mutual agreement and reference parity.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "qwen4_loop.hpp"
#include "qwen4_parts.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<StEntry>& items) {
    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        if (i > 0) hdr += ",";
        hdr += "\"" + it.name + "\":{\"dtype\":\"" + it.dtype + "\",\"shape\":[";
        for (size_t j = 0; j < it.shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(it.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + it.bytes.size()) + "]}";
        off += it.bytes.size();
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& it : items) f.write(reinterpret_cast<const char*>(it.bytes.data()), static_cast<std::streamsize>(it.bytes.size()));
}

StEntry make_f32(const std::string& name, std::vector<size_t> shape, const std::vector<float>& v) {
    StEntry e{name, "F32", std::move(shape), std::vector<uint8_t>(v.size() * 4u)};
    std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
    return e;
}

StEntry make_bf16(const std::string& name, std::vector<size_t> shape, const std::vector<uint16_t>& v) {
    StEntry e{name, "BF16", std::move(shape), std::vector<uint8_t>(v.size() * 2u)};
    std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
    return e;
}

void cpu_workspace_entry(const float* anchor, const float* s_prev, const float* w_ns, const float* w_na,
                         const uint16_t* a_t, const uint16_t* b_t, const float* gs, const float* gm_eff,
                         float* out, uint32_t M, uint32_t HC, uint32_t D, uint32_t R, float eps,
                         bool s_hat_mul_ref_rms, bool delta_rms_match) {
    const uint32_t S = HC * D;
    std::vector<uint16_t> cat(2u * S);
    std::vector<uint16_t> z(R);
    std::vector<float> delta(S);
    std::vector<float> ns_f(S), rms_a_v(HC), rms_ns_v(HC);
    for (uint32_t m = 0; m < M; ++m) {
        const float* am = anchor + size_t(m) * S;
        const float* sm = s_prev + size_t(m) * S;
        for (uint32_t st = 0; st < HC; ++st) {
            double sa2 = 0.0, ss2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const float a = am[st * D + d], s = sm[st * D + d];
                sa2 += double(a) * a;
                ss2 += double(s) * s;
            }
            const float ra = std::sqrt(float(sa2 / D) + eps);
            const float rs = std::sqrt(float(ss2 / D) + eps);
            rms_a_v[st] = ra;
            double sns2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const uint32_t idx = st * D + d;
                const float ns = (sm[idx] / rs) * (1.0f + w_ns[idx]);
                const float na = (am[idx] / ra) * (1.0f + w_na[idx]);
                ns_f[idx] = ns;
                sns2 += double(ns) * ns;
                cat[idx] = f32_to_bf16(ns);
                cat[S + idx] = f32_to_bf16(na);
            }
            rms_ns_v[st] = std::sqrt(float(sns2 / D) + eps);
        }
        for (uint32_t r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < 2u * S; ++k) acc += bf16_to_f32(cat[k]) * bf16_to_f32(a_t[size_t(k) * R + r]);
            z[r] = f32_to_bf16(acc);
        }
        for (uint32_t n = 0; n < S; ++n) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < R; ++r) acc += bf16_to_f32(z[r]) * bf16_to_f32(b_t[size_t(r) * S + n]);
            delta[n] = acc;
        }
        float* om = out + size_t(m) * S;
        for (uint32_t st = 0; st < HC; ++st) {
            float d_scale = 1.0f;
            if (delta_rms_match) {
                double sd2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const float dv = delta[st * D + d];
                    sd2 += double(dv) * dv;
                }
                d_scale = rms_a_v[st] / std::sqrt(float(sd2 / D) + eps);
            }
            const float sh_scale = s_hat_mul_ref_rms ? rms_a_v[st] : (rms_a_v[st] / rms_ns_v[st]);
            for (uint32_t d = 0; d < D; ++d) {
                const uint32_t idx = st * D + d;
                const float sh = ns_f[idx] * sh_scale;
                om[idx] = am[idx] + gs[idx] * (sh - am[idx]) + gm_eff[idx] * (delta[idx] * d_scale);
            }
        }
    }
}

void cpu_mixer(const float* h_in, const float* m_src, const float* w_norm, const uint16_t* a_t, const uint16_t* b_t,
               const float* dk_eff, const float* gm_eff, float* out, uint32_t M, uint32_t HC, uint32_t D, uint32_t R,
               float eps, bool delta_rms_match) {
    const uint32_t S = HC * D;
    std::vector<uint16_t> u(S);
    std::vector<uint16_t> z(R);
    std::vector<float> delta(S);
    for (uint32_t m = 0; m < M; ++m) {
        const float* mm = m_src + size_t(m) * S;
        const float* hm = h_in + size_t(m) * S;
        for (uint32_t st = 0; st < HC; ++st) {
            double sm2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const float v = mm[st * D + d];
                sm2 += double(v) * v;
            }
            const float inv = 1.0f / std::sqrt(float(sm2 / D) + eps);
            for (uint32_t d = 0; d < D; ++d) {
                const uint32_t idx = st * D + d;
                u[idx] = f32_to_bf16(mm[idx] * inv * (1.0f + w_norm[idx]));
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < S; ++k) acc += bf16_to_f32(u[k]) * bf16_to_f32(a_t[size_t(k) * R + r]);
            z[r] = f32_to_bf16(acc);
        }
        for (uint32_t n = 0; n < S; ++n) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < R; ++r) acc += bf16_to_f32(z[r]) * bf16_to_f32(b_t[size_t(r) * S + n]);
            delta[n] = acc;
        }
        float* om = out + size_t(m) * S;
        for (uint32_t st = 0; st < HC; ++st) {
            float d_scale = 1.0f;
            if (delta_rms_match) {
                double sd2 = 0.0, sx2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const float dv = delta[st * D + d], xv = hm[st * D + d];
                    sd2 += double(dv) * dv;
                    sx2 += double(xv) * xv;
                }
                d_scale = std::sqrt(float(sx2 / D) + eps) / std::sqrt(float(sd2 / D) + eps);
            }
            for (uint32_t d = 0; d < D; ++d) {
                const uint32_t idx = st * D + d;
                om[idx] = dk_eff[idx] * hm[idx] + gm_eff[idx] * (delta[idx] * d_scale);
            }
        }
    }
}

void cpu_loop_cd(const float* sf, const float* sr, float* out, uint32_t M, uint32_t HC, uint32_t D, float omega,
                 float eps, bool rms_match, bool global_mode) {
    const uint32_t S = HC * D;
    for (uint32_t m = 0; m < M; ++m) {
        const float* fm = sf + size_t(m) * S;
        const float* rm = sr + size_t(m) * S;
        float* om = out + size_t(m) * S;
        if (!global_mode) {
            for (uint32_t st = 0; st < HC; ++st) {
                double se2 = 0.0, sf2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const uint32_t idx = st * D + d;
                    const float ex = fm[idx] + omega * (fm[idx] - rm[idx]);
                    om[idx] = ex;
                    se2 += double(ex) * ex;
                    sf2 += double(fm[idx]) * fm[idx];
                }
                if (rms_match) {
                    const float sc = std::sqrt(float(sf2 / D) + eps) / std::sqrt(float(se2 / D) + eps);
                    for (uint32_t d = 0; d < D; ++d) om[st * D + d] *= sc;
                }
            }
        } else {
            double se2 = 0.0, sf2 = 0.0;
            for (uint32_t i = 0; i < S; ++i) {
                const float ex = fm[i] + omega * (fm[i] - rm[i]);
                om[i] = ex;
                se2 += double(ex) * ex;
                sf2 += double(fm[i]) * fm[i];
            }
            if (rms_match) {
                const float sc = std::sqrt(float(sf2 / S) + eps) / std::sqrt(float(se2 / S) + eps);
                for (uint32_t i = 0; i < S; ++i) om[i] *= sc;
            }
        }
    }
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

}  // namespace

int main() {
    @autoreleasepool {
        mi::MetalContext ctx;
        id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
        if (dev == nil) {
            std::fprintf(stderr, "No Metal device\n");
            return 1;
        }
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();
        int fails = 0;

        // 1. Synthetic test across v4/v3, rms_match/mul_ref_rms, per_stream/global LoopCD, and M = 1, 7, 8, 17, 64, 300.
        const uint32_t HC = 4, D = 512, S = HC * D, R = 64;
        const float eps = 1e-6f;
        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 0.5f), gd(0.0f, 0.03f);
        auto rand_f32 = [&](size_t n, float scale) {
            std::vector<float> v(n);
            for (auto& x : v) x = nd(rng) * scale;
            return v;
        };
        auto rand_bf16 = [&](size_t n, float scale) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(nd(rng) * scale);
            return v;
        };

        const std::filesystem::path tmpdir =
            std::filesystem::temp_directory_path() / ("mometal_test_qwen4_loop_" + std::to_string(::getpid()));
        std::filesystem::create_directories(tmpdir);
        struct TmpCleanup {
            std::filesystem::path p;
            ~TmpCleanup() {
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
            }
        } tmp_cleanup{tmpdir};

        for (int cfg_idx = 0; cfg_idx < 2; ++cfg_idx) {
            const bool v4 = (cfg_idx == 0);
            const std::string s_hat_mode = v4 ? "rms_match" : "mul_ref_rms";
            const std::string cd_mode = v4 ? "per_stream" : "global";

            const auto w_ns = rand_f32(S, 0.1f);
            const auto w_na = rand_f32(S, 0.1f);
            const auto ea = rand_bf16(size_t(2u * S) * R, 0.05f);
            const auto eb = rand_bf16(size_t(R) * S, 0.05f);
            const auto gs1 = rand_f32(S, 0.08f);
            const auto gm1_raw = rand_f32(S, 0.05f);
            std::vector<float> gm1_eff(S);
            for (uint32_t i = 0; i < S; ++i) gm1_eff[i] = v4 ? std::tanh(gm1_raw[i]) : gm1_raw[i];

            const auto mn15 = rand_f32(S, 0.1f);
            const auto ma15 = rand_bf16(size_t(S) * R, 0.05f);
            const auto mb15 = rand_bf16(size_t(R) * S, 0.05f);
            const auto gam15_raw = rand_f32(S, 0.05f);
            std::vector<float> dk15_raw(S), gam15_eff(S), dk15_eff(S);
            for (uint32_t i = 0; i < S; ++i) {
                const float d = gd(rng);
                dk15_raw[i] = 1.0f + d;
                dk15_eff[i] = v4 ? (1.0f + std::tanh(d)) : (1.0f + d);
                gam15_eff[i] = v4 ? std::tanh(gam15_raw[i]) : gam15_raw[i];
            }

            std::vector<StEntry> entries = {
                make_bf16("workspace_entry.entry_a_t", {2u * S, R}, ea),
                make_bf16("workspace_entry.entry_b_t", {R, S}, eb),
                make_f32("workspace_entry.norm_a.weight", {HC, D}, w_na),
                make_f32("workspace_entry.norm_s.weight", {HC, D}, w_ns),
                make_f32("pass.1.workspace_entry.gs_tanh", {HC, D}, gs1),
                make_f32("pass.1.workspace_entry.gm", {HC, D}, gm1_raw),
                make_bf16("mixer.15.mix_a_t", {S, R}, ma15),
                make_bf16("mixer.15.mix_b_t", {R, S}, mb15),
                make_f32("mixer.15.norm.weight", {HC, D}, mn15),
                make_f32("pass.1.mixer.15.gamma", {HC, D}, gam15_raw),
                make_f32("pass.1.mixer.15.one_plus_dkappa", {HC, D}, dk15_raw),
            };
            if (v4) {
                entries.push_back(make_f32("pass.1.workspace_entry.gm_tanh", {HC, D}, gm1_eff));
                entries.push_back(make_f32("pass.1.mixer.15.gamma_tanh", {HC, D}, gam15_eff));
                entries.push_back(make_f32("pass.1.mixer.15.one_plus_dkappa_tanh", {HC, D}, dk15_eff));
            }
            write_safetensors(tmpdir / "loop_adapter_mlx.safetensors", entries);
            {
                std::ofstream jf(tmpdir / "loop_adapter_mlx.json");
                jf << "{\"num_passes\":2,\"core_start\":12,\"core_end\":28,\"hc_count\":" << HC
                   << ",\"hidden_size\":" << D << ",\"mixer_layers\":[15],\"mixer_source\":\"core_exit\","
                   << "\"s_hat_mode\":\"" << s_hat_mode << "\",\"delta_rms_match\":" << (v4 ? "true" : "false")
                   << ",\"sushi_compat\":false,\"loop_cd_omega\":0.15,\"loop_cd_ref\":\"first\","
                   << "\"loop_cd_rms_mode\":\"" << cd_mode << "\",\"loop_cd_rms_match\":true}\n";
            }

            q4m::Dims dims;
            dims.D = D; dims.HC = HC; dims.eps = eps; dims.max_rows = 512;
            q4m::LoopOptions opt;
            opt.dir = tmpdir.string();
            q4m::LoopAdapter la;
            if (!la.init(dev, opt, dims, 40, "")) {
                std::fprintf(stderr, "FAIL: synthetic LoopAdapter::init returned false\n");
                return 1;
            }

            const uint32_t test_ms[] = {1u, 7u, 8u, 17u, 64u, 300u};
            for (uint32_t M : test_ms) {
                const auto anchor = rand_f32(size_t(M) * S, 1.0f);
                const auto s_prev = rand_f32(size_t(M) * S, 1.0f);
                const auto h_in = rand_f32(size_t(M) * S, 1.0f);

                id<MTLBuffer> b_anc = [dev newBufferWithBytes:anchor.data() length:anchor.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sp = [dev newBufferWithBytes:s_prev.data() length:s_prev.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_out = [dev newBufferWithLength:anchor.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_h = [dev newBufferWithBytes:h_in.data() length:h_in.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_cd = [dev newBufferWithLength:anchor.size() * 4 options:MTLResourceStorageModeShared];

                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                la.encode_workspace_entry(enc, 1, b_anc, b_sp, b_out, M);
                la.encode_mixer(enc, 1, 15, b_h, b_sp, M);
                la.encode_loop_cd(enc, b_out, b_anc, b_cd, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error != nil) {
                    std::fprintf(stderr, "FAIL: Metal error %s\n", [[cb.error localizedDescription] UTF8String]);
                    return 1;
                }

                std::vector<float> ref_ent(size_t(M) * S), ref_mix(size_t(M) * S), ref_cd(size_t(M) * S);
                cpu_workspace_entry(anchor.data(), s_prev.data(), w_ns.data(), w_na.data(), ea.data(), eb.data(),
                                    gs1.data(), gm1_eff.data(), ref_ent.data(), M, HC, D, R, eps, !v4, v4);
                cpu_mixer(h_in.data(), s_prev.data(), mn15.data(), ma15.data(), mb15.data(), dk15_eff.data(),
                          gam15_eff.data(), ref_mix.data(), M, HC, D, R, eps, v4);
                cpu_loop_cd(ref_ent.data(), anchor.data(), ref_cd.data(), M, HC, D, 0.15f, eps, true, !v4);

                const float de = max_abs_diff(static_cast<const float*>([b_out contents]), ref_ent.data(), ref_ent.size());
                const float dm = max_abs_diff(static_cast<const float*>([b_h contents]), ref_mix.data(), ref_mix.size());
                const float dc = max_abs_diff(static_cast<const float*>([b_cd contents]), ref_cd.data(), ref_cd.size());
                const bool ok = (de < 2e-4f && dm < 2e-4f && dc < 2e-4f);
                if (!ok) ++fails;
                std::printf("[%s] cfg=%s M=%3u | entry=%.2e mixer=%.2e cd=%.2e\n",
                            ok ? "PASS" : "FAIL", v4 ? "v4" : "v3", M, de, dm, dc);
            }
        }
        std::error_code ec;
        std::filesystem::remove_all(tmpdir, ec);

        // 2. Real adapter check (optional if cached in HF hub): verify mlx/default_t3 == sushi/default_t3 bit-exact + timing.
        const std::string found = q4m::LoopAdapter::find_loop("", 3);
        if (!found.empty()) {
            const std::filesystem::path mlx_dir(found);
            const std::filesystem::path sushi_dir = mlx_dir.parent_path().parent_path() / "sushi" / "default_t3";
            q4m::Dims dims;
            dims.D = 2048; dims.HC = 4; dims.eps = 1e-6f; dims.max_rows = 2048;
            q4m::LoopOptions om; om.dir = mlx_dir.string(); om.cd_omega = 0.15f;
            q4m::LoopAdapter la_mlx;
            la_mlx.init(dev, om, dims, 40, "");

            const uint32_t M = 8, S2 = 4u * 2048u;
            const auto anc = rand_f32(size_t(M) * S2, 1.0f);
            const auto sp = rand_f32(size_t(M) * S2, 1.0f);
            id<MTLBuffer> b_anc = [dev newBufferWithBytes:anc.data() length:anc.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sp = [dev newBufferWithBytes:sp.data() length:sp.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out_m = [dev newBufferWithLength:anc.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out_s = [dev newBufferWithLength:anc.size() * 4 options:MTLResourceStorageModeShared];

            auto run_all = [&](const q4m::LoopAdapter& la, id<MTLBuffer> dst, bool fused) -> double {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int p = 1; p < la.config().num_passes; ++p) {
                    la.encode_workspace_entry(enc, p, b_anc, b_sp, dst, M, fused, 0u);
                    for (int lid : la.config().mixer_layers) la.encode_mixer(enc, p, lid, dst, b_sp, M, fused, 0u);
                }
                la.encode_loop_cd(enc, dst, b_anc, dst, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            };
            (void)run_all(la_mlx, b_out_m, false);   // warmup
            const double ms_unfused = run_all(la_mlx, b_out_m, false);
            id<MTLBuffer> b_out_f = [dev newBufferWithLength:anc.size() * 4 options:MTLResourceStorageModeShared];
            (void)run_all(la_mlx, b_out_f, true);
            const double ms_fused = run_all(la_mlx, b_out_f, true);
            const float d_fuse = max_abs_diff(static_cast<const float*>([b_out_m contents]),
                                              static_cast<const float*>([b_out_f contents]), anc.size());
            const bool fuse_ok = (d_fuse < 1e-4f);
            if (!fuse_ok) ++fails;
            std::printf("[INFO] real mlx/default_t3 full T=3 (M=%u): unfused %.3f ms | fused-4mix %.3f ms\n", M, ms_unfused, ms_fused);
            std::printf("[%s] real mlx/default_t3 fused-4mix vs unfused max_abs_diff=%.2e\n", fuse_ok ? "PASS" : "FAIL", d_fuse);

            if (std::filesystem::is_directory(sushi_dir, ec) && !ec) {
                q4m::LoopOptions os; os.dir = sushi_dir.string(); os.cd_omega = 0.15f;
                q4m::LoopAdapter la_sushi;
                la_sushi.init(dev, os, dims, 40, "");
                (void)run_all(la_sushi, b_out_s, true);
                const float dms = max_abs_diff(static_cast<const float*>([b_out_f contents]),
                                               static_cast<const float*>([b_out_s contents]), anc.size());
                const bool ok = (dms == 0.0f);
                if (!ok) ++fails;
                std::printf("[%s] real mlx/default_t3 vs sushi/default_t3 (fused) max_abs_diff=%.2e\n", ok ? "PASS" : "FAIL", dms);
            }
            // Prefill M=512 benchmark (simulating 1/8th of a 4k prefill)
            {
                const uint32_t MP = 512u;
                const auto ancp = rand_f32(size_t(MP) * S2, 1.0f);
                const auto spp  = rand_f32(size_t(MP) * S2, 1.0f);
                id<MTLBuffer> b_ancp = [dev newBufferWithBytes:ancp.data() length:ancp.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_spp  = [dev newBufferWithBytes:spp.data() length:spp.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_outp = [dev newBufferWithLength:ancp.size() * 4 options:MTLResourceStorageModeShared];
                auto run_p = [&](bool fused) -> double {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (int p = 1; p < la_mlx.config().num_passes; ++p) {
                        la_mlx.encode_workspace_entry(enc, p, b_ancp, b_spp, b_outp, MP, fused, 0u);
                        for (int lid : la_mlx.config().mixer_layers) la_mlx.encode_mixer(enc, p, lid, b_outp, b_spp, MP, fused, 0u);
                    }
                    la_mlx.encode_loop_cd(enc, b_outp, b_ancp, b_outp, MP);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                };
                (void)run_p(true);
                const double mp_ms = run_p(true);
                std::printf("[INFO] real mlx/default_t3 full T=3 prefill (M=%u, fused-4mix MMA): %.3f ms (4k equiv: %.1f ms)\n",
                            MP, mp_ms, mp_ms * 8.0);
            }
            auto time_op = [&](const char* label, auto fn) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::printf("  %-18s %.3f ms\n", label, (cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
            };
            time_op("1x entry (M=8)", [&](id<MTLComputeCommandEncoder> e) { la_mlx.encode_workspace_entry(e, 1, b_anc, b_sp, b_out_m, 8); });
            time_op("1x mixer (M=8)", [&](id<MTLComputeCommandEncoder> e) { la_mlx.encode_mixer(e, 1, 15, b_out_m, b_sp, 8); });
            time_op("1x entry (M=1)", [&](id<MTLComputeCommandEncoder> e) { la_mlx.encode_workspace_entry(e, 1, b_anc, b_sp, b_out_m, 1); });
            time_op("1x mixer (M=1)", [&](id<MTLComputeCommandEncoder> e) { la_mlx.encode_mixer(e, 1, 15, b_out_m, b_sp, 1); });
            time_op("1x LoopCD (M=8)", [&](id<MTLComputeCommandEncoder> e) { la_mlx.encode_loop_cd(e, b_out_m, b_anc, b_out_m, 8); });
        }

        if (fails > 0) {
            std::fprintf(stderr, "test_qwen4_loop: %d failures\n", fails);
            return 1;
        }
        std::printf("test_qwen4_loop: ALL PASSED\n");
        return 0;
    }
}
