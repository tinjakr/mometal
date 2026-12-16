// Qwen4-35B-A3B input projections on the Neural Engine against the GPU's own 4-bit projections. Builds the ANE packs of
// layer 0 (Gated DeltaNet: in_proj_qkv + in_proj_z) and layer 3 (attention: q_proj + k_proj + v_proj) of the real model
// in all linear formats (f16, i8, w8a8) into a temporary directory with mi::build_ane_linear_packs, checks that
// verify_ane_linear_packs accepts them, loads them with q4m::AneProj and runs them as the prefill does: the GPU writes
// the input plane (kgen_ane transpose), signals the ANE, waits for its event and reads the output plane back to float32
// rows. The result is compared with Branches::encode_linear on the same half inputs: the mlx-lm float32 activations
// L<i>.attn_hc.mixed of p_chat (31 rows, one partial sub-block) and 300 random rows (two sub-blocks), in both slots.
// Bars (relative L2 error against the GPU): f16 2e-3 (the ANE's FP16 output rounding: about 3e-4), i8 3e-2 (int8 per
// output row requantizes the weights: about 5e-3 on the reference activations, 1.6e-2 on random rows).
// Also checks the bundles' integrity sum (f16): 4 MB of changed weights, and a sum file from before the full-weight
// hash, are rejected by ane_linear_bundle_check, verify_ane_linear_packs and AneProj.
// Loads the weights of these two layers only. Uses the GPU and the ANE.
//
// Run: build/test_qwen4_ane MODEL_DIR REFDUMP_F32_DIR (tests/qwen4_ref_test.sh passes them from MOMETAL_QWEN4_REF).
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_builder.hpp"
#include "ane_split.hpp"
#include "metal_ctx.hpp"
#include "qwen4.hpp"
#include "qwen4_ane.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    std::vector<float> v(bytes / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    return v;
}

double rel_l2(const float* a, const float* ref, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double rel_mse(const float* a, const float* ref, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return num / std::max(den, 1e-30);
}

struct SynTensor {
    std::string name;
    std::string dtype; // "F32", "U32", "F16"
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors_file(const std::string& path, const std::vector<SynTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t s = 0; s < t.shape.size(); ++s) {
            if (s > 0) hdr << ",";
            hdr << t.shape[s];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
        off += t.bytes.size();
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((8u + hs.size()) % 8u != 0u) hs.push_back(' ');
    const uint64_t hlen = hs.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    for (const auto& t : tensors) {
        f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

SynTensor make_f32_tensor(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& vals) {
    SynTensor t;
    t.name = name;
    t.dtype = "F32";
    t.shape = shape;
    t.bytes.resize(vals.size() * sizeof(float));
    std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    return t;
}

// Quantize a [N, K] float matrix into MLX Q4_G64 (U32 weight + F16 scales/biases) and return exact dequantized reference.
std::vector<float> append_q4_g64_tensors(std::vector<SynTensor>& out, const std::string& prefix,
                                         uint32_t N, uint32_t K, const std::vector<float>& src) {
    const uint32_t KW = K / 8u;
    const uint32_t G = K / 64u;
    std::vector<uint32_t> w_u32(size_t(N) * KW, 0u);
    std::vector<uint16_t> sc_f16(size_t(N) * G, 0u);
    std::vector<uint16_t> bi_f16(size_t(N) * G, 0u);
    std::vector<float> deq(size_t(N) * K, 0.0f);
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t g = 0u; g < G; ++g) {
            const float* p = src.data() + size_t(r) * K + size_t(g) * 64u;
            float mn = p[0], mx = p[0];
            for (uint32_t k = 1u; k < 64u; ++k) { mn = std::min(mn, p[k]); mx = std::max(mx, p[k]); }
            const float sc = std::max((mx - mn) / 15.0f, 1e-5f);
            const __fp16 sch = static_cast<__fp16>(sc);
            const __fp16 bih = static_cast<__fp16>(mn);
            uint16_t scu = 0, biu = 0;
            std::memcpy(&scu, &sch, 2);
            std::memcpy(&biu, &bih, 2);
            sc_f16[size_t(r) * G + g] = scu;
            bi_f16[size_t(r) * G + g] = biu;
            const float sf = static_cast<float>(sch);
            const float bf = static_cast<float>(bih);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                uint32_t packed = 0u;
                for (uint32_t ni = 0u; ni < 8u; ++ni) {
                    const uint32_t k = wi * 8u + ni;
                    const uint32_t q = static_cast<uint32_t>(std::clamp(std::nearbyintf((p[k] - bf) / sf), 0.0f, 15.0f));
                    packed |= (q << (ni * 4u));
                    deq[size_t(r) * K + size_t(g) * 64u + k] = static_cast<float>(q) * sf + bf;
                }
                w_u32[size_t(r) * KW + g * 8u + wi] = packed;
            }
        }
    }
    auto make_raw = [](const std::string& nm, const std::string& dt, const std::vector<int64_t>& sh, const void* d, size_t nb) {
        SynTensor t{nm, dt, sh, std::vector<uint8_t>(nb)};
        std::memcpy(t.bytes.data(), d, nb);
        return t;
    };
    out.push_back(make_raw(prefix + ".weight", "U32", {N, KW}, w_u32.data(), w_u32.size() * 4u));
    out.push_back(make_raw(prefix + ".scales", "F16", {N, G},  sc_f16.data(), sc_f16.size() * 2u));
    out.push_back(make_raw(prefix + ".biases", "F16", {N, G},  bi_f16.data(), bi_f16.size() * 2u));
    return deq;
}

std::vector<float> run_mlmodelc_conv4d(const std::string& mlc_path, uint32_t K, uint32_t O, uint32_t rows,
                                       uint32_t M_act, const std::vector<float>& x_rowmajor) {
    @autoreleasepool {
        MLModelConfiguration* mc = [[MLModelConfiguration alloc] init];
        mc.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlc_path.c_str()]];
        MLModel* m = [MLModel modelWithContentsOfURL:url configuration:mc error:&err];
        if (!m) throw std::runtime_error("MLModel load failed for " + mlc_path);
        MLMultiArray* xa = [[MLMultiArray alloc] initWithShape:@[@1, @(K), @1, @(rows)]
                                                      dataType:MLMultiArrayDataTypeFloat16
                                                         error:&err];
        MLMultiArray* ya = [[MLMultiArray alloc] initWithShape:@[@1, @(O), @1, @(rows)]
                                                      dataType:MLMultiArrayDataTypeFloat16
                                                         error:&err];
        if (!xa || !ya) throw std::runtime_error("MLMultiArray alloc failed");
        __fp16* xp = reinterpret_cast<__fp16*>(xa.dataPointer);
        std::memset(xp, 0, size_t(K) * rows * sizeof(__fp16));
        for (uint32_t t = 0u; t < M_act; ++t) {
            for (uint32_t c = 0u; c < K; ++c) {
                xp[size_t(c) * rows + t] = static_cast<__fp16>(x_rowmajor[size_t(t) * K + c]);
            }
        }
        MLDictionaryFeatureProvider* prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": xa} error:&err];
        MLPredictionOptions* popts = [[MLPredictionOptions alloc] init];
        popts.outputBackings = @{@"y": ya};
        id<MLFeatureProvider> res = [m predictionFromFeatures:prov options:popts error:&err];
        if (!res || err) throw std::runtime_error("MLModel predict failed for " + mlc_path);
        MLMultiArray* out_arr = [res featureValueForName:@"y"].multiArrayValue;
        const __fp16* yp = reinterpret_cast<const __fp16*>(out_arr.dataPointer);
        std::vector<float> y(size_t(M_act) * O, 0.0f);
        for (uint32_t t = 0u; t < M_act; ++t) {
            for (uint32_t o = 0u; o < O; ++o) {
                y[size_t(t) * O + o] = static_cast<float>(yp[size_t(o) * rows + t]);
            }
        }
        return y;
    }
}

int run_fwht_parity_suite(mi::MetalContext& ctx) {
    int failures = 0;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Exact FP32 FWHT orthogonality & W_rot @ (H x) == W @ x (< 1e-5) for contiguous & strided blocks
    {
        auto check_inner = [&](const char* label, uint32_t K, uint32_t B, bool strided) {
            const uint32_t O = 32u, M = 8u;
            std::vector<float> W(size_t(O) * K), X(size_t(M) * K);
            for (float& v : W) v = nd(rng) * 0.05f;
            for (float& v : X) v = nd(rng);
            // Inject extreme outliers into X and W
            for (uint32_t m = 0u; m < M; ++m) { X[size_t(m) * K + 0u] = 75.0f; X[size_t(m) * K + 17u] = -50.0f; }
            std::vector<float> ref(size_t(M) * O, 0.0f);
            for (uint32_t m = 0u; m < M; ++m)
                for (uint32_t o = 0u; o < O; ++o) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) acc += double(W[size_t(o) * K + k]) * double(X[size_t(m) * K + k]);
                    ref[size_t(m) * O + o] = static_cast<float>(acc);
                }
            std::vector<float> W_rot = W, X_rot = X;
            for (uint32_t o = 0u; o < O; ++o) {
                if (strided) mi::fwht_block_strided_f32(W_rot.data() + size_t(o) * K, K, B);
                else         mi::fwht_block_contig_f32(W_rot.data() + size_t(o) * K, K, B);
            }
            for (uint32_t m = 0u; m < M; ++m) {
                if (strided) mi::fwht_block_strided_f32(X_rot.data() + size_t(m) * K, K, B);
                else         mi::fwht_block_contig_f32(X_rot.data() + size_t(m) * K, K, B);
            }
            std::vector<float> got(size_t(M) * O, 0.0f);
            for (uint32_t m = 0u; m < M; ++m)
                for (uint32_t o = 0u; o < O; ++o) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) acc += double(W_rot[size_t(o) * K + k]) * double(X_rot[size_t(m) * K + k]);
                    got[size_t(m) * O + o] = static_cast<float>(acc);
                }
            std::vector<float> X_inv = X_rot;
            for (uint32_t m = 0u; m < M; ++m) {
                if (strided) mi::fwht_block_strided_f32(X_inv.data() + size_t(m) * K, K, B);
                else         mi::fwht_block_contig_f32(X_inv.data() + size_t(m) * K, K, B);
            }
            const double e_dot = rel_l2(got.data(), ref.data(), ref.size());
            const double e_inv = rel_l2(X_inv.data(), X.data(), X.size());
            const bool ok = std::isfinite(e_dot) && e_dot < 1e-5 && std::isfinite(e_inv) && e_inv < 1e-5;
            if (!ok) ++failures;
            std::printf("%s fwht fp32 %-18s dot_rel=%.2e inv_rel=%.2e (bar 1e-5)\n",
                        ok ? "ok  " : "FAIL", label, e_dot, e_inv);
        };
        check_inner("contig_H1024_5120", 5120u, 1024u, false);
        check_inner("contig_H64_512",     512u,   64u, false);
        check_inner("strided_H128_8192", 8192u,  128u, true);
        check_inner("strided_H64_384",    384u,   64u, true);
    }

    // 2. Real CoreML/ANE FWHT-W8A8 Linear + SwiGLU packs (H_128 and H_64) on heavy-outlier synthetic activations (rel-MSE < 5e-4)
    {
        const std::string base_dir = std::filesystem::temp_directory_path().string() + "/mometal_fwht_syn." + std::to_string(getpid());
        const std::string model_dir = base_dir + "/model";
        const std::string out_dir   = base_dir + "/packs";
        std::error_code ec;
        std::filesystem::remove_all(base_dir, ec);
        std::filesystem::create_directories(model_dir, ec);
        struct DirGuard {
            std::string d;
            ~DirGuard() { std::error_code e; std::filesystem::remove_all(d, e); }
        } guard{base_dir};

        auto make_w = [&](uint32_t O, uint32_t K, float std_dev) {
            std::vector<float> w(size_t(O) * K);
            for (float& v : w) v = nd(rng) * std_dev;
            return w;
        };

        const uint32_t K128 = 2048u, O128 = 512u, M128 = 512u;
        const uint32_t K64  = 192u,  O64  = 256u, M64  = 192u;
        auto w_lin128 = make_w(O128, K128, 0.02f);
        auto w_lin64  = make_w(O64,  K64,  0.05f);
        auto w_g128   = make_w(M128, K128, 0.02f);
        auto w_u128   = make_w(M128, K128, 0.02f);
        auto w_d128   = make_w(K128, M128, 0.02f);
        // Inject heavy intermediate neuron outliers (30x) in up_proj so act = SiLU(g)*u has realistic SwiGLU spikes!
        for (uint32_t r : {0u, 37u, 129u, 255u}) {
            for (uint32_t c = 0u; c < K128; ++c) w_u128[size_t(r) * K128 + c] *= 30.0f;
        }
        auto w_g64 = make_w(M64, K64, 0.05f);
        auto w_u64 = make_w(M64, K64, 0.05f);
        auto w_d64 = make_w(K64, M64, 0.05f);
        for (uint32_t r : {0u, 19u, 73u}) {
            for (uint32_t c = 0u; c < K64; ++c) w_u64[size_t(r) * K64 + c] *= 25.0f;
        }

        std::vector<SynTensor> tensors;
        tensors.push_back(make_f32_tensor("lin128.weight", {O128, K128}, w_lin128));
        tensors.push_back(make_f32_tensor("lin64.weight",  {O64,  K64},  w_lin64));
        tensors.push_back(make_f32_tensor("sh128.gate.weight", {M128, K128}, w_g128));
        tensors.push_back(make_f32_tensor("sh128.up.weight",   {M128, K128}, w_u128));
        tensors.push_back(make_f32_tensor("sh128.down.weight", {K128, M128}, w_d128));
        tensors.push_back(make_f32_tensor("sh64.gate.weight",  {M64,  K64},  w_g64));
        tensors.push_back(make_f32_tensor("sh64.up.weight",    {M64,  K64},  w_u64));
        tensors.push_back(make_f32_tensor("sh64.down.weight",  {K64,  M64},  w_d64));
        write_safetensors_file(model_dir + "/model.safetensors", tensors);
        {
            std::ofstream cf(model_dir + "/config.json");
            cf << "{\"model_type\":\"synthetic_fwht\"}\n";
        }

        mi::AneLinearBuildOptions lo;
        lo.model_dir = model_dir;
        lo.out_dir = out_dir;
        lo.format = "w8a8";
        lo.rows = 64;
        lo.packs.resize(4);
        lo.packs[0] = {"L0_in128", {"lin128"}, 0, 0, 0, mi::AnePackKind::Linear};
        lo.packs[1] = {"L0_in64",  {"lin64"},  0, 0, 0, mi::AnePackKind::Linear};
        lo.packs[2] = {"L0_sh128", {"sh128.gate", "sh128.up", "sh128.down"}, 0, 0, 0, mi::AnePackKind::SwigluMlp};
        lo.packs[3] = {"L0_sh64",  {"sh64.gate",  "sh64.up",  "sh64.down"},  0, 0, 0, mi::AnePackKind::SwigluMlp};

        const mi::AneBuildResult br = mi::build_ane_linear_packs(lo);
        if (!br.ok) throw std::runtime_error("synthetic w8a8 build failed: " + br.error);
        std::string why;
        lo.out_dir.clear();
        if (!mi::verify_ane_linear_packs(lo, out_dir, &why)) {
            std::printf("FAIL fwht verify_ane_linear_packs rejected synthetic w8a8 packs: %s\n", why.c_str());
            ++failures;
        }

        auto make_outlier_x = [&](uint32_t M_tok, uint32_t K) {
            std::vector<float> x(size_t(M_tok) * K);
            for (uint32_t t = 0u; t < M_tok; ++t) {
                for (uint32_t c = 0u; c < K; ++c) x[size_t(t) * K + c] = nd(rng);
                x[size_t(t) * K + 0u] = (t & 1u) ? 60.0f : -60.0f;
                x[size_t(t) * K + 13u] = 35.0f;
                x[size_t(t) * K + (K - 1u)] = -40.0f;
            }
            return x;
        };
        const uint32_t M_tok = 48u;
        auto x128 = make_outlier_x(M_tok, K128);
        auto x64  = make_outlier_x(M_tok, K64);

        auto eval_linear = [&](const char* nm, const std::string& pack_nm, uint32_t K, uint32_t O,
                               const std::vector<float>& W, const std::vector<float>& X) {
            std::vector<float> ref(size_t(M_tok) * O, 0.0f);
            for (uint32_t t = 0u; t < M_tok; ++t)
                for (uint32_t o = 0u; o < O; ++o) {
                    double acc = 0.0;
                    for (uint32_t c = 0u; c < K; ++c) acc += double(W[size_t(o) * K + c]) * double(X[size_t(t) * K + c]);
                    ref[size_t(t) * O + o] = static_cast<float>(acc);
                }
            const auto got = run_mlmodelc_conv4d(out_dir + "/" + pack_nm + "_w8a8.mlmodelc", K, O, 64u, M_tok, X);
            const double mse = rel_mse(got.data(), ref.data(), ref.size());
            const bool ok = std::isfinite(mse) && mse < 5e-4;
            if (!ok) ++failures;
            std::printf("%s ane  fwht-w8a8 %-14s rel_MSE=%.2e (bar 5e-4)\n", ok ? "ok  " : "FAIL", nm, mse);
        };
        auto eval_swiglu = [&](const char* nm, const std::string& pack_nm, uint32_t K, uint32_t M_mid, uint32_t O,
                               const std::vector<float>& Wg, const std::vector<float>& Wu, const std::vector<float>& Wd,
                               const std::vector<float>& X) {
            std::vector<float> ref(size_t(M_tok) * O, 0.0f);
            std::vector<float> act(M_mid);
            for (uint32_t t = 0u; t < M_tok; ++t) {
                for (uint32_t m = 0u; m < M_mid; ++m) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t c = 0u; c < K; ++c) {
                        const double xv = double(X[size_t(t) * K + c]);
                        gv += double(Wg[size_t(m) * K + c]) * xv;
                        uv += double(Wu[size_t(m) * K + c]) * xv;
                    }
                    const double sg = gv / (1.0 + std::exp(-gv));
                    act[m] = static_cast<float>(sg * uv);
                }
                for (uint32_t o = 0u; o < O; ++o) {
                    double acc = 0.0;
                    for (uint32_t m = 0u; m < M_mid; ++m) acc += double(Wd[size_t(o) * M_mid + m]) * double(act[m]);
                    ref[size_t(t) * O + o] = static_cast<float>(acc);
                }
            }
            const auto got = run_mlmodelc_conv4d(out_dir + "/" + pack_nm + "_w8a8.mlmodelc", K, O, 64u, M_tok, X);
            const double mse = rel_mse(got.data(), ref.data(), ref.size());
            const bool ok = std::isfinite(mse) && mse < 5e-4;
            if (!ok) ++failures;
            std::printf("%s ane  fwht-w8a8 %-14s rel_MSE=%.2e (bar 5e-4)\n", ok ? "ok  " : "FAIL", nm, mse);
        };
        eval_linear("Linear_H128", "L0_in128", K128, O128, w_lin128, x128);
        eval_linear("Linear_H64",  "L0_in64",  K64,  O64,  w_lin64,  x64);
        eval_swiglu("SwiGLU_H128", "L0_sh128", K128, M128, K128, w_g128, w_u128, w_d128, x128);
        eval_swiglu("SwiGLU_H64",  "L0_sh64",  K64,  M64,  K64,  w_g64,  w_u64,  w_d64,  x64);
    }

    // 4. Zero-Wire Dynamic-INT8 AneSplitEngine E2E parity (stateless model, 0B weight cache, H_64 + H_64)
    {
        const uint32_t H = 1024u, I = 512u, rows = 64u, M_tok = 40u;
        auto make_w = [&](uint32_t O, uint32_t K, float sd) {
            std::vector<float> w(size_t(O) * K);
            for (float& v : w) v = nd(rng) * sd;
            return w;
        };
        auto wg_f = make_w(I, H, 0.03f);
        auto wu_f = make_w(I, H, 0.03f);
        auto wd_f = make_w(H, I, 0.03f);
        for (uint32_t r : {0u, 33u, 140u, 300u}) {
            for (uint32_t c = 0u; c < H; ++c) wu_f[size_t(r) * H + c] *= 25.0f;
        }
        std::vector<SynTensor> tensors;
        const auto wg_ref = append_q4_g64_tensors(tensors, "model.layers.0.mlp.gate_proj", I, H, wg_f);
        const auto wu_ref = append_q4_g64_tensors(tensors, "model.layers.0.mlp.up_proj",   I, H, wu_f);
        const auto wd_ref = append_q4_g64_tensors(tensors, "model.layers.0.mlp.down_proj", H, I, wd_f);

        id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
        id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
        id<MTLBuffer> xb = [dev newBufferWithLength:size_t(M_tok) * H * 2u options:MTLResourceStorageModeShared];
        std::vector<float> x_f32(size_t(M_tok) * H);
        __fp16* xh = static_cast<__fp16*>([xb contents]);
        for (uint32_t t = 0u; t < M_tok; ++t) {
            for (uint32_t c = 0u; c < H; ++c) {
                float v = nd(rng);
                if (c == 0u) v = (t & 1u) ? 65.0f : -65.0f;
                else if (c == 9u) v = 40.0f;
                xh[size_t(t) * H + c] = static_cast<__fp16>(v);
                x_f32[size_t(t) * H + c] = static_cast<float>(xh[size_t(t) * H + c]);
            }
        }

        // FP32 reference SwiGLU MLP on the exact Q4-dequantized weights
        std::vector<float> ref(size_t(M_tok) * H, 0.0f);
        std::vector<float> act(I);
        for (uint32_t t = 0u; t < M_tok; ++t) {
            for (uint32_t m = 0u; m < I; ++m) {
                double gv = 0.0, uv = 0.0;
                for (uint32_t c = 0u; c < H; ++c) {
                    const double xv = double(x_f32[size_t(t) * H + c]);
                    gv += double(wg_ref[size_t(m) * H + c]) * xv;
                    uv += double(wu_ref[size_t(m) * H + c]) * xv;
                }
                act[m] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
            }
            for (uint32_t o = 0u; o < H; ++o) {
                double acc = 0.0;
                for (uint32_t m = 0u; m < I; ++m) acc += double(wd_ref[size_t(o) * I + m]) * double(act[m]);
                ref[size_t(t) * H + o] = static_cast<float>(acc);
            }
        }

        mi::AneSplitEngine dyn(ctx, 1, int(H), int(I), int(I), int(rows));
        dyn.start_warmup_async();
        dyn.wait_warmup();
        const bool dcfg_ok = dyn.ready() &&
                             dyn.use_fwht() && dyn.fwht_in_block() == 64 && dyn.fwht_act_block() == 64 &&
                             dyn.estimated_wired_bytes() > 0ull;
        if (!dcfg_ok) {
            std::printf("FAIL ane-split Dyn init: ready=%d in=%d act=%d\n",
                        dyn.ready() ? 1 : 0, dyn.fwht_in_block(), dyn.fwht_act_block());
            ++failures;
        } else {
#ifdef MOMETAL_SHADER_DIR
            const std::string dyn_shader_dir = MOMETAL_SHADER_DIR;
#else
            const std::string dyn_shader_dir = "shaders";
#endif
            ctx.load_shader_file("ane_dyn_split", dyn_shader_dir + "/ane_dyn_split.metal");
            id pso_dyn_pack = ctx.pipeline("ane_dyn_split", "qwen_ane_pack_dyn_i8");
            struct DynPackP { uint32_t M, H, block_rows, stride_xq_bytes, stride_xm_half, fwht_blk, pad0, pad1; };
            constexpr float kQ8Sc = 0.00787353515625f;
            constexpr float kQ8Span = 127.0f * kQ8Sc;
            auto safe_sc = [](float amax) -> __fp16 {
                float s = std::clamp(amax / kQ8Span, 6.103515625e-5f, 65504.0f);
                __fp16 sh = static_cast<__fp16>(s);
                if (float(sh) <= 0.0f) sh = static_cast<__fp16>(6.103515625e-5f);
                return sh;
            };
            const uint32_t n_br = static_cast<uint32_t>(dyn.num_branches());
            const uint32_t I_br = static_cast<uint32_t>(dyn.branch_inter());
            const auto& ws = dyn.weight_slot(0);
            for (uint32_t b = 0u; b < n_br; ++b) {
                const uint32_t off = b * I_br;
                const auto& br = ws.br[b];
                int8_t* wg_dst = static_cast<int8_t*>([(id<MTLBuffer>)br.wg.mtl_buffer contents]);
                int8_t* wu_dst = static_cast<int8_t*>([(id<MTLBuffer>)br.wu.mtl_buffer contents]);
                __fp16* sg_dst = static_cast<__fp16*>([(id<MTLBuffer>)br.sg.mtl_buffer contents]);
                __fp16* su_dst = static_cast<__fp16*>([(id<MTLBuffer>)br.su.mtl_buffer contents]);
                const size_t wgu_st = br.wg.bytes_per_row;
                for (uint32_t o = 0u; o < I_br; ++o) {
                    std::vector<float> rg(wg_ref.begin() + size_t(off + o) * H, wg_ref.begin() + size_t(off + o + 1u) * H);
                    std::vector<float> ru(wu_ref.begin() + size_t(off + o) * H, wu_ref.begin() + size_t(off + o + 1u) * H);
                    mi::fwht_block_contig_f32(rg.data(), H, 64u);
                    mi::fwht_block_contig_f32(ru.data(), H, 64u);
                    float mg = 0.0f, mu = 0.0f;
                    for (uint32_t c = 0u; c < H; ++c) { mg = std::max(mg, std::fabs(rg[c])); mu = std::max(mu, std::fabs(ru[c])); }
                    const __fp16 sg = safe_sc(mg), su = safe_sc(mu);
                    sg_dst[o] = sg; su_dst[o] = su;
                    const float ig = (mg > 0.0f) ? (1.0f / (float(sg) * kQ8Sc)) : 0.0f;
                    const float iu = (mu > 0.0f) ? (1.0f / (float(su) * kQ8Sc)) : 0.0f;
                    for (uint32_t c = 0u; c < H; ++c) {
                        wg_dst[size_t(c) * wgu_st + o] = static_cast<int8_t>(std::clamp(std::nearbyintf(rg[c] * ig), -127.0f, 127.0f));
                        wu_dst[size_t(c) * wgu_st + o] = static_cast<int8_t>(std::clamp(std::nearbyintf(ru[c] * iu), -127.0f, 127.0f));
                    }
                }
                int8_t* wd_dst = static_cast<int8_t*>([(id<MTLBuffer>)br.wd.mtl_buffer contents]);
                __fp16* sd_dst = static_cast<__fp16*>([(id<MTLBuffer>)br.sd.mtl_buffer contents]);
                const size_t wd_st = br.wd.bytes_per_row;
                for (uint32_t h = 0u; h < H; ++h) {
                    std::vector<float> rd(wd_ref.begin() + size_t(h) * I + off, wd_ref.begin() + size_t(h) * I + off + I_br);
                    mi::fwht_block_contig_f32(rd.data(), I_br, 64u, dyn.fwht_act_inv_scale());
                    float md = 0.0f;
                    for (uint32_t c = 0u; c < I_br; ++c) md = std::max(md, std::fabs(rd[c]));
                    const __fp16 sd = safe_sc(md);
                    sd_dst[h] = sd;
                    const float idv = (md > 0.0f) ? (1.0f / (float(sd) * kQ8Sc)) : 0.0f;
                    for (uint32_t c = 0u; c < I_br; ++c) {
                        wd_dst[size_t(c) * wd_st + h] = static_cast<int8_t>(std::clamp(std::nearbyintf(rd[c] * idv), -127.0f, 127.0f));
                    }
                }
            }

            DynPackP dpk{M_tok, H, rows,
                         static_cast<uint32_t>(dyn.input_row_stride_bytes(0)),
                         static_cast<uint32_t>(dyn.xm_row_stride_elems(0)),
                         64u, 0u, 0u};
            uint64_t dv_fork = 0, dv_join = 0;
            dyn.alloc_event_pair(dv_fork, dv_join, 0);
            dyn.schedule_layer_event(0, dv_fork, dv_join, int(M_tok), 0, 0);

            id<MTLCommandBuffer> dcb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> denc = [dcb computeCommandEncoder];
            [denc setComputePipelineState:(id<MTLComputePipelineState>)pso_dyn_pack];
            [denc setBuffer:xb offset:0 atIndex:0];
            [denc setBuffer:(id<MTLBuffer>)dyn.input_mtl_buffer(0) offset:0 atIndex:1];
            [denc setBuffer:(id<MTLBuffer>)dyn.xm_mtl_buffer(0) offset:0 atIndex:2];
            [denc setBytes:&dpk length:sizeof(dpk) atIndex:3];
            [denc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [denc endEncoding];
            [dcb encodeSignalEvent:(id<MTLSharedEvent>)dyn.shared_event(0) value:dv_fork];
            [dcb encodeWaitForEvent:(id<MTLSharedEvent>)dyn.shared_event(0) value:dv_join];
            [dcb commit];
            [dcb waitUntilCompleted];

            const size_t dout_st = dyn.output_row_stride_elems(0);
            const __fp16* dyh = static_cast<const __fp16*>([(id<MTLBuffer>)dyn.output_mtl_buffer(0) contents]);
            std::vector<float> dgot(size_t(M_tok) * H);
            for (uint32_t t = 0u; t < M_tok; ++t) {
                for (uint32_t o = 0u; o < H; ++o) {
                    dgot[size_t(t) * H + o] = static_cast<float>(dyh[size_t(t) * dout_st + o]);
                }
            }
            const double dmse = rel_mse(dgot.data(), ref.data(), ref.size());
            const bool dok = dyn.ready() && std::isfinite(dmse) && dmse < 2.5e-3;
            if (!dok) ++failures;
            std::printf("%s ane-split Dyn E2E %s (H=%u I=%u): rel_MSE=%.2e (H_64+H_64 bar 2.5e-3)\n",
                        dok ? "ok  " : "FAIL", dyn.format_name(), H, I, dmse);
        }
    }
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    ScopedTestCacheDirs cache_guard("mometal_qwen4_ane_cache");
    int failures = 0;
    try {
        @autoreleasepool {
            mi::MetalContext ctx;
            failures += run_fwht_parity_suite(ctx);
            if (argc < 3) {
                std::printf("%s\n", failures ? "test_qwen4_ane: FAILED" : "test_qwen4_ane: passed (FWHT-W8A8 synthetic suite)");
                return failures ? 1 : 0;
            }
            const std::string model_dir = argv[1], ref = std::string(argv[2]) + "/p_chat";
            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
            id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
            mi::SafetensorsStore st;
            st.load_dir_only(ctx.device(), model_dir, {"model.layers.0.", "model.layers.3."}, true, true);
            const q4m::GdnWeights gw = q4m::load_gdn(st, "model.layers.0.linear_attn");
            const q4m::AttnWeights aw = q4m::load_attn(st, "model.layers.3.self_attn");
            q4m::BranchDims bd;
            q4m::Branches br;
            br.init(dev, bd, {&gw.qkv, &gw.z, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o}, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs());
            const uint32_t D = bd.D, out_in = gw.out.in;
            const std::vector<const q4m::Q4W*> gdn_w = {&gw.qkv, &gw.z}, attn_w = {&aw.q, &aw.k, &aw.v};
            uint32_t gdn_out = 0, attn_out = 0;
            for (const q4m::Q4W* w : gdn_w) gdn_out += w->out;
            for (const q4m::Q4W* w : attn_w) attn_out += w->out;
            const uint32_t ch[q4m::AneProj::PLANES] = {D, gdn_out, attn_out, D, out_in};
            const uint32_t max_rows = 512;

            // Inputs: the reference activations of p_chat (31 rows), and 300 unit-variance random rows.
            std::vector<std::vector<float>> inputs(2);
            inputs[0] = read_f32(ref + "/L0.attn_hc.mixed.f32");
            if (inputs[0].empty() || inputs[0].size() % D != 0) throw std::runtime_error("bad L0.attn_hc.mixed.f32");
            const std::vector<float> in3 = read_f32(ref + "/L3.attn_hc.mixed.f32");
            std::mt19937 rng(7);
            std::normal_distribution<float> nd(0.f, 1.f);
            inputs[1].resize(size_t(300) * D);
            for (float& v : inputs[1]) v = nd(rng);

            id<MTLBuffer> xb = [dev newBufferWithLength:size_t(max_rows) * std::max(D, out_in) * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> yg = [dev newBufferWithLength:size_t(max_rows) * gdn_out * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ya = [dev newBufferWithLength:size_t(max_rows) * gdn_out * 4 options:MTLResourceStorageModeShared];

            const std::string dir = std::filesystem::temp_directory_path().string() + "/mometal_test_qwen4_ane." + std::to_string(getpid());
            for (const char* fmt : {"f16", "i8", "w8a8"}) {
                const double bar = std::string(fmt) == "f16" ? 2e-3 : 3e-2;
                mi::AneLinearBuildOptions lo;
                lo.model_dir = model_dir;
                lo.out_dir = dir + "/" + fmt;
                lo.format = fmt;
                lo.rows = 256;
                lo.packs.resize(4);
                lo.packs[0].name = "L0_in";
                lo.packs[0].tensors = {"model.layers.0.linear_attn.in_proj_qkv", "model.layers.0.linear_attn.in_proj_z"};
                lo.packs[1].name = "L1_in";
                lo.packs[1].tensors = {"model.layers.3.self_attn.q_proj", "model.layers.3.self_attn.k_proj", "model.layers.3.self_attn.v_proj"};
                lo.packs[2].name = "L0_out";
                lo.packs[2].tensors = {"model.layers.0.linear_attn.out_proj"};
                lo.packs[3].name = "L1_out";
                lo.packs[3].tensors = {"model.layers.3.self_attn.o_proj"};
                const mi::AneBuildResult b = mi::build_ane_linear_packs(lo);
                if (!b.ok) throw std::runtime_error(std::string("build ") + fmt + ": " + b.error);
                std::string why;
                lo.out_dir.clear();
                if (!mi::verify_ane_linear_packs(lo, dir + "/" + fmt, &why)) {
                    std::printf("FAIL %s: verify_ane_linear_packs rejects the packs it just built (%s)\n", fmt, why.c_str());
                    ++failures;
                }
                if (std::string(fmt) == "f16") {
                    // Integrity sum: 4 MB of weight.bin rewritten at a sixth of its size (away from its start, thirds and
                    // end), and a sum file in the format before full-weight hashing, must each be rejected before CoreML.
                    const std::string mlc = dir + "/f16/L0_in_f16.mlmodelc", wpath = mlc + "/weights/weight.bin";
                    const uintmax_t wsize = std::filesystem::file_size(wpath);
                    const size_t at = static_cast<size_t>(wsize / 6), n = size_t(4) << 20;
                    std::vector<char> keep(n), bad(n);
                    {
                        std::fstream f(wpath, std::ios::in | std::ios::out | std::ios::binary);
                        f.seekg(static_cast<std::streamoff>(at));
                        f.read(keep.data(), static_cast<std::streamsize>(n));
                        for (size_t i = 0; i < n; ++i) bad[i] = static_cast<char>(keep[i] ^ 0x5A);
                        f.seekp(static_cast<std::streamoff>(at));
                        f.write(bad.data(), static_cast<std::streamsize>(n));
                    }
                    bool threw = false;
                    try {
                        q4m::AneProj bad_proj(dev, dir + "/f16", "f16", {false, true}, ch, static_cast<int>(max_rows));
                    } catch (const std::exception&) {
                        threw = true;
                    }
                    std::string why2;
                    const bool rejected = !mi::ane_linear_bundle_check(mlc, &why2) && !mi::verify_ane_linear_packs(lo, dir + "/f16") && threw;
                    std::printf("%s f16  4 MB of L0 weight.bin changed at byte %zu of %ju: rejected by the bundle check, "
                                "verify_ane_linear_packs and AneProj (%s)\n", rejected ? "ok  " : "FAIL", at, wsize, why2.c_str());
                    if (!rejected) ++failures;
                    {
                        std::fstream f(wpath, std::ios::in | std::ios::out | std::ios::binary);
                        f.seekp(static_cast<std::streamoff>(at));
                        f.write(keep.data(), static_cast<std::streamsize>(n));
                    }
                    const std::string sum_path = mlc + "/mometal.sum";
                    std::string sum;
                    {
                        std::ifstream f(sum_path, std::ios::binary);
                        sum.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    }
                    const bool restored = mi::ane_linear_bundle_check(mlc);
                    {
                        std::ofstream f(sum_path, std::ios::binary | std::ios::trunc);
                        f << "e16a98ee236bdc72";   // 16 hex digits: the earlier sampled sum's format
                    }
                    why2.clear();
                    const bool old_rejected = !mi::ane_linear_bundle_check(mlc, &why2);
                    {
                        std::ofstream f(sum_path, std::ios::binary | std::ios::trunc);
                        f << sum;
                    }
                    std::printf("%s f16  restored weights pass the check again; a sum in the earlier format is rejected (%s)\n",
                                restored && old_rejected ? "ok  " : "FAIL", why2.c_str());
                    if (!restored || !old_rejected) ++failures;
                }
                q4m::AneProj ane(dev, dir + "/" + fmt, fmt, {false, true}, ch, static_cast<int>(max_rows));
                const uint32_t R = static_cast<uint32_t>(ane.rows());
                for (int layer = 0; layer < 2; ++layer) {
                    const std::vector<const q4m::Q4W*>& ws = layer ? attn_w : gdn_w;
                    const uint32_t O = layer ? attn_out : gdn_out;
                    const q4m::AneProj::Plane plane = layer ? q4m::AneProj::OUT_ATTN : q4m::AneProj::OUT_GDN;
                    for (int in = 0; in < 2; ++in) {
                        const std::vector<float>& xin = (in == 0 && layer == 1) ? in3 : inputs[size_t(in)];
                        const uint32_t M = static_cast<uint32_t>(xin.size() / D);
                        __fp16* xh = static_cast<__fp16*>([xb contents]);
                        for (size_t i = 0; i < size_t(M) * D; ++i) xh[i] = static_cast<__fp16>(xin[i]);
                        const int nsub = static_cast<int>((M + R - 1) / R);
                        for (int slot = 0; slot < q4m::AneProj::kSlots; ++slot) {
                            // GPU reference: each of the pack's tensors, then side by side in yg.
                            std::vector<id<MTLBuffer>> part;
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (const q4m::Q4W* w : ws) {
                                part.push_back([dev newBufferWithLength:size_t(M) * w->out * 4 options:MTLResourceStorageModeShared]);
                                br.encode_linear(enc, *w, xb, 0, part.back(), 0, M);
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            uint32_t o0 = 0;
                            for (size_t t = 0; t < ws.size(); ++t) {
                                const float* src = static_cast<const float*>([part[t] contents]);
                                float* g = static_cast<float*>([yg contents]);
                                for (uint32_t m = 0; m < M; ++m)
                                    std::memcpy(g + size_t(m) * O + o0, src + size_t(m) * ws[t]->out, ws[t]->out * 4);
                                o0 += ws[t]->out;
                            }
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                            // ANE: x -> plane, signal, wait for the pack, plane -> float32 rows.
                            for (int s = 0; s < nsub; ++s) {
                                const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                                br.encode_transpose(enc, false, xb, size_t(m0) * D * 2, D, ane.buffer(q4m::AneProj::IN_X, slot, s), 0,
                                                    ane.stride(q4m::AneProj::IN_X), rows, D);
                            }
                            [enc endEncoding];
                            const uint64_t gv = ane.next_gpu_value(slot), av = ane.next_ane_value(slot);
                            [cb encodeSignalEvent:(id<MTLSharedEvent>)ane.gpu_event(slot) value:gv];
                            ane.submit(layer, slot, nsub, gv, av);
                            [cb encodeWaitForEvent:(id<MTLSharedEvent>)ane.ane_event(slot) value:av];
                            enc = [cb computeCommandEncoder];
                            for (int s = 0; s < nsub; ++s) {
                                const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                                br.encode_transpose(enc, true, ane.buffer(plane, slot, s), 0, ane.stride(plane), ya, size_t(m0) * O * 4, O, O, rows);
                            }
                            [enc endEncoding];
                            [cb commit];
                            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                            while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError &&
                                   std::chrono::steady_clock::now() < deadline)
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            if (cb.status != MTLCommandBufferStatusCompleted) {
                                ane.release_waits();
                                [cb waitUntilCompleted];
                                throw std::runtime_error("ANE round trip did not complete");
                            }
                            if (const std::string e = ane.take_error(); !e.empty()) throw std::runtime_error("ANE: " + e);
                            const double err = rel_l2(static_cast<const float*>([ya contents]), static_cast<const float*>([yg contents]),
                                                      size_t(M) * O);
                            const bool ok = std::isfinite(err) && err <= bar;
                            if (!ok) ++failures;
                            std::printf("%s %-4s L%d (%s) %3u rows slot %d: rel L2 vs GPU %.2e (bar %.0e)\n", ok ? "ok  " : "FAIL", fmt,
                                        layer ? 3 : 0, layer ? "attention q,k,v" : "GDN qkv,z", M, slot, err, bar);
                        }
                    }
                    // Also check L<i>_out (K=4096 split into 2x2048 in MIL) on 300 random rows.
                    const q4m::Q4W& ow = layer ? aw.o : gw.out;
                    const uint32_t M = 300u;
                    __fp16* xh = static_cast<__fp16*>([xb contents]);
                    for (size_t i = 0; i < size_t(M) * out_in; ++i) xh[i] = static_cast<__fp16>(nd(rng));
                    const int nsub = static_cast<int>((M + R - 1) / R);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    br.encode_linear(enc, ow, xb, 0, yg, 0, M);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    for (int s = 0; s < nsub; ++s) {
                        const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                        br.encode_transpose(enc, false, xb, size_t(m0) * out_in * 2, out_in, ane.buffer(q4m::AneProj::IN_OUT, 0, s), 0,
                                            ane.stride(q4m::AneProj::IN_OUT), rows, out_in);
                    }
                    [enc endEncoding];
                    const uint64_t gv = ane.next_gpu_value(0), av = ane.next_ane_value(0);
                    [cb encodeSignalEvent:(id<MTLSharedEvent>)ane.gpu_event(0) value:gv];
                    ane.submit(layer, 0, nsub, gv, av, q4m::AneProj::PACK_OUT);
                    [cb encodeWaitForEvent:(id<MTLSharedEvent>)ane.ane_event(0) value:av];
                    enc = [cb computeCommandEncoder];
                    for (int s = 0; s < nsub; ++s) {
                        const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                        br.encode_transpose(enc, true, ane.buffer(q4m::AneProj::OUT_D, 0, s), 0, ane.stride(q4m::AneProj::OUT_D), ya,
                                            size_t(m0) * D * 4, D, D, rows);
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (const std::string e = ane.take_error(); !e.empty()) throw std::runtime_error("ANE out: " + e);
                    const double err = rel_l2(static_cast<const float*>([ya contents]), static_cast<const float*>([yg contents]),
                                              size_t(M) * D);
                    const bool ok = ane.has_out() && std::isfinite(err) && err <= bar;
                    if (!ok) ++failures;
                    std::printf("%s %-4s L%d (%s) %3u rows: rel L2 vs GPU %.2e (bar %.0e)\n", ok ? "ok  " : "FAIL", fmt,
                                layer ? 3 : 0, layer ? "attention o_proj" : "GDN out_proj", M, err, bar);
                }
            }
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", failures ? "test_qwen4_ane: FAILED" : "test_qwen4_ane: passed");
    return failures ? 1 : 0;
}
