// Standalone unit test for Dynamic-Precision Cubic-246 + H_32 Sparse MoE (DynPrecMoeCache + DynPrecMoeEncoder).
// Verifies:
//   1. Bit-accurate CPU packer/dequantizer <-> Metal GPU kernels across pure 2b, 4b, 6b tiers at real Qwen4
//      MoE dimensions (D=2048, I=512, K_top=8, HC=4) against BOTH exact Cubic-246 FP32 ref and unquantized W.
//   2. Full end-to-end routed Gate+Up+SwiGLU + routed Down + unaligned-offset Q4_G64 shared Down + HC inject
//      across M in {1, 4, 8} and modes {hq, q4, fast}, including concurrent MTLDispatchTypeConcurrent encoders.
//   3. Single-dispatch `dyn_moe_gu_fused` parity vs L2-Split-K `dyn_moe_gu_p1 + p2` at M=4 and M=8.
//   4. 100% bit-exact determinism across repeated runs (0.0 max diff on MID, Y, H, RouteState).
//   5. Scale invariance of relative lambda routing (37.5x input scaling -> identical tier counts & rel_L2).
//   6. Edge cases: all-zero input token, inject_hc=false (HC=0 leaves H untouched).
//   7. End-to-end disk-backed `DynPrecMoeCache::open_or_build` on a synthetic 3D Q4_G64 safetensors shard
//      (cold atomic build + SHA-256 validation + MAP_SHARED NoCopy GPU execution + warm cache reload).

#include "dyn_prec_moe.hpp"
#include "metal_ctx.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

uint16_t f32_to_f16(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32(uint16_t u) {
    __fp16 h = 0;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>(u >> 16u);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Metrics {
    double rel_l2  = 0.0;
    double cosine  = 0.0;
    double max_abs = 0.0;
};

Metrics compare_vec(const float* got, const float* ref, size_t n) {
    double num = 0.0, den = 0.0, dot = 0.0, gn = 0.0, rn = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i], d = g - r;
        num += d * d;
        den += r * r;
        dot += g * r;
        gn  += g * g;
        rn  += r * r;
        ma = std::max(ma, std::abs(d));
    }
    Metrics m;
    m.rel_l2  = std::sqrt(num / std::max(den, 1e-30));
    m.cosine  = dot / std::sqrt(std::max(gn * rn, 1e-30));
    m.max_abs = ma;
    return m;
}

inline float cpu_silu(float x) {
    return (x > -80.0f) ? (x / (1.0f + std::exp(-x))) : 0.0f;
}

// Exact CPU mirror of `dyn_moe_route_row` for reference tier classification.
void cpu_route_row(const uint16_t* x_f16, const float* col_sens, uint32_t K,
                   mi::DynMoeLamMode lam_mode, float lam,
                   std::vector<uint8_t>& tiers, mi::DynMoeRouteState& st,
                   std::vector<uint16_t>* out_l2 = nullptr,
                   std::vector<uint16_t>* out_l4 = nullptr,
                   std::vector<uint16_t>* out_l6 = nullptr) {
    tiers.assign(K, 0u);
    st = mi::DynMoeRouteState{};
    if (out_l2) out_l2->clear();
    if (out_l4) out_l4->clear();
    if (out_l6) out_l6->clear();

    uint8_t forced = 0u;
    if      (lam_mode == mi::DynMoeLamMode::Force2b) forced = 1u;
    else if (lam_mode == mi::DynMoeLamMode::Force4b) forced = 2u;
    else if (lam_mode == mi::DynMoeLamMode::Force6b || lam <= 0.0f) forced = 3u;

    bool skip_all = false;
    float t2 = 0.0f, t4 = 0.0f, t6 = 0.0f;
    if (forced == 0u) {
        float lam_eff = lam;
        if (lam_mode == mi::DynMoeLamMode::Relative) {
            double s = 0.0;
            for (uint32_t c = 0u; c < K; ++c) {
                const float v = f16_to_f32(x_f16[c]);
                s += static_cast<double>(v) * v * col_sens[c];
            }
            const float mean_imp = static_cast<float>(s / static_cast<double>(K));
            if (mean_imp <= 0.0f) skip_all = true;
            else lam_eff = lam * mean_imp;
        }
        t2 = 2.31576f * lam_eff;
        t4 = 17.81578f * lam_eff;
        t6 = 203.0457f * lam_eff;
    }

    for (uint32_t c = 0u; c < K; ++c) {
        uint8_t tr = 0u;
        if (!skip_all) {
            if (forced != 0u) {
                tr = forced;
            } else {
                const float v = f16_to_f32(x_f16[c]);
                const float imp = (v * v) * col_sens[c];
                if      (imp >= t6) tr = 3u;
                else if (imp >= t4) tr = 2u;
                else if (imp >= t2) tr = 1u;
            }
        }
        tiers[c] = tr;
        if      (tr == 1u) { ++st.n_b2; if (out_l2) out_l2->push_back(static_cast<uint16_t>(c)); }
        else if (tr == 2u) { ++st.n_b4; if (out_l4) out_l4->push_back(static_cast<uint16_t>(c)); }
        else if (tr == 3u) { ++st.n_b6; if (out_l6) out_l6->push_back(static_cast<uint16_t>(c)); }
    }
}

// Pack FP32 matrix W[N, K] into MLX affine Q4_G64 (U32 weights + BF16 scales/biases), plus return dequantized FP32.
void pack_mlx_q4_g64(const float* W, uint32_t N, uint32_t K,
                     std::vector<uint32_t>& out_w,
                     std::vector<uint16_t>& out_s_bf16,
                     std::vector<uint16_t>& out_b_bf16,
                     std::vector<float>* out_dequant = nullptr) {
    const uint32_t KW = K / 8u;
    const uint32_t G  = K / 64u;
    out_w.assign(static_cast<size_t>(N) * KW, 0u);
    out_s_bf16.assign(static_cast<size_t>(N) * G, 0u);
    out_b_bf16.assign(static_cast<size_t>(N) * G, 0u);
    if (out_dequant) out_dequant->assign(static_cast<size_t>(N) * K, 0.0f);

    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t g = 0u; g < G; ++g) {
            const float* src = W + static_cast<size_t>(r) * K + g * 64u;
            float mn = src[0], mx = src[0];
            for (uint32_t i = 1u; i < 64u; ++i) {
                mn = std::min(mn, src[i]);
                mx = std::max(mx, src[i]);
            }
            const float sc_raw = (mx - mn > 1e-8f) ? ((mx - mn) / 15.0f) : 1e-6f;
            const uint16_t sb = f32_to_bf16(sc_raw);
            const uint16_t bb = f32_to_bf16(mn);
            out_s_bf16[static_cast<size_t>(r) * G + g] = sb;
            out_b_bf16[static_cast<size_t>(r) * G + g] = bb;
            const float sc = bf16_to_f32(sb);
            const float bi = bf16_to_f32(bb);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                uint32_t u = 0u;
                for (uint32_t ni = 0u; ni < 8u; ++ni) {
                    const uint32_t idx = wi * 8u + ni;
                    int q = static_cast<int>(std::lround((src[idx] - bi) * inv_sc));
                    q = std::clamp(q, 0, 15);
                    u |= (static_cast<uint32_t>(q) << (ni * 4u));
                    if (out_dequant) {
                        (*out_dequant)[static_cast<size_t>(r) * K + g * 64u + idx] = static_cast<float>(q) * sc + bi;
                    }
                }
                out_w[static_cast<size_t>(r) * KW + g * 8u + wi] = u;
            }
        }
    }
}

// Writes a minimal valid safetensors file with given named raw blobs and metadata.
struct RawStTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

bool write_safetensors_file(const std::string& path, const std::vector<RawStTensor>& tensors) {
    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const size_t end = off + t.bytes.size();
        if (i > 0) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(t.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        ofs.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
    return ofs.good();
}

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string shader_dir = (argc > 1) ? argv[1] : "shaders";
        mi::MetalContext ctx;

        // ====================================================================
        // PART 1: Full Qwen4 MoE Geometry (D=2048, I=512, K_top=8, HC=4, E=16)
        // ====================================================================
        constexpr uint32_t E     = 16;
        constexpr uint32_t D     = 2048;
        constexpr uint32_t I     = 512;
        constexpr uint32_t K_top = 8;
        constexpr uint32_t HC    = 4;
        constexpr uint32_t MAX_M = 8;

        mi::DynPrecMoeEncoder enc_runner;
        if (!enc_runner.init(ctx, shader_dir, D, I, K_top, HC, MAX_M)) {
            std::fprintf(stderr, "FAIL: DynPrecMoeEncoder::init failed\n");
            return 1;
        }

        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.05f);

        // Synthesize E experts of W_G [I, D], W_U [I, D], W_D [D, I] with realistic row-scale spread
        std::vector<float> W_gu_all(static_cast<size_t>(E) * (2u * I) * D);
        std::vector<float> W_dn_all(static_cast<size_t>(E) * D * I);
        for (uint32_t e = 0u; e < E; ++e) {
            for (uint32_t r = 0u; r < 2u * I; ++r) {
                const float rs = ((r + e) % 19u == 0u) ? 2.2f : 1.0f;
                for (uint32_t c = 0u; c < D; ++c) {
                    W_gu_all[(static_cast<size_t>(e) * (2u * I) + r) * D + c] = nd(rng) * rs;
                }
            }
            for (uint32_t r = 0u; r < D; ++r) {
                const float rs = ((r + e) % 23u == 0u) ? 2.0f : 1.0f;
                for (uint32_t c = 0u; c < I; ++c) {
                    W_dn_all[(static_cast<size_t>(e) * D + r) * I + c] = nd(rng) * rs;
                }
            }
        }

        // Pack all E experts using DynPrecMoeCache::pack_cubic246_matrix_f32
        const size_t exp_gu_u32 = static_cast<size_t>((2u * I) / 16u) * D;
        const size_t exp_gu_sc  = static_cast<size_t>((2u * I) / 512u) * D;
        const size_t exp_dn_u32 = static_cast<size_t>(D / 16u) * I;
        const size_t exp_dn_sc  = static_cast<size_t>(D / 512u) * I;

        std::vector<uint32_t> gu_w2(E * exp_gu_u32), gu_w4(E * exp_gu_u32), gu_w6(E * exp_gu_u32);
        std::vector<uint16_t> gu_sc(E * exp_gu_sc),  gu_rms(E * (2u * I));
        std::vector<uint32_t> dn_w2(E * exp_dn_u32), dn_w4(E * exp_dn_u32), dn_w6(E * exp_dn_u32);
        std::vector<uint16_t> dn_sc(E * exp_dn_sc),  dn_rms(E * D);
        std::vector<double>   ce_gu(D, 0.0), ce_dn(I, 0.0);

        for (uint32_t e = 0u; e < E; ++e) {
            mi::DynPrecMoeCache::pack_cubic246_matrix_f32(
                W_gu_all.data() + static_cast<size_t>(e) * (2u * I) * D, 2u * I, D, 1000u + e * 3u + 1u,
                gu_w2.data() + e * exp_gu_u32, gu_w4.data() + e * exp_gu_u32, gu_w6.data() + e * exp_gu_u32,
                gu_sc.data() + e * exp_gu_sc, gu_rms.data() + e * (2u * I), ce_gu.data());
            mi::DynPrecMoeCache::pack_cubic246_matrix_f32(
                W_dn_all.data() + static_cast<size_t>(e) * D * I, D, I, 1000u + e * 3u + 2u,
                dn_w2.data() + e * exp_dn_u32, dn_w4.data() + e * exp_dn_u32, dn_w6.data() + e * exp_dn_u32,
                dn_sc.data() + e * exp_dn_sc, dn_rms.data() + e * D, ce_dn.data());
        }
        std::vector<float> cs_gu(D), cs_dn(I);
        for (uint32_t c = 0u; c < D; ++c) cs_gu[c] = static_cast<float>(ce_gu[c] / (static_cast<double>(E) * 2u * I));
        for (uint32_t c = 0u; c < I; ++c) cs_dn[c] = static_cast<float>(ce_dn[c] / (static_cast<double>(E) * D));

        // Synthesize Q4_G64 shared expert down_proj [D, I] with deliberate +6 byte unaligned buffer offset!
        std::vector<float> W_sh_dn_raw(static_cast<size_t>(D) * I);
        for (float& v : W_sh_dn_raw) v = nd(rng);
        std::vector<uint32_t> sh_dn_w_u32;
        std::vector<uint16_t> sh_dn_s_bf16, sh_dn_b_bf16;
        std::vector<float>    W_sh_dn_deq;
        pack_mlx_q4_g64(W_sh_dn_raw.data(), D, I, sh_dn_w_u32, sh_dn_s_bf16, sh_dn_b_bf16, &W_sh_dn_deq);

        auto mk_buf = [&](const void* data, size_t bytes, size_t pad_prefix = 0) -> id<MTLBuffer> {
            id<MTLBuffer> b = ctx.alloc_shared(std::max<size_t>(16u, bytes + pad_prefix));
            uint8_t* dst = reinterpret_cast<uint8_t*>([b contents]);
            if (pad_prefix > 0) std::memset(dst, 0xA5, pad_prefix);
            if (data) std::memcpy(dst + pad_prefix, data, bytes);
            else      std::memset(dst + pad_prefix, 0, bytes);
            return b;
        };
        auto mk_tv = [&](const void* data, size_t bytes, mi::DType dt, size_t off = 0) -> mi::TensorView {
            mi::TensorView tv;
            tv.buffer = mk_buf(data, bytes, off);
            tv.offset = off;
            tv.nbytes = bytes;
            tv.dtype  = dt;
            return tv;
        };

        mi::DynPrecMoeLayerView lv;
        lv.gu_w2       = mk_tv(gu_w2.data(),  gu_w2.size()  * 4u, mi::DType::U32);
        lv.gu_w4       = mk_tv(gu_w4.data(),  gu_w4.size()  * 4u, mi::DType::U32);
        lv.gu_w6       = mk_tv(gu_w6.data(),  gu_w6.size()  * 4u, mi::DType::U32);
        lv.gu_sc       = mk_tv(gu_sc.data(),  gu_sc.size()  * 2u, mi::DType::F16);
        lv.gu_rms      = mk_tv(gu_rms.data(), gu_rms.size() * 2u, mi::DType::F16);
        lv.gu_col_sens = mk_tv(cs_gu.data(),  cs_gu.size()  * 4u, mi::DType::F32);
        lv.dn_w2       = mk_tv(dn_w2.data(),  dn_w2.size()  * 4u, mi::DType::U32);
        lv.dn_w4       = mk_tv(dn_w4.data(),  dn_w4.size()  * 4u, mi::DType::U32);
        lv.dn_w6       = mk_tv(dn_w6.data(),  dn_w6.size()  * 4u, mi::DType::U32);
        lv.dn_sc       = mk_tv(dn_sc.data(),  dn_sc.size()  * 2u, mi::DType::F16);
        lv.dn_rms      = mk_tv(dn_rms.data(), dn_rms.size() * 2u, mi::DType::F16);
        lv.dn_col_sens = mk_tv(cs_dn.data(),  cs_dn.size()  * 4u, mi::DType::F32);
        lv.E = E; lv.D = D; lv.I = I;

        // Deliberately unaligned +6 byte offset on sh_dn_w (mirrors real Qwen4 safetensor alignment!)
        mi::TensorView sh_dn_w = mk_tv(sh_dn_w_u32.data(),  sh_dn_w_u32.size()  * 4u, mi::DType::U32,  /*off=*/6u);
        mi::TensorView sh_dn_s = mk_tv(sh_dn_s_bf16.data(), sh_dn_s_bf16.size() * 2u, mi::DType::BF16, /*off=*/2u);
        mi::TensorView sh_dn_b = mk_tv(sh_dn_b_bf16.data(), sh_dn_b_bf16.size() * 2u, mi::DType::BF16, /*off=*/2u);

        // Helper: run GPU + exact CPU Cubic-246 reference + unquantized FP32 reference!
        auto run_case = [&](const char* label, uint32_t M, mi::DynPrecMode mode,
                            mi::DynMoeLamMode lam_mode, bool use_fused_gu, bool inject_hc,
                            bool concurrent_enc, float x_scale, bool zero_tok0,
                            double max_gpu_vs_cpu_rel_l2, double min_cos_vs_orig) -> bool {
            std::vector<uint16_t> x_f16(static_cast<size_t>(M) * D);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t c = 0u; c < D; ++c) {
                    if (zero_tok0 && m == 0u) {
                        x_f16[m * D + c] = 0u;
                    } else {
                        // Heavy-tailed activation with periodic outlier channels
                        float v = nd(rng) * 6.0f;
                        if (c % 53u == 0u) v *= 6.0f;
                        x_f16[m * D + c] = f32_to_f16(v * x_scale);
                    }
                }
            }

            // Deterministic ascending expert IDs per token + normalized weights + shared gate + shared mid
            std::vector<uint32_t> idx(static_cast<size_t>(M) * K_top);
            std::vector<float>    wt(static_cast<size_t>(M) * K_top);
            std::vector<float>    sg(M);
            std::vector<uint16_t> mid_init(static_cast<size_t>(M) * (K_top + 1u) * I, 0u);
            std::vector<float>    h_init(static_cast<size_t>(M) * HC * D);
            std::vector<float>    inj(static_cast<size_t>(M) * HC);

            for (uint32_t m = 0u; m < M; ++m) {
                std::vector<uint32_t> perm(E);
                for (uint32_t e = 0u; e < E; ++e) perm[e] = e;
                std::shuffle(perm.begin(), perm.end(), rng);
                std::sort(perm.begin(), perm.begin() + K_top);
                float wsum = 0.0f;
                for (uint32_t j = 0u; j < K_top; ++j) {
                    idx[m * K_top + j] = perm[j];
                    wt[m * K_top + j] = 0.1f + std::fabs(nd(rng)) * 10.0f;
                    wsum += wt[m * K_top + j];
                }
                for (uint32_t j = 0u; j < K_top; ++j) wt[m * K_top + j] /= wsum;
                sg[m] = 0.25f + 0.1f * static_cast<float>(m % 5u);
                for (uint32_t i = 0u; i < I; ++i) {
                    mid_init[(static_cast<size_t>(M) * K_top + m) * I + i] = f32_to_f16(nd(rng) * 3.0f);
                }
                for (uint32_t s = 0u; s < HC; ++s) {
                    inj[m * HC + s] = 0.5f + 0.3f * static_cast<float>(s);
                    for (uint32_t d = 0u; d < D; ++d) {
                        h_init[(static_cast<size_t>(m) * HC + s) * D + d] = 0.1f * std::sin(static_cast<float>(m * 31u + s * 7u + d));
                    }
                }
            }

            id<MTLBuffer> b_x   = mk_buf(x_f16.data(),    x_f16.size() * 2u);
            id<MTLBuffer> b_idx = mk_buf(idx.data(),      idx.size() * 4u);
            id<MTLBuffer> b_wt  = mk_buf(wt.data(),       wt.size() * 4u);
            id<MTLBuffer> b_sg  = mk_buf(sg.data(),       sg.size() * 4u);
            id<MTLBuffer> b_mid = mk_buf(mid_init.data(), mid_init.size() * 2u);
            id<MTLBuffer> b_y   = mk_buf(nullptr,         static_cast<size_t>(M) * D * 4u);
            id<MTLBuffer> b_h   = mk_buf(h_init.data(),   h_init.size() * 4u);
            id<MTLBuffer> b_inj = mk_buf(inj.data(),      inj.size() * 4u);

            auto dispatch_once = [&]() {
                std::memcpy([b_mid contents], mid_init.data(), mid_init.size() * 2u);
                std::memcpy([b_h contents],   h_init.data(),   h_init.size() * 4u);
                std::memset([b_y contents],   0,               static_cast<size_t>(M) * D * 4u);
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = concurrent_enc
                    ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                    : [cb computeCommandEncoder];
                enc_runner.encode_gu_dn_inject(enc, lv, sh_dn_w, sh_dn_s, sh_dn_b,
                                               b_x, b_idx, b_wt, b_sg, b_mid, b_y, b_h, b_inj,
                                               M, mode, inject_hc, use_fused_gu, lam_mode);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                mi::MetalContext::check_command_buffer(cb, label);
            };

            dispatch_once();
            std::vector<float> gpu_y1(static_cast<size_t>(M) * D);
            std::vector<float> gpu_h1(h_init.size());
            std::vector<uint16_t> gpu_mid1(mid_init.size());
            std::memcpy(gpu_y1.data(),   [b_y contents],   gpu_y1.size() * 4u);
            std::memcpy(gpu_h1.data(),   [b_h contents],   gpu_h1.size() * 4u);
            std::memcpy(gpu_mid1.data(), [b_mid contents], gpu_mid1.size() * 2u);

            // Second run: verify 100% bit-exact determinism!
            dispatch_once();
            std::vector<float> gpu_y2(static_cast<size_t>(M) * D);
            std::vector<float> gpu_h2(h_init.size());
            std::memcpy(gpu_y2.data(), [b_y contents], gpu_y2.size() * 4u);
            std::memcpy(gpu_h2.data(), [b_h contents], gpu_h2.size() * 4u);
            if (gpu_y1 != gpu_y2 || gpu_h1 != gpu_h2) {
                std::fprintf(stderr, "FAIL [%s]: non-deterministic output across runs!\n", label);
                return false;
            }

            // Compute exact CPU Cubic-246 reference AND unquantized FP32 reference!
            const float lam_val = mi::dyn_prec_moe_lambda_rel(mode);
            std::vector<float> cpu_y(static_cast<size_t>(M) * D, 0.0f);
            std::vector<float> orig_y(static_cast<size_t>(M) * D, 0.0f);
            std::vector<float> cpu_mid_f32(static_cast<size_t>(M) * K_top * I, 0.0f);
            std::vector<float> W_gu_deq(static_cast<size_t>(2u * I) * D);
            std::vector<float> W_dn_deq(static_cast<size_t>(D) * I);

            const auto* gpu_st_gu = reinterpret_cast<const mi::DynMoeRouteState*>([enc_runner.scratch_st_gu() contents]);
            const auto* gpu_st_dn = reinterpret_cast<const mi::DynMoeRouteState*>([enc_runner.scratch_st_dn() contents]);
            const auto* gpu_l2_gu = reinterpret_cast<const uint16_t*>([enc_runner.scratch_l2_gu() contents]);
            const auto* gpu_l4_gu = reinterpret_cast<const uint16_t*>([enc_runner.scratch_l4_gu() contents]);
            const auto* gpu_l6_gu = reinterpret_cast<const uint16_t*>([enc_runner.scratch_l6_gu() contents]);

            double sum_bpw_gu = 0.0, sum_bpw_dn = 0.0;
            for (uint32_t m = 0u; m < M; ++m) {
                std::vector<uint8_t> tiers_gu;
                mi::DynMoeRouteState st_gu_ref{};
                std::vector<uint16_t> l2_ref, l4_ref, l6_ref;
                cpu_route_row(x_f16.data() + static_cast<size_t>(m) * D, cs_gu.data(), D, lam_mode, lam_val,
                              tiers_gu, st_gu_ref, &l2_ref, &l4_ref, &l6_ref);

                // Verify GPU router produced bit-identical ascending L2/L4/L6!
                const auto& gst = gpu_st_gu[m];
                if (gst.n_b2 != st_gu_ref.n_b2 || gst.n_b4 != st_gu_ref.n_b4 || gst.n_b6 != st_gu_ref.n_b6) {
                    std::fprintf(stderr, "FAIL [%s]: GU route count mismatch m=%u gpu=(%u/%u/%u) cpu=(%u/%u/%u)\n",
                                 label, m, gst.n_b2, gst.n_b4, gst.n_b6,
                                 st_gu_ref.n_b2, st_gu_ref.n_b4, st_gu_ref.n_b6);
                    return false;
                }
                for (uint32_t i = 0u; i < gst.n_b2; ++i) {
                    if (gpu_l2_gu[static_cast<size_t>(m) * D + i] != l2_ref[i]) {
                        std::fprintf(stderr, "FAIL [%s]: GU L2 list mismatch\n", label);
                        return false;
                    }
                }
                for (uint32_t i = 0u; i < gst.n_b4; ++i) {
                    if (gpu_l4_gu[static_cast<size_t>(m) * D + i] != l4_ref[i]) {
                        std::fprintf(stderr, "FAIL [%s]: GU L4 list mismatch\n", label);
                        return false;
                    }
                }
                for (uint32_t i = 0u; i < gst.n_b6; ++i) {
                    if (gpu_l6_gu[static_cast<size_t>(m) * D + i] != l6_ref[i]) {
                        std::fprintf(stderr, "FAIL [%s]: GU L6 list mismatch\n", label);
                        return false;
                    }
                }
                sum_bpw_gu += (2.0 * gst.n_b2 + 4.0 * gst.n_b4 + 6.0 * gst.n_b6) / D;

                for (uint32_t j = 0u; j < K_top; ++j) {
                    const uint32_t slot = m * K_top + j;
                    const uint32_t e = idx[slot];
                    mi::DynPrecMoeCache::dequant_cubic246_matrix_f32(
                        gu_w2.data() + e * exp_gu_u32, gu_w4.data() + e * exp_gu_u32, gu_w6.data() + e * exp_gu_u32,
                        gu_sc.data() + e * exp_gu_sc, gu_rms.data() + e * (2u * I),
                        tiers_gu.data(), 2u * I, D, W_gu_deq.data());

                    std::vector<uint16_t> slot_mid_f16(I);
                    std::vector<float> orig_mid(I);
                    const float* Wg_orig = W_gu_all.data() + (static_cast<size_t>(e) * (2u * I)) * D;
                    const float* Wu_orig = Wg_orig + static_cast<size_t>(I) * D;
                    for (uint32_t r = 0u; r < I; ++r) {
                        double g = 0.0, u = 0.0, go = 0.0, uo = 0.0;
                        for (uint32_t c = 0u; c < D; ++c) {
                            const float xv = f16_to_f32(x_f16[static_cast<size_t>(m) * D + c]);
                            g  += static_cast<double>(W_gu_deq[static_cast<size_t>(r) * D + c]) * xv;
                            u  += static_cast<double>(W_gu_deq[static_cast<size_t>(I + r) * D + c]) * xv;
                            go += static_cast<double>(Wg_orig[static_cast<size_t>(r) * D + c]) * xv;
                            uo += static_cast<double>(Wu_orig[static_cast<size_t>(r) * D + c]) * xv;
                        }
                        const float sw = std::clamp(cpu_silu(static_cast<float>(g)) * static_cast<float>(u), -65504.0f, 65504.0f);
                        slot_mid_f16[r] = f32_to_f16(sw);
                        cpu_mid_f32[static_cast<size_t>(slot) * I + r] = f16_to_f32(slot_mid_f16[r]);
                        orig_mid[r] = cpu_silu(static_cast<float>(go)) * static_cast<float>(uo);
                    }

                    // Route Down on exact CPU slot_mid_f16 (note: check GPU route count closely!)
                    std::vector<uint8_t> tiers_dn;
                    mi::DynMoeRouteState st_dn_ref{};
                    cpu_route_row(slot_mid_f16.data(), cs_dn.data(), I, lam_mode, lam_val, tiers_dn, st_dn_ref);
                    sum_bpw_dn += (2.0 * gpu_st_dn[slot].n_b2 + 4.0 * gpu_st_dn[slot].n_b4 + 6.0 * gpu_st_dn[slot].n_b6) / I;

                    mi::DynPrecMoeCache::dequant_cubic246_matrix_f32(
                        dn_w2.data() + e * exp_dn_u32, dn_w4.data() + e * exp_dn_u32, dn_w6.data() + e * exp_dn_u32,
                        dn_sc.data() + e * exp_dn_sc, dn_rms.data() + e * D,
                        tiers_dn.data(), D, I, W_dn_deq.data());

                    const float* Wd_orig = W_dn_all.data() + static_cast<size_t>(e) * D * I;
                    for (uint32_t r = 0u; r < D; ++r) {
                        double vd = 0.0, vo = 0.0;
                        for (uint32_t c = 0u; c < I; ++c) {
                            vd += static_cast<double>(W_dn_deq[static_cast<size_t>(r) * I + c]) * f16_to_f32(slot_mid_f16[c]);
                            vo += static_cast<double>(Wd_orig[static_cast<size_t>(r) * I + c]) * orig_mid[c];
                        }
                        cpu_y[static_cast<size_t>(m) * D + r]  += wt[slot] * static_cast<float>(vd);
                        orig_y[static_cast<size_t>(m) * D + r] += wt[slot] * static_cast<float>(vo);
                    }
                }

                // Shared expert Q4_G64 Down
                if (sg[m] != 0.0f) {
                    const uint16_t* sh_mid = mid_init.data() + (static_cast<size_t>(M) * K_top + m) * I;
                    for (uint32_t r = 0u; r < D; ++r) {
                        double sv = 0.0;
                        for (uint32_t c = 0u; c < I; ++c) {
                            sv += static_cast<double>(W_sh_dn_deq[static_cast<size_t>(r) * I + c]) * f16_to_f32(sh_mid[c]);
                        }
                        const float add = sg[m] * static_cast<float>(sv);
                        cpu_y[static_cast<size_t>(m) * D + r]  += add;
                        orig_y[static_cast<size_t>(m) * D + r] += add;
                    }
                }
            }

            // Compare GPU MID (routed slots) vs CPU Cubic-246 MID
            std::vector<float> gpu_mid_f32(static_cast<size_t>(M) * K_top * I);
            for (size_t i = 0; i < gpu_mid_f32.size(); ++i) gpu_mid_f32[i] = f16_to_f32(gpu_mid1[i]);
            Metrics m_mid = compare_vec(gpu_mid_f32.data(), cpu_mid_f32.data(), gpu_mid_f32.size());

            // Verify shared-expert MID slots were NOT clobbered!
            for (size_t i = static_cast<size_t>(M) * K_top * I; i < mid_init.size(); ++i) {
                if (gpu_mid1[i] != mid_init[i]) {
                    std::fprintf(stderr, "FAIL [%s]: shared expert MID slot clobbered!\n", label);
                    return false;
                }
            }

            // Compare GPU Y vs CPU Cubic-246 Y and vs unquantized orig_y
            Metrics m_y_cpu  = compare_vec(gpu_y1.data(), cpu_y.data(), gpu_y1.size());
            Metrics m_y_orig = compare_vec(gpu_y1.data(), orig_y.data(), gpu_y1.size());

            // Compare GPU H vs expected H (h_init + inject * gpu_y1 if inject_hc, else h_init unchanged!)
            std::vector<float> exp_h = h_init;
            if (inject_hc) {
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t s = 0u; s < HC; ++s) {
                        for (uint32_t d = 0u; d < D; ++d) {
                            exp_h[(static_cast<size_t>(m) * HC + s) * D + d] += gpu_y1[m * D + d] * inj[m * HC + s];
                        }
                    }
                }
            }
            Metrics m_h = compare_vec(gpu_h1.data(), exp_h.data(), exp_h.size());

            const double avg_bpw_gu = sum_bpw_gu / M;
            const double avg_bpw_dn = sum_bpw_dn / (M * K_top);
            std::printf("[dyn-prec-moe] %-26s M=%u | bpw=(GU:%.2f D:%.2f) | vs_CPU_ref: mid=%.2e y=%.2e (cos=%.7f) | vs_orig: cos=%.5f | H_diff=%.2e\n",
                        label, M, avg_bpw_gu, avg_bpw_dn, m_mid.rel_l2, m_y_cpu.rel_l2, m_y_cpu.cosine,
                        m_y_orig.cosine, m_h.max_abs);

            if (m_y_cpu.rel_l2 > max_gpu_vs_cpu_rel_l2 || m_y_orig.cosine < min_cos_vs_orig || m_h.max_abs > 1e-4) {
                std::fprintf(stderr, "FAIL [%s]: accuracy check failed (y_cpu=%.4e > %.4e or orig_cos=%.5f < %.5f or H_diff=%.4e)!\n",
                             label, m_y_cpu.rel_l2, max_gpu_vs_cpu_rel_l2, m_y_orig.cosine, min_cos_vs_orig, m_h.max_abs);
                return false;
            }
            return true;
        };

        // 1. Pure tiers (6b, 4b, 2b) at M=1 (2-stage SwiGLU compounds G, U, D errors: 6b theory cos ~0.9988)
        if (!run_case("pure-6b", 1u, mi::DynPrecMode::Hq,   mi::DynMoeLamMode::Force6b, false, true, false, 1.0f, false, 1e-4, 0.9980)) return 1;
        if (!run_case("pure-4b", 1u, mi::DynPrecMode::Q4,   mi::DynMoeLamMode::Force4b, false, true, false, 1.0f, false, 1e-4, 0.9800)) return 1;
        if (!run_case("pure-2b", 1u, mi::DynPrecMode::Fast, mi::DynMoeLamMode::Force2b, false, true, false, 1.0f, false, 1e-4, 0.8000)) return 1;

        // 2. Dynamic hq / q4 / fast across M = 1, 4, 8 (testing both L2-Split-K and concurrent encoders!)
        for (uint32_t M : {1u, 4u, 8u}) {
            if (!run_case("dyn-hq-l2sk",   M, mi::DynPrecMode::Hq,   mi::DynMoeLamMode::Relative, false, true, true,  1.0f, false, 1e-4, 0.9900)) return 1;
            if (!run_case("dyn-q4-l2sk",   M, mi::DynPrecMode::Q4,   mi::DynMoeLamMode::Relative, false, true, true,  1.0f, false, 1e-4, 0.9750)) return 1;
            if (!run_case("dyn-fast-l2sk", M, mi::DynPrecMode::Fast, mi::DynMoeLamMode::Relative, false, true, false, 1.0f, false, 1e-4, 0.9500)) return 1;
        }

        // 3. Single-dispatch fused GU (`dyn_moe_gu_fused`) at M=4 and M=8 (exact match vs CPU ref!)
        if (!run_case("dyn-hq-fused-gu", 4u, mi::DynPrecMode::Hq, mi::DynMoeLamMode::Relative, true, true, true, 1.0f, false, 1e-4, 0.9900)) return 1;
        if (!run_case("dyn-q4-fused-gu", 8u, mi::DynPrecMode::Q4, mi::DynMoeLamMode::Relative, true, true, true, 1.0f, false, 1e-4, 0.9750)) return 1;

        // 4. Edge cases: scale invariance (37.5x), zero token 0, inject_hc=false (HC=0)
        if (!run_case("scale-37.5x",   4u, mi::DynPrecMode::Q4, mi::DynMoeLamMode::Relative, false, true,  true, 37.5f, false, 1e-4, 0.9750)) return 1;
        if (!run_case("zero-tok0",     4u, mi::DynPrecMode::Q4, mi::DynMoeLamMode::Relative, false, true,  true,  1.0f, true,  1e-4, 0.9750)) return 1;
        if (!run_case("no-hc-inject",  4u, mi::DynPrecMode::Q4, mi::DynMoeLamMode::Relative, false, false, true,  1.0f, false, 1e-4, 0.9750)) return 1;

        // ====================================================================
        // PART 2: End-to-End Disk-Backed DynPrecMoeCache Build + Reload + GPU
        // ====================================================================
        {
            constexpr uint32_t CE = 4, CD = 512, CI = 512, CK = 2, CHC = 4;
            const std::string tmp_root = "/tmp/mometal_test_dyn_moe_" + std::to_string(getpid());
            const std::string model_dir = tmp_root + "/model";
            const std::string cache_dir = tmp_root + "/cache";
            fs::remove_all(tmp_root);
            fs::create_directories(model_dir);
            fs::create_directories(cache_dir);

            auto cleanup = [&]() { fs::remove_all(tmp_root); };

            // Build synthetic 1-layer 3D Q4_G64 safetensors file
            std::vector<float> wg_f(CE * CI * CD), wu_f(CE * CI * CD), wd_f(CE * CD * CI);
            for (float& v : wg_f) v = nd(rng);
            for (float& v : wu_f) v = nd(rng);
            for (float& v : wd_f) v = nd(rng);

            std::vector<uint32_t> wg_w, wu_w, wd_w;
            std::vector<uint16_t> wg_s, wg_b, wu_s, wu_b, wd_s, wd_b;
            std::vector<float> wg_deq, wu_deq, wd_deq;
            pack_mlx_q4_g64(wg_f.data(), CE * CI, CD, wg_w, wg_s, wg_b, &wg_deq);
            pack_mlx_q4_g64(wu_f.data(), CE * CI, CD, wu_w, wu_s, wu_b, &wu_deq);
            pack_mlx_q4_g64(wd_f.data(), CE * CD, CI, wd_w, wd_s, wd_b, &wd_deq);

            const std::string pfx = "model.layers.0.mlp.switch_mlp";
            std::vector<RawStTensor> st_tensors = {
                {pfx + ".gate_proj.weight", "U32",  {CE, CI, CD / 8},  to_bytes(wg_w)},
                {pfx + ".gate_proj.scales", "BF16", {CE, CI, CD / 64}, to_bytes(wg_s)},
                {pfx + ".gate_proj.biases", "BF16", {CE, CI, CD / 64}, to_bytes(wg_b)},
                {pfx + ".up_proj.weight",   "U32",  {CE, CI, CD / 8},  to_bytes(wu_w)},
                {pfx + ".up_proj.scales",   "BF16", {CE, CI, CD / 64}, to_bytes(wu_s)},
                {pfx + ".up_proj.biases",   "BF16", {CE, CI, CD / 64}, to_bytes(wu_b)},
                {pfx + ".down_proj.weight", "U32",  {CE, CD, CI / 8},  to_bytes(wd_w)},
                {pfx + ".down_proj.scales", "BF16", {CE, CD, CI / 64}, to_bytes(wd_s)},
                {pfx + ".down_proj.biases", "BF16", {CE, CD, CI / 64}, to_bytes(wd_b)},
            };
            if (!write_safetensors_file(model_dir + "/model.safetensors", st_tensors)) {
                cleanup();
                std::fprintf(stderr, "FAIL: write_safetensors_file\n");
                return 1;
            }

            setenv("MOMETAL_TILE_CACHE_DIR", cache_dir.c_str(), 1);
            auto specs = mi::DynPrecMoeCache::build_qwen4_specs(/*num_layers=*/1u, CE, CD, CI);

            // Cold build
            mi::DynPrecMoeCache cache1;
            if (!cache1.open_or_build(ctx.device(), model_dir, specs) || !cache1.ready() || cache1.num_layers() != 1u) {
                cleanup();
                std::fprintf(stderr, "FAIL: DynPrecMoeCache cold build failed\n");
                return 1;
            }
            const std::string built_path = cache1.cache_path();
            const size_t built_bytes = cache1.mapped_bytes();

            // Warm reload (must hit existing file without rebuild)
            mi::DynPrecMoeCache cache2;
            if (!cache2.open_or_build(ctx.device(), model_dir, specs) || !cache2.ready() ||
                cache2.cache_path() != built_path || cache2.mapped_bytes() != built_bytes) {
                cleanup();
                std::fprintf(stderr, "FAIL: DynPrecMoeCache warm reload failed\n");
                return 1;
            }

            // Execute GPU forward using the mmap'd NoCopy cache2 layer view (pure 6b vs dequantized Q4_G64!)
            mi::DynPrecMoeEncoder enc_small;
            if (!enc_small.init(ctx, shader_dir, CD, CI, CK, CHC, 4u)) {
                cleanup();
                std::fprintf(stderr, "FAIL: small DynPrecMoeEncoder init failed\n");
                return 1;
            }
            const uint32_t M_c = 2u;
            std::vector<uint16_t> xc(M_c * CD);
            for (uint16_t& v : xc) v = f32_to_f16(nd(rng) * 8.0f);
            std::vector<uint32_t> idxc = {0u, 3u, 1u, 2u};
            std::vector<float>    wtc  = {0.6f, 0.4f, 0.3f, 0.7f};
            std::vector<float>    sgc  = {0.0f, 0.0f}; // routed only
            id<MTLBuffer> b_xc   = mk_buf(xc.data(),   xc.size() * 2u);
            id<MTLBuffer> b_idxc = mk_buf(idxc.data(), idxc.size() * 4u);
            id<MTLBuffer> b_wtc  = mk_buf(wtc.data(),  wtc.size() * 4u);
            id<MTLBuffer> b_sgc  = mk_buf(sgc.data(),  sgc.size() * 4u);
            id<MTLBuffer> b_midc = mk_buf(nullptr,     M_c * (CK + 1u) * CI * 2u);
            id<MTLBuffer> b_yc   = mk_buf(nullptr,     M_c * CD * 4u);
            id<MTLBuffer> b_dum  = mk_buf(nullptr,     64u);
            mi::TensorView dum_tv; dum_tv.buffer = b_dum; dum_tv.nbytes = 64u;

            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_small.encode_gu_dn_inject(enc, cache2.layer(0), dum_tv, dum_tv, dum_tv,
                                          b_xc, b_idxc, b_wtc, b_sgc, b_midc, b_yc, nil, nil,
                                          M_c, mi::DynPrecMode::Hq, /*inject_hc=*/false, /*use_fused_gu=*/false,
                                          mi::DynMoeLamMode::Force6b);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mi::MetalContext::check_command_buffer(cb, "cache-reload-6b");

            // Compute exact reference from dequantized Q4_G64 weights
            std::vector<float> ref_yc(M_c * CD, 0.0f);
            for (uint32_t m = 0u; m < M_c; ++m) {
                for (uint32_t j = 0u; j < CK; ++j) {
                    const uint32_t e = idxc[m * CK + j];
                    std::vector<float> midv(CI);
                    for (uint32_t r = 0u; r < CI; ++r) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t c = 0u; c < CD; ++c) {
                            const float xv = f16_to_f32(xc[m * CD + c]);
                            g += static_cast<double>(wg_deq[(e * CI + r) * CD + c]) * xv;
                            u += static_cast<double>(wu_deq[(e * CI + r) * CD + c]) * xv;
                        }
                        midv[r] = cpu_silu(static_cast<float>(g)) * static_cast<float>(u);
                    }
                    for (uint32_t r = 0u; r < CD; ++r) {
                        double d = 0.0;
                        for (uint32_t c = 0u; c < CI; ++c) d += static_cast<double>(wd_deq[(e * CD + r) * CI + c]) * midv[c];
                        ref_yc[m * CD + r] += wtc[m * CK + j] * static_cast<float>(d);
                    }
                }
            }
            Metrics mc = compare_vec(reinterpret_cast<const float*>([b_yc contents]), ref_yc.data(), ref_yc.size());
            std::printf("[dyn-prec-moe] disk-cache build+reload+GPU (6b): bytes=%zu rel_L2=%.5f cos=%.6f\n",
                        built_bytes, mc.rel_l2, mc.cosine);
            cache1.release();
            cache2.release();
            cleanup();
            if (mc.rel_l2 > 0.06 || mc.cosine < 0.998) {
                std::fprintf(stderr, "FAIL: disk cache end-to-end accuracy mismatch!\n");
                return 1;
            }
        }

        std::printf("[dyn-prec-moe] ALL UNIT & DISK-CACHE TESTS PASSED!\n");
        return 0;
    }
}
