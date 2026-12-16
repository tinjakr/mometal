// Synthetic GPU parity test for CohereAsrV2 (cohere_asr.mm + cohere_asr.metal):
// Generates deterministic MLX Q8_G64 and HF BF16 tiny CohereAsrV2 checkpoints,
// runs an independent pure-CPU FP32/FP64 reference implementation of the entire
// pipeline (AudioFrontend -> Subsampler -> Conformer Encoder -> Cross-Attn Decoder),
// and verifies 100% exact token-for-token & string parity on Metal GPU!

#import <Foundation/Foundation.h>

#include "cohere_asr.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "stt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

namespace {

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

static float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static float rand_sym(uint64_t& rng, float scale) {
    const double u = static_cast<double>(splitmix64(rng) & 0xFFFFFFull) / static_cast<double>(0xFFFFFFull);
    return static_cast<float>((u * 2.0 - 1.0) * scale);
}

struct TinyAsrCfg {
    static constexpr int H_ENC = 128;
    static constexpr int I_ENC = 256;
    static constexpr int L_ENC = 2;
    static constexpr int HEADS_ENC = 4;
    static constexpr int D_ENC = 32;
    static constexpr int CONV_K = 9;
    static constexpr int SUB_C = 16;
    static constexpr int F_MEL = 128;
    static constexpr int SUB_FLAT = SUB_C * (F_MEL / 8); // 256

    static constexpr int H_DEC = 128;
    static constexpr int I_DEC = 256;
    static constexpr int L_DEC = 2;
    static constexpr int HEADS_DEC = 4;
    static constexpr int KV_HEADS_DEC = 2;
    static constexpr int D_DEC = 32;
    static constexpr int VOCAB = 64;
    static constexpr int EOS_ID = 3;
    static constexpr int START_ID = 20;
    static constexpr float RMS_EPS = 2.44140625e-10f;
    static constexpr float ROPE_THETA = 10000.0f;
};

struct CpuLinear {
    int N = 0;
    int K = 0;
    std::vector<float> W; // [N, K] dequantized exact values
    std::vector<float> bias; // empty or [N]
};

struct CpuConv2d {
    std::vector<float> W;
    std::vector<float> B;
};

struct CpuEncLayer {
    std::vector<float> norm_ff1, norm_sa, norm_conv, norm_ff2;
    CpuLinear ff1_g, ff1_u, ff1_d;
    CpuLinear q, k, v, o;
    std::vector<float> qn, kn;
    CpuLinear pw1, pw2;
    std::vector<float> dw_w, dw_b, bn_w, bn_b, bn_m, bn_v;
    CpuLinear ff2_g, ff2_u, ff2_d;
};

struct CpuDecLayer {
    std::vector<float> in_ln, pa_ln, fin_ln;
    CpuLinear sq, sk, sv, so;
    std::vector<float> sqn, skn;
    CpuLinear cq, ck, cv, co;
    std::vector<float> cqn, ckn;
    CpuLinear mg, mu, md;
};

struct CpuAsrModel {
    CpuConv2d sub0, sub2, sub3, sub5, sub6;
    CpuLinear sub_lin;
    std::vector<CpuEncLayer> enc;
    std::vector<float> enc_out_norm;

    CpuLinear embed;
    CpuLinear proj;
    std::vector<CpuDecLayer> dec;
    std::vector<float> dec_norm;
};

class SafetensorsBuilder {
public:
    void add_raw(const std::string& name, const std::string& dtype,
                 const std::vector<int64_t>& shape, const void* ptr, size_t nbytes) {
        // Align each tensor to 16 bytes
        while (blob_.size() % 16u != 0u) blob_.push_back(0u);
        const size_t start = blob_.size();
        const uint8_t* bp = static_cast<const uint8_t*>(ptr);
        blob_.insert(blob_.end(), bp, bp + nbytes);
        entries_.push_back(Entry{name, dtype, shape, start, start + nbytes});
    }

    std::vector<float> add_bf16_vec(const std::string& name, const std::vector<int64_t>& shape,
                                    const std::vector<float>& src) {
        std::vector<uint16_t> b(src.size());
        std::vector<float> exact(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            b[i] = f32_to_bf16(src[i]);
            exact[i] = bf16_to_f32_host(b[i]);
        }
        add_raw(name, "BF16", shape, b.data(), b.size() * sizeof(uint16_t));
        return exact;
    }

    CpuLinear add_linear(const std::string& prefix, int N, int K, bool with_bias, bool use_q8,
                         uint64_t& rng, float scale, bool distinct_rows = false) {
        CpuLinear out;
        out.N = N;
        out.K = K;
        out.W.resize(static_cast<size_t>(N) * static_cast<size_t>(K));

        if (use_q8) {
            constexpr int GS = 64;
            const int ng = K / GS;
            std::vector<uint32_t> w_u32(static_cast<size_t>(N) * static_cast<size_t>(K / 4), 0u);
            std::vector<uint16_t> s_bf16(static_cast<size_t>(N) * static_cast<size_t>(ng));
            std::vector<uint16_t> b_bf16(static_cast<size_t>(N) * static_cast<size_t>(ng));
            uint8_t* w_u8 = reinterpret_cast<uint8_t*>(w_u32.data());
            for (int n = 0; n < N; ++n) {
                const float row_amp = distinct_rows ? (0.4f + 0.03f * static_cast<float>(n)) : 1.0f;
                for (int g = 0; g < ng; ++g) {
                    const float sc_raw = (0.0005f + std::fabs(rand_sym(rng, scale / 128.0f))) * row_amp;
                    const float bi_raw = -128.0f * sc_raw + rand_sym(rng, scale * 0.05f);
                    const uint16_t s16 = f32_to_bf16(sc_raw);
                    const uint16_t b16 = f32_to_bf16(bi_raw);
                    s_bf16[static_cast<size_t>(n * ng + g)] = s16;
                    b_bf16[static_cast<size_t>(n * ng + g)] = b16;
                    const float sc = bf16_to_f32_host(s16);
                    const float bi = bf16_to_f32_host(b16);
                    for (int k = 0; k < GS; ++k) {
                        const uint8_t q = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
                        const size_t idx = static_cast<size_t>(n * K + g * GS + k);
                        w_u8[idx] = q;
                        out.W[idx] = static_cast<float>(q) * sc + bi;
                    }
                }
            }
            add_raw(prefix + ".weight", "U32", {N, K / 4}, w_u32.data(), w_u32.size() * 4u);
            add_raw(prefix + ".scales", "BF16", {N, ng}, s_bf16.data(), s_bf16.size() * 2u);
            add_raw(prefix + ".biases", "BF16", {N, ng}, b_bf16.data(), b_bf16.size() * 2u);
        } else {
            std::vector<float> tmp(static_cast<size_t>(N) * static_cast<size_t>(K));
            for (int n = 0; n < N; ++n) {
                const float row_amp = distinct_rows ? (0.4f + 0.03f * static_cast<float>(n)) : 1.0f;
                for (int k = 0; k < K; ++k) {
                    tmp[static_cast<size_t>(n * K + k)] = rand_sym(rng, scale * row_amp);
                }
            }
            out.W = add_bf16_vec(prefix + ".weight", {N, K}, tmp);
        }

        if (with_bias) {
            std::vector<float> bv(static_cast<size_t>(N));
            for (int n = 0; n < N; ++n) bv[static_cast<size_t>(n)] = rand_sym(rng, 0.02f);
            out.bias = add_bf16_vec(prefix + ".bias", {N}, bv);
        }
        return out;
    }

    void write(const fs::path& path) const {
        Json::Object hdr;
        for (const auto& e : entries_) {
            Json::Object t;
            t["dtype"] = e.dtype;
            Json::Array sh;
            for (int64_t d : e.shape) sh.push_back(Json(d));
            t["shape"] = std::move(sh);
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(e.start)));
            offs.push_back(Json(static_cast<int64_t>(e.end)));
            t["data_offsets"] = std::move(offs);
            hdr[e.name] = std::move(t);
        }
        std::string hdr_s = Json(std::move(hdr)).dump();
        while ((8u + hdr_s.size()) % 16u != 0u) hdr_s.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hdr_s.size());

        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr_s.data(), static_cast<std::streamsize>(hdr_s.size()));
        ofs.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
    }

private:
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        size_t start = 0;
        size_t end = 0;
    };
    std::vector<Entry> entries_;
    std::vector<uint8_t> blob_;
};

// Pure-CPU exact reference forward pass
std::vector<float> cpu_extract_mel(const std::vector<float>& pcm, int& out_T0, int& out_len0) {
    constexpr int n_fft = 512, half_fft = 256, n_bins = 257, win_len = 400, hop = 160, n_mels = 128;
    constexpr double kPi = 3.14159265358979323846;

    std::vector<double> win(n_fft, 0.0);
    for (int i = 0; i < win_len; ++i) {
        win[56 + i] = 0.5 * (1.0 - std::cos(2.0 * kPi * i / (win_len - 1)));
    }

    auto hz_to_mel = [](double hz) {
        constexpr double f_sp = 200.0 / 3.0;
        const double logstep = std::log(6.4) / 27.0;
        return (hz >= 1000.0) ? (15.0 + std::log(hz / 1000.0) / logstep) : (hz / f_sp);
    };
    auto mel_to_hz = [](double m) {
        constexpr double f_sp = 200.0 / 3.0;
        const double logstep = std::log(6.4) / 27.0;
        return (m >= 15.0) ? (1000.0 * std::exp(logstep * (m - 15.0))) : (f_sp * m);
    };
    std::vector<double> f_pts(n_mels + 2);
    const double m_min = hz_to_mel(0.0), m_max = hz_to_mel(8000.0);
    for (int i = 0; i < n_mels + 2; ++i) {
        f_pts[static_cast<size_t>(i)] = mel_to_hz(m_min + (m_max - m_min) * i / (n_mels + 1));
    }
    std::vector<double> fb(n_mels * n_bins, 0.0);
    for (int m = 0; m < n_mels; ++m) {
        const double enorm = 2.0 / (f_pts[static_cast<size_t>(m + 2)] - f_pts[static_cast<size_t>(m)]);
        for (int k = 0; k < n_bins; ++k) {
            const double fk = 8000.0 * k / (n_bins - 1);
            const double lo = (fk - f_pts[static_cast<size_t>(m)]) / (f_pts[static_cast<size_t>(m + 1)] - f_pts[static_cast<size_t>(m)]);
            const double hi = (f_pts[static_cast<size_t>(m + 2)] - fk) / (f_pts[static_cast<size_t>(m + 2)] - f_pts[static_cast<size_t>(m + 1)]);
            fb[static_cast<size_t>(m * n_bins + k)] = std::max(0.0, std::min(lo, hi)) * enorm;
        }
    }

    const size_t L = pcm.size();
    std::vector<double> padded(L + n_fft, 0.0);
    std::mt19937_64 rng(static_cast<uint64_t>(L));
    std::normal_distribution<float> dist(0.0f, 1e-5f);
    for (size_t i = 0; i < L; ++i) padded[half_fft + i] = static_cast<double>(pcm[i] + dist(rng));
    for (size_t i = L - 1; i >= 1; --i) padded[half_fft + i] -= 0.97 * padded[half_fft + i - 1];

    out_T0 = static_cast<int>(1u + L / hop);
    out_len0 = std::min(static_cast<int>(L / hop), out_T0);

    // Direct exact DFT for ground truth (zero FFT scaling assumptions!)
    std::vector<double> mel(static_cast<size_t>(out_T0 * n_mels), 0.0);
    std::vector<double> pwr(n_bins);
    for (int t = 0; t < out_T0; ++t) {
        double wframe[n_fft];
        for (int n = 0; n < n_fft; ++n) wframe[n] = padded[static_cast<size_t>(t * hop + n)] * win[static_cast<size_t>(n)];
        for (int k = 0; k < n_bins; ++k) {
            double re = 0.0, im = 0.0;
            const double w0 = -2.0 * kPi * k / n_fft;
            for (int n = 0; n < n_fft; ++n) {
                re += wframe[n] * std::cos(w0 * n);
                im += wframe[n] * std::sin(w0 * n);
            }
            pwr[static_cast<size_t>(k)] = re * re + im * im;
        }
        for (int m = 0; m < n_mels; ++m) {
            double acc = 0.0;
            for (int k = 0; k < n_bins; ++k) acc += pwr[static_cast<size_t>(k)] * fb[static_cast<size_t>(m * n_bins + k)];
            mel[static_cast<size_t>(t * n_mels + m)] = std::log(acc + std::ldexp(1.0, -24));
        }
    }

    std::vector<float> out(static_cast<size_t>(out_T0 * n_mels), 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        double mean = 0.0;
        for (int t = 0; t < out_len0; ++t) mean += mel[static_cast<size_t>(t * n_mels + m)];
        mean /= out_len0;
        double var = 0.0;
        for (int t = 0; t < out_len0; ++t) {
            const double d = mel[static_cast<size_t>(t * n_mels + m)] - mean;
            var += d * d;
        }
        var /= std::max(1, out_len0 - 1);
        const double inv_std = 1.0 / (std::sqrt(var) + 1e-5);
        for (int t = 0; t < out_len0; ++t) {
            out[static_cast<size_t>(t * n_mels + m)] = static_cast<float>((mel[static_cast<size_t>(t * n_mels + m)] - mean) * inv_std);
        }
    }
    return out;
}

inline float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }

std::vector<float> cpu_linear(const std::vector<float>& X, int M, const CpuLinear& L) {
    std::vector<float> Y(static_cast<size_t>(M * L.N), 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < L.N; ++n) {
            double acc = L.bias.empty() ? 0.0 : static_cast<double>(L.bias[static_cast<size_t>(n)]);
            for (int k = 0; k < L.K; ++k) {
                acc += static_cast<double>(X[static_cast<size_t>(m * L.K + k)]) *
                       static_cast<double>(L.W[static_cast<size_t>(n * L.K + k)]);
            }
            Y[static_cast<size_t>(m * L.N + n)] = static_cast<float>(acc);
        }
    }
    return Y;
}

std::vector<float> cpu_rmsnorm(const std::vector<float>& X, int T, int D, const std::vector<float>& W, float eps) {
    std::vector<float> Y(X.size(), 0.0f);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            const double v = X[static_cast<size_t>(t * D + d)];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) {
            Y[static_cast<size_t>(t * D + d)] = static_cast<float>(X[static_cast<size_t>(t * D + d)] * inv * W[static_cast<size_t>(d)]);
        }
    }
    return Y;
}

void cpu_qknorm_rope(std::vector<float>& X, int T, int H, int D, const std::vector<float>& W,
                     bool rope, int pos_off, float eps, float theta) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float* p = &X[static_cast<size_t>((t * H + h) * D)];
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += static_cast<double>(p[d]) * p[d];
            const double inv = 1.0 / std::sqrt(ss / D + eps);
            for (int d = 0; d < D; ++d) p[d] = static_cast<float>(p[d] * inv * W[static_cast<size_t>(d)]);
            if (rope) {
                const int hd = D / 2;
                const double pos = static_cast<double>(t + pos_off);
                for (int i = 0; i < hd; ++i) {
                    const double freq = std::pow(static_cast<double>(theta), -2.0 * i / D);
                    const double ang = pos * freq;
                    const double ca = std::cos(ang), sa = std::sin(ang);
                    const double x0 = p[i], x1 = p[i + hd];
                    p[i] = static_cast<float>(x0 * ca - x1 * sa);
                    p[i + hd] = static_cast<float>(x1 * ca + x0 * sa);
                }
            }
        }
    }
}

std::vector<float> cpu_sdpa(const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V,
                            int Tq, int vq, int vk, int Hq, int Hkv, int D, bool causal, int pos_off) {
    std::vector<float> O(static_cast<size_t>(Tq * Hq * D), 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const int grp = Hq / Hkv;
    for (int tq = 0; tq < vq; ++tq) {
        const int kend = causal ? std::min(vk, pos_off + tq + 1) : vk;
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / grp;
            std::vector<double> scores(static_cast<size_t>(kend));
            double mx = -1e300;
            for (int tk = 0; tk < kend; ++tk) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(Q[static_cast<size_t>((tq * Hq + hq) * D + d)]) *
                           static_cast<double>(K[static_cast<size_t>((tk * Hkv + hkv) * D + d)]);
                }
                scores[static_cast<size_t>(tk)] = dot * scale;
                mx = std::max(mx, scores[static_cast<size_t>(tk)]);
            }
            double sum = 0.0;
            for (int tk = 0; tk < kend; ++tk) {
                scores[static_cast<size_t>(tk)] = std::exp(scores[static_cast<size_t>(tk)] - mx);
                sum += scores[static_cast<size_t>(tk)];
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int tk = 0; tk < kend; ++tk) {
                    acc += (scores[static_cast<size_t>(tk)] / sum) *
                           static_cast<double>(V[static_cast<size_t>((tk * Hkv + hkv) * D + d)]);
                }
                O[static_cast<size_t>((tq * Hq + hq) * D + d)] = static_cast<float>(acc);
            }
        }
    }
    return O;
}

std::vector<int> cpu_run_full(const CpuAsrModel& M, const std::vector<float>& pcm,
                              const std::vector<int>& prompt, int max_tok) {
    int T0 = 0, len0 = 0;
    std::vector<float> mel = cpu_extract_mel(pcm, T0, len0);

    auto conv2d_s2 = [](const std::vector<float>& X, int Ti, int Fi, int Ci, int Co,
                        int valid_o, bool dw, bool silu, const CpuConv2d& cw, int& To, int& Fo) {
        To = (Ti - 1) / 2 + 1;
        Fo = (Fi - 1) / 2 + 1;
        std::vector<float> Y(static_cast<size_t>(To * Fo * Co), 0.0f);
        for (int t = 0; t < valid_o; ++t) {
            for (int f = 0; f < Fo; ++f) {
                for (int c = 0; c < Co; ++c) {
                    double acc = cw.B[static_cast<size_t>(c)];
                    const int cin = dw ? c : 0;
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ti = t * 2 + kh - 1;
                        if (ti < 0 || ti >= Ti) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            const int fi = f * 2 + kw - 1;
                            if (fi < 0 || fi >= Fi) continue;
                            acc += static_cast<double>(X[static_cast<size_t>((ti * Fi + fi) * Ci + cin)]) *
                                   static_cast<double>(cw.W[static_cast<size_t>(c * 9 + kh * 3 + kw)]);
                        }
                    }
                    Y[static_cast<size_t>((t * Fo + f) * Co + c)] = silu ? silu_cpu(static_cast<float>(acc)) : static_cast<float>(acc);
                }
            }
        }
        return Y;
    };
    auto conv2d_pw1 = [](const std::vector<float>& X, int /*T*/, int F, int C, int valid_l, const CpuConv2d& cw) {
        std::vector<float> Y(X.size(), 0.0f);
        for (int t = 0; t < valid_l; ++t) {
            for (int f = 0; f < F; ++f) {
                for (int co = 0; co < C; ++co) {
                    double acc = cw.B[static_cast<size_t>(co)];
                    for (int ci = 0; ci < C; ++ci) {
                        acc += static_cast<double>(X[static_cast<size_t>((t * F + f) * C + ci)]) *
                               static_cast<double>(cw.W[static_cast<size_t>(co * C + ci)]);
                    }
                    Y[static_cast<size_t>((t * F + f) * C + co)] = silu_cpu(static_cast<float>(acc));
                }
            }
        }
        return Y;
    };

    int T1, F1, T2, F2, T3, F3;
    const int len1 = (len0 - 1) / 2 + 1;
    const int len2 = (len1 - 1) / 2 + 1;
    const int len3 = (len2 - 1) / 2 + 1;

    auto s1 = conv2d_s2(mel, T0, 128, 1, TinyAsrCfg::SUB_C, len1, false, true, M.sub0, T1, F1);
    auto s2 = conv2d_s2(s1, T1, F1, TinyAsrCfg::SUB_C, TinyAsrCfg::SUB_C, len2, true, false, M.sub2, T2, F2);
    auto s3 = conv2d_pw1(s2, T2, F2, TinyAsrCfg::SUB_C, len2, M.sub3);
    auto s4 = conv2d_s2(s3, T2, F2, TinyAsrCfg::SUB_C, TinyAsrCfg::SUB_C, len3, true, false, M.sub5, T3, F3);
    auto s5 = conv2d_pw1(s4, T3, F3, TinyAsrCfg::SUB_C, len3, M.sub6);

    // Flatten channel-major [T3, F3, C] -> [T3, C, F3]
    std::vector<float> flat(static_cast<size_t>(T3 * TinyAsrCfg::SUB_FLAT), 0.0f);
    for (int t = 0; t < T3; ++t) {
        for (int c = 0; c < TinyAsrCfg::SUB_C; ++c) {
            for (int f = 0; f < F3; ++f) {
                flat[static_cast<size_t>(t * TinyAsrCfg::SUB_FLAT + c * F3 + f)] =
                    s5[static_cast<size_t>((t * F3 + f) * TinyAsrCfg::SUB_C + c)];
            }
        }
    }

    auto x = cpu_linear(flat, T3, M.sub_lin);
    const int H = TinyAsrCfg::H_ENC;
    for (const auto& L : M.enc) {
        // FFN1
        auto n1 = cpu_rmsnorm(x, T3, H, L.norm_ff1, TinyAsrCfg::RMS_EPS);
        auto g1 = cpu_linear(n1, T3, L.ff1_g);
        auto u1 = cpu_linear(n1, T3, L.ff1_u);
        for (size_t i = 0; i < g1.size(); ++i) g1[i] = silu_cpu(g1[i]) * u1[i];
        auto d1 = cpu_linear(g1, T3, L.ff1_d);
        for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * d1[i];

        // Self-attn
        auto ns = cpu_rmsnorm(x, T3, H, L.norm_sa, TinyAsrCfg::RMS_EPS);
        auto q = cpu_linear(ns, T3, L.q);
        auto k = cpu_linear(ns, T3, L.k);
        auto v = cpu_linear(ns, T3, L.v);
        cpu_qknorm_rope(q, T3, TinyAsrCfg::HEADS_ENC, TinyAsrCfg::D_ENC, L.qn, true, 0, TinyAsrCfg::RMS_EPS, TinyAsrCfg::ROPE_THETA);
        cpu_qknorm_rope(k, T3, TinyAsrCfg::HEADS_ENC, TinyAsrCfg::D_ENC, L.kn, true, 0, TinyAsrCfg::RMS_EPS, TinyAsrCfg::ROPE_THETA);
        auto ao = cpu_sdpa(q, k, v, T3, len3, len3, TinyAsrCfg::HEADS_ENC, TinyAsrCfg::HEADS_ENC, TinyAsrCfg::D_ENC, false, 0);
        auto op = cpu_linear(ao, T3, L.o);
        for (size_t i = 0; i < x.size(); ++i) x[i] += op[i];

        // Conv
        auto nc = cpu_rmsnorm(x, T3, H, L.norm_conv, TinyAsrCfg::RMS_EPS);
        auto pw1 = cpu_linear(nc, T3, L.pw1);
        std::vector<float> glu(static_cast<size_t>(T3 * H), 0.0f);
        for (int t = 0; t < len3; ++t) {
            for (int h = 0; h < H; ++h) {
                const float a = pw1[static_cast<size_t>(t * 2 * H + h)];
                const float b = pw1[static_cast<size_t>(t * 2 * H + H + h)];
                glu[static_cast<size_t>(t * H + h)] = a / (1.0f + std::exp(-b));
            }
        }
        std::vector<float> dw(static_cast<size_t>(T3 * H), 0.0f);
        for (int t = 0; t < T3; ++t) {
            for (int h = 0; h < H; ++h) {
                double acc = L.dw_b[static_cast<size_t>(h)];
                for (int kk = 0; kk < TinyAsrCfg::CONV_K; ++kk) {
                    const int ti = t + kk - 4;
                    if (ti < 0 || ti >= T3) continue;
                    acc += static_cast<double>(glu[static_cast<size_t>(ti * H + h)]) *
                           static_cast<double>(L.dw_w[static_cast<size_t>(h * TinyAsrCfg::CONV_K + kk)]);
                }
                const double sc = L.bn_w[static_cast<size_t>(h)] / std::sqrt(L.bn_v[static_cast<size_t>(h)] + 1e-5);
                const double bn = (acc - L.bn_m[static_cast<size_t>(h)]) * sc + L.bn_b[static_cast<size_t>(h)];
                dw[static_cast<size_t>(t * H + h)] = silu_cpu(static_cast<float>(bn));
            }
        }
        auto pw2 = cpu_linear(dw, T3, L.pw2);
        for (size_t i = 0; i < x.size(); ++i) x[i] += pw2[i];

        // FFN2
        auto n2 = cpu_rmsnorm(x, T3, H, L.norm_ff2, TinyAsrCfg::RMS_EPS);
        auto g2 = cpu_linear(n2, T3, L.ff2_g);
        auto u2 = cpu_linear(n2, T3, L.ff2_u);
        for (size_t i = 0; i < g2.size(); ++i) g2[i] = silu_cpu(g2[i]) * u2[i];
        auto d2 = cpu_linear(g2, T3, L.ff2_d);
        for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * d2[i];
    }

    auto enc_out = cpu_rmsnorm(x, T3, H, M.enc_out_norm, TinyAsrCfg::RMS_EPS);
    auto mem = cpu_linear(enc_out, T3, M.proj);

    // Precompute cross-KV
    std::vector<std::vector<float>> ck(M.dec.size()), cv(M.dec.size());
    std::vector<std::vector<float>> sk(M.dec.size()), sv(M.dec.size());
    for (size_t l = 0; l < M.dec.size(); ++l) {
        ck[l] = cpu_linear(mem, T3, M.dec[l].ck);
        cpu_qknorm_rope(ck[l], T3, TinyAsrCfg::HEADS_DEC, TinyAsrCfg::D_DEC, M.dec[l].ckn, false, 0, TinyAsrCfg::RMS_EPS, TinyAsrCfg::ROPE_THETA);
        cv[l] = cpu_linear(mem, T3, M.dec[l].cv);
    }

    auto decode_step = [&](const std::vector<int>& ids, int pos_off) -> int {
        const int Tq = static_cast<int>(ids.size());
        std::vector<float> dx(static_cast<size_t>(Tq * TinyAsrCfg::H_DEC));
        for (int t = 0; t < Tq; ++t) {
            std::memcpy(&dx[static_cast<size_t>(t * TinyAsrCfg::H_DEC)],
                        &M.embed.W[static_cast<size_t>(ids[static_cast<size_t>(t)] * TinyAsrCfg::H_DEC)],
                        TinyAsrCfg::H_DEC * sizeof(float));
        }
        for (size_t l = 0; l < M.dec.size(); ++l) {
            const auto& L = M.dec[l];
            auto n1 = cpu_rmsnorm(dx, Tq, TinyAsrCfg::H_DEC, L.in_ln, TinyAsrCfg::RMS_EPS);
            auto q = cpu_linear(n1, Tq, L.sq);
            auto k = cpu_linear(n1, Tq, L.sk);
            auto v = cpu_linear(n1, Tq, L.sv);
            cpu_qknorm_rope(q, Tq, TinyAsrCfg::HEADS_DEC, TinyAsrCfg::D_DEC, L.sqn, true, pos_off, TinyAsrCfg::RMS_EPS, TinyAsrCfg::ROPE_THETA);
            cpu_qknorm_rope(k, Tq, TinyAsrCfg::KV_HEADS_DEC, TinyAsrCfg::D_DEC, L.skn, true, pos_off, TinyAsrCfg::RMS_EPS, TinyAsrCfg::ROPE_THETA);
            sk[l].insert(sk[l].end(), k.begin(), k.end());
            sv[l].insert(sv[l].end(), v.begin(), v.end());
            auto ao = cpu_sdpa(q, sk[l], sv[l], Tq, Tq, pos_off + Tq,
                               TinyAsrCfg::HEADS_DEC, TinyAsrCfg::KV_HEADS_DEC, TinyAsrCfg::D_DEC, Tq > 1, pos_off);
            auto op = cpu_linear(ao, Tq, L.so);
            for (size_t i = 0; i < dx.size(); ++i) dx[i] += op[i];

            auto n2 = cpu_rmsnorm(dx, Tq, TinyAsrCfg::H_DEC, L.pa_ln, TinyAsrCfg::RMS_EPS);
            auto cq = cpu_linear(n2, Tq, L.cq);
            cpu_qknorm_rope(cq, Tq, TinyAsrCfg::HEADS_DEC, TinyAsrCfg::D_DEC, L.cqn, false, 0, TinyAsrCfg::RMS_EPS, TinyAsrCfg::ROPE_THETA);
            auto cao = cpu_sdpa(cq, ck[l], cv[l], Tq, Tq, len3,
                                TinyAsrCfg::HEADS_DEC, TinyAsrCfg::HEADS_DEC, TinyAsrCfg::D_DEC, false, 0);
            auto cop = cpu_linear(cao, Tq, L.co);
            for (size_t i = 0; i < dx.size(); ++i) dx[i] += cop[i];

            auto n3 = cpu_rmsnorm(dx, Tq, TinyAsrCfg::H_DEC, L.fin_ln, TinyAsrCfg::RMS_EPS);
            auto mg = cpu_linear(n3, Tq, L.mg);
            auto mu = cpu_linear(n3, Tq, L.mu);
            for (size_t i = 0; i < mg.size(); ++i) mg[i] = silu_cpu(mg[i]) * mu[i];
            auto md = cpu_linear(mg, Tq, L.md);
            for (size_t i = 0; i < dx.size(); ++i) dx[i] += md[i];
        }
        std::vector<float> last(dx.begin() + static_cast<ptrdiff_t>((Tq - 1) * TinyAsrCfg::H_DEC), dx.end());
        auto nf = cpu_rmsnorm(last, 1, TinyAsrCfg::H_DEC, M.dec_norm, TinyAsrCfg::RMS_EPS);
        auto logits = cpu_linear(nf, 1, M.embed);
        int best = 0;
        for (int v = 1; v < TinyAsrCfg::VOCAB; ++v) {
            if (logits[static_cast<size_t>(v)] > logits[static_cast<size_t>(best)]) best = v;
        }
        return best;
    };

    std::vector<int> out;
    int tok = decode_step(prompt, 0);
    int pos = static_cast<int>(prompt.size());
    int prev_tok = -1, run = 0;
    for (int s = 0; s < max_tok; ++s) {
        if (tok == TinyAsrCfg::EOS_ID || tok == 1) break;
        out.push_back(tok);
        if (tok == prev_tok) {
            if (++run >= 12) break;
        } else {
            prev_tok = tok;
            run = 1;
        }
        if (s + 1 >= max_tok) break;
        tok = decode_step({tok}, pos++);
    }
    return out;
}

bool run_synthetic_parity(MetalContext& ctx, bool use_q8, bool use_hf_keys, const char* label) {
    fs::path dir = fs::temp_directory_path() /
                   ("mometal_cohere_asr_test_" + std::string(label) + "_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    struct DirCleanup {
        fs::path p;
        ~DirCleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{dir};

    // 1. Write config.json
    {
        std::ofstream ofs(dir / "config.json");
        ofs << R"({
            "model_type": "cohere_asr_v2",
            "vocab_size": 64,
            "eos_token_id": 3,
            "decoder_start_token_id": 20,
            "tie_word_embeddings": true,
            "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
            "encoder_config": {
                "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                "intermediate_size": 256, "rms_norm_eps": 2.44140625e-10,
                "rope_parameters": {"rope_theta": 10000.0}, "conv_kernel_size": 9,
                "subsampling_factor": 8, "subsampling_conv_channels": 16,
                "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
                "num_mel_bins": 128, "feed_forward_residual_scale": 0.5
            },
            "decoder_config": {
                "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": 32, "intermediate_size": 256,
                "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_theta": 10000.0},
                "max_position_embeddings": 256, "encoder_hidden_size": 128
            }
        })";
    }

    // 2. Write tokenizer.json
    std::vector<std::string> vocab_pieces(TinyAsrCfg::VOCAB);
    {
        Json::Object vocab;
        Json::Array added;
        auto add_tok = [&](int id, const std::string& piece, bool special) {
            vocab[piece] = id;
            vocab_pieces[static_cast<size_t>(id)] = piece;
            if (special) {
                Json::Object a;
                a["id"] = id;
                a["content"] = piece;
                a["special"] = true;
                added.push_back(std::move(a));
            }
        };
        add_tok(0, "<unk>", true);
        add_tok(1, "<|nospeech|>", true);
        add_tok(2, "<pad>", true);
        add_tok(3, "<|endoftext|>", true);
        add_tok(4, "<|startoftranscript|>", true);
        add_tok(5, "<|pnc|>", true);
        add_tok(7, "<|startofcontext|>", true);
        add_tok(10, "<|clean|>", true);
        add_tok(11, "<|verbatim|>", true);
        add_tok(12, "<|en|>", true);
        add_tok(13, "<|unklang|>", true);
        add_tok(20, "\xE2\x96\x81", false);
        for (int id = 21; id < TinyAsrCfg::VOCAB; ++id) {
            add_tok(id, "\xE2\x96\x81w" + std::to_string(id), false);
        }
        Json::Object model_obj;
        model_obj["type"] = "BPE";
        model_obj["vocab"] = std::move(vocab);
        Json::Object root;
        root["model"] = std::move(model_obj);
        root["added_tokens"] = std::move(added);
        std::ofstream ofs(dir / "tokenizer.json");
        ofs << Json(std::move(root)).dump();
    }

    // 3. Build deterministic weights
    auto key_map = [&](std::string k) -> std::string {
        if (!use_hf_keys) return k;
        auto rep = [](std::string s, const std::string& a, const std::string& b) {
            size_t p = 0;
            while ((p = s.find(a, p)) != std::string::npos) { s.replace(p, a.size(), b); p += b.size(); }
            return s;
        };
        if (k.rfind("model.encoder.", 0) == 0) {
            k = k.substr(6);
            k = rep(k, "encoder.subsampler.layers", "encoder.pre_encode.conv");
            k = rep(k, "encoder.subsampler.linear", "encoder.pre_encode.out");
            k = rep(k, "encoder.out_norm", "encoder.final_norm");
            k = rep(k, ".self_attn.q_proj", ".self_attn.linear_q");
            k = rep(k, ".self_attn.k_proj", ".self_attn.linear_k");
            k = rep(k, ".self_attn.v_proj", ".self_attn.linear_v");
            k = rep(k, ".self_attn.o_proj", ".self_attn.linear_out");
            k = rep(k, ".conv.norm", ".conv.batch_norm");
        } else if (k.rfind("model.decoder.", 0) == 0) {
            k = "transf_decoder._decoder." + k.substr(14);
            k = rep(k, ".embed_tokens", ".embedding.token_embedding");
            k = rep(k, ".proj", ".encoder_bridge");
            k = rep(k, ".norm", ".final_norm");
            k = rep(k, ".input_layernorm", ".self_norm");
            k = rep(k, ".self_attn", ".self_attention");
            k = rep(k, ".post_attention_layernorm", ".cross_norm");
            k = rep(k, ".encoder_attn", ".cross_attention");
            k = rep(k, ".final_layernorm", ".ffn_norm");
            k = rep(k, ".mlp", ".ffn");
        }
        return k;
    };

    SafetensorsBuilder sb;
    CpuAsrModel cpu;
    uint64_t rng = 0xC04E7E2026ull;

    auto mk_vec = [&](const std::string& k, const std::vector<int64_t>& sh, int n, float lo, float hi) {
        std::vector<float> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const float u = static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65535.0f;
            v[static_cast<size_t>(i)] = lo + (hi - lo) * u;
        }
        return sb.add_bf16_vec(key_map(k), sh, v);
    };
    auto mk_conv2d = [&](const std::string& p, const std::vector<int64_t>& sh, int wlen, int blen) {
        CpuConv2d c;
        c.W = mk_vec(p + ".weight", sh, wlen, -0.15f, 0.15f);
        c.B = mk_vec(p + ".bias", {blen}, blen, -0.02f, 0.02f);
        return c;
    };

    const int SC = TinyAsrCfg::SUB_C;
    cpu.sub0 = mk_conv2d("model.encoder.subsampler.layers.0", {SC, 3, 3, 1}, SC * 9, SC);
    cpu.sub2 = mk_conv2d("model.encoder.subsampler.layers.2", {SC, 3, 3, 1}, SC * 9, SC);
    cpu.sub3 = mk_conv2d("model.encoder.subsampler.layers.3", {SC, 1, 1, SC}, SC * SC, SC);
    cpu.sub5 = mk_conv2d("model.encoder.subsampler.layers.5", {SC, 3, 3, 1}, SC * 9, SC);
    cpu.sub6 = mk_conv2d("model.encoder.subsampler.layers.6", {SC, 1, 1, SC}, SC * SC, SC);
    cpu.sub_lin = sb.add_linear(key_map("model.encoder.subsampler.linear"), TinyAsrCfg::H_ENC, TinyAsrCfg::SUB_FLAT, true, use_q8, rng, 0.08f);

    cpu.enc.resize(TinyAsrCfg::L_ENC);
    for (int l = 0; l < TinyAsrCfg::L_ENC; ++l) {
        const std::string p = "model.encoder.layers." + std::to_string(l);
        auto& E = cpu.enc[static_cast<size_t>(l)];
        E.norm_ff1 = mk_vec(p + ".norm_feed_forward1.weight", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, 0.8f, 1.2f);
        E.ff1_g = sb.add_linear(key_map(p + ".feed_forward1.gate_proj"), TinyAsrCfg::I_ENC, TinyAsrCfg::H_ENC, true, use_q8, rng, 0.08f);
        E.ff1_u = sb.add_linear(key_map(p + ".feed_forward1.up_proj"), TinyAsrCfg::I_ENC, TinyAsrCfg::H_ENC, true, use_q8, rng, 0.08f);
        E.ff1_d = sb.add_linear(key_map(p + ".feed_forward1.down_proj"), TinyAsrCfg::H_ENC, TinyAsrCfg::I_ENC, true, use_q8, rng, 0.08f);

        E.norm_sa = mk_vec(p + ".norm_self_att.weight", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, 0.8f, 1.2f);
        E.q = sb.add_linear(key_map(p + ".self_attn.q_proj"), TinyAsrCfg::H_ENC, TinyAsrCfg::H_ENC, false, use_q8, rng, 0.08f);
        E.k = sb.add_linear(key_map(p + ".self_attn.k_proj"), TinyAsrCfg::H_ENC, TinyAsrCfg::H_ENC, false, use_q8, rng, 0.08f);
        E.v = sb.add_linear(key_map(p + ".self_attn.v_proj"), TinyAsrCfg::H_ENC, TinyAsrCfg::H_ENC, false, use_q8, rng, 0.08f);
        E.o = sb.add_linear(key_map(p + ".self_attn.o_proj"), TinyAsrCfg::H_ENC, TinyAsrCfg::H_ENC, true, use_q8, rng, 0.08f);
        E.qn = mk_vec(p + ".self_attn.q_norm.weight", {TinyAsrCfg::D_ENC}, TinyAsrCfg::D_ENC, 0.8f, 1.2f);
        E.kn = mk_vec(p + ".self_attn.k_norm.weight", {TinyAsrCfg::D_ENC}, TinyAsrCfg::D_ENC, 0.8f, 1.2f);

        E.norm_conv = mk_vec(p + ".norm_conv.weight", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, 0.8f, 1.2f);
        E.pw1 = sb.add_linear(key_map(p + ".conv.pointwise_conv1"), 2 * TinyAsrCfg::H_ENC, TinyAsrCfg::H_ENC, true, false, rng, 0.08f);
        E.dw_w = mk_vec(p + ".conv.depthwise_conv.weight", {TinyAsrCfg::H_ENC, TinyAsrCfg::CONV_K, 1}, TinyAsrCfg::H_ENC * TinyAsrCfg::CONV_K, -0.15f, 0.15f);
        E.dw_b = mk_vec(p + ".conv.depthwise_conv.bias", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, -0.02f, 0.02f);
        E.bn_w = mk_vec(p + ".conv.norm.weight", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, 0.7f, 1.3f);
        E.bn_b = mk_vec(p + ".conv.norm.bias", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, -0.05f, 0.05f);
        E.bn_m = mk_vec(p + ".conv.norm.running_mean", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, -0.1f, 0.1f);
        E.bn_v = mk_vec(p + ".conv.norm.running_var", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, 0.5f, 1.5f);
        E.pw2 = sb.add_linear(key_map(p + ".conv.pointwise_conv2"), TinyAsrCfg::H_ENC, TinyAsrCfg::H_ENC, true, false, rng, 0.08f);

        E.norm_ff2 = mk_vec(p + ".norm_feed_forward2.weight", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, 0.8f, 1.2f);
        E.ff2_g = sb.add_linear(key_map(p + ".feed_forward2.gate_proj"), TinyAsrCfg::I_ENC, TinyAsrCfg::H_ENC, true, use_q8, rng, 0.08f);
        E.ff2_u = sb.add_linear(key_map(p + ".feed_forward2.up_proj"), TinyAsrCfg::I_ENC, TinyAsrCfg::H_ENC, true, use_q8, rng, 0.08f);
        E.ff2_d = sb.add_linear(key_map(p + ".feed_forward2.down_proj"), TinyAsrCfg::H_ENC, TinyAsrCfg::I_ENC, true, use_q8, rng, 0.08f);
    }
    cpu.enc_out_norm = mk_vec("model.encoder.out_norm.weight", {TinyAsrCfg::H_ENC}, TinyAsrCfg::H_ENC, 0.8f, 1.2f);

    cpu.embed = sb.add_linear(key_map("model.decoder.embed_tokens"), TinyAsrCfg::VOCAB, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.25f, /*distinct_rows=*/false);
    cpu.proj  = sb.add_linear(key_map("model.decoder.proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::H_ENC, false, use_q8, rng, 0.10f);
    cpu.dec_norm = mk_vec("model.decoder.norm.weight", {TinyAsrCfg::H_DEC}, TinyAsrCfg::H_DEC, 0.8f, 1.2f);

    const int DKV = TinyAsrCfg::KV_HEADS_DEC * TinyAsrCfg::D_DEC;
    cpu.dec.resize(TinyAsrCfg::L_DEC);
    for (int l = 0; l < TinyAsrCfg::L_DEC; ++l) {
        const std::string p = "model.decoder.layers." + std::to_string(l);
        auto& D = cpu.dec[static_cast<size_t>(l)];
        D.in_ln = mk_vec(p + ".input_layernorm.weight", {TinyAsrCfg::H_DEC}, TinyAsrCfg::H_DEC, 0.8f, 1.2f);
        D.sq = sb.add_linear(key_map(p + ".self_attn.q_proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.sk = sb.add_linear(key_map(p + ".self_attn.k_proj"), DKV, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.sv = sb.add_linear(key_map(p + ".self_attn.v_proj"), DKV, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.so = sb.add_linear(key_map(p + ".self_attn.o_proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.sqn = mk_vec(p + ".self_attn.q_norm.weight", {TinyAsrCfg::D_DEC}, TinyAsrCfg::D_DEC, 0.8f, 1.2f);
        D.skn = mk_vec(p + ".self_attn.k_norm.weight", {TinyAsrCfg::D_DEC}, TinyAsrCfg::D_DEC, 0.8f, 1.2f);

        D.pa_ln = mk_vec(p + ".post_attention_layernorm.weight", {TinyAsrCfg::H_DEC}, TinyAsrCfg::H_DEC, 0.8f, 1.2f);
        D.cq = sb.add_linear(key_map(p + ".encoder_attn.q_proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.ck = sb.add_linear(key_map(p + ".encoder_attn.k_proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.cv = sb.add_linear(key_map(p + ".encoder_attn.v_proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.co = sb.add_linear(key_map(p + ".encoder_attn.o_proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.cqn = mk_vec(p + ".encoder_attn.q_norm.weight", {TinyAsrCfg::D_DEC}, TinyAsrCfg::D_DEC, 0.8f, 1.2f);
        D.ckn = mk_vec(p + ".encoder_attn.k_norm.weight", {TinyAsrCfg::D_DEC}, TinyAsrCfg::D_DEC, 0.8f, 1.2f);

        D.fin_ln = mk_vec(p + ".final_layernorm.weight", {TinyAsrCfg::H_DEC}, TinyAsrCfg::H_DEC, 0.8f, 1.2f);
        D.mg = sb.add_linear(key_map(p + ".mlp.gate_proj"), TinyAsrCfg::I_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.mu = sb.add_linear(key_map(p + ".mlp.up_proj"), TinyAsrCfg::I_DEC, TinyAsrCfg::H_DEC, false, use_q8, rng, 0.08f);
        D.md = sb.add_linear(key_map(p + ".mlp.down_proj"), TinyAsrCfg::H_DEC, TinyAsrCfg::I_DEC, false, use_q8, rng, 0.08f);
    }

    sb.write(dir / "model.safetensors");

    // 4. Generate 0.6s synthetic speech-like waveform (chirp + formants)
    std::vector<float> pcm(9600);
    for (size_t i = 0; i < pcm.size(); ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        const double env = std::sin(3.141592653589793 * t / 0.6);
        pcm[i] = static_cast<float>(env * (0.4 * std::sin(2.0 * 3.141592653589793 * 220.0 * t) +
                                           0.25 * std::sin(2.0 * 3.141592653589793 * 680.0 * t) +
                                           0.15 * std::sin(2.0 * 3.141592653589793 * 1450.0 * t)));
    }

    const std::vector<int> prompt = {TinyAsrCfg::START_ID, 7, 4, 5, 10, 12};
    const int kSteps = 10;
    const std::vector<int> cpu_toks = cpu_run_full(cpu, pcm, prompt, kSteps);
    std::string cpu_text;
    for (int id : cpu_toks) {
        if (id >= 21 && id < TinyAsrCfg::VOCAB) {
            if (!cpu_text.empty()) cpu_text += " ";
            cpu_text += "w" + std::to_string(id);
        }
    }

    // 5. Run production Metal CohereAsrV2Engine
    auto engine = load_cohere_asr_v2(ctx, dir.string());
    SttRequest req;
    req.pcm_16k = pcm;
    req.language = "en";
    req.transcript_mode = "clean";
    req.max_tokens = kSteps;
    const SttResult gpu_res = engine->transcribe(req);

    const bool ok = (gpu_res.text == cpu_text) && (gpu_res.tokens == static_cast<int>(cpu_toks.size()));
    if (ok) {
        std::printf("[PASS] cohere_asr_%s: exact GPU==CPU parity (%d tok, fe=%.2fms enc=%.2fms dec=%.2fms, text=\"%s\")\n",
                    label, gpu_res.tokens, gpu_res.frontend_ms, gpu_res.encode_ms, gpu_res.decode_ms,
                    gpu_res.text.c_str());
    } else {
        std::fprintf(stderr, "[FAIL] cohere_asr_%s: GPU=\"%s\" (%d tok) vs CPU=\"%s\" (%zu tok)\n",
                     label, gpu_res.text.c_str(), gpu_res.tokens, cpu_text.c_str(), cpu_toks.size());
    }
    return ok;
}

} // namespace

int main() {
    @autoreleasepool {
        MetalContext ctx;
        int passed = 0, failed = 0;
        if (run_synthetic_parity(ctx, /*use_q8=*/true, /*use_hf_keys=*/false, "mlx_q8_g64")) ++passed; else ++failed;
        if (run_synthetic_parity(ctx, /*use_q8=*/false, /*use_hf_keys=*/true, "hf_bf16")) ++passed; else ++failed;
        std::printf("SUMMARY: passed=%d failed=%d\n", passed, failed);
        return (failed == 0) ? 0 : 1;
    }
}
