// End-to-end Metal GPU Foundation Suite:
//  1. GGML (Q4_K / Q8_0 / Q4_0 / BF16) -> Tile288 / Tile576 bit-exact repack parity (incl. odd N slabs)
//  2. Synthetic GGUF Llama-3 model (Q4_K + Q8_0 + Q4_0 + F32, INTERLEAVED_NORM RoPE) through ModelRegistry:
//     - CPU FP32 reference forward parity (verifying interleaved RoPE, RMSNorm, SwiGLU, GQA, Tile288/576)
//     - Prefill vs incremental M=1 decode parity across KV16 / KV8 / KV4 + forward_greedy parity
//     - Pure-attention O(1) rewind_to(), COW RAM snapshot fork, MICACHE3 disk save/restore, no-tile fallback
//  3. Synthetic Dense-BF16 Safetensors Qwen2 (QKV bias) + Qwen3 (QK-norm) + Gemma3 (RMS_PLUS_ONE + GEGLU +
//     SANDWICH_NORM + embed_scale + final_logit_softcap + sliding window) through ModelRegistry:
//     - Automatic BF16 -> TileQ4Cache build, CPU reference parity, prefill vs incremental decode parity, rewind_to()

#include "arch_specs.hpp"
#include "block_graph_model.hpp"
#include "gguf.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "model_registry.hpp"
#include "runtime.hpp"
#include "tile_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        return false;                                                           \
    }                                                                           \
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

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float rand_sym(uint64_t& rng, float scale) {
    const double u = static_cast<double>(splitmix64(rng) & 0xFFFFFFu) / static_cast<double>(0xFFFFFFu);
    return static_cast<float>((2.0 * u - 1.0) * scale);
}

uint16_t f32_to_fp16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 + 15;
    const uint32_t mant = (u >> 13u) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
}

// Encodes an FP32 matrix [N, K] into GGML Q8_0 blocks (exact to ~1/127 of max abs).
std::vector<uint8_t> encode_q8_0(const std::vector<float>& mat, uint32_t N, uint32_t K) {
    const uint32_t nb = K / 32u;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 34u, 0u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* x = mat.data() + static_cast<size_t>(r) * K + b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
            const float d = amax / 127.0f;
            const uint16_t dh = f32_to_fp16(d);
            const float dq = fp16_bits_to_f32(dh);
            const float inv = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 34u;
            std::memcpy(dst, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::lround(x[j] * inv)), -127, 127);
                dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    return out;
}

// Encodes an FP32 matrix [N, K] into GGML Q4_0 blocks.
std::vector<uint8_t> encode_q4_0(const std::vector<float>& mat, uint32_t N, uint32_t K) {
    const uint32_t nb = K / 32u;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 18u, 0u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* x = mat.data() + static_cast<size_t>(r) * K + b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
            const float d = amax / 7.0f;
            const uint16_t dh = f32_to_fp16(d);
            const float dq = fp16_bits_to_f32(dh);
            const float inv = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 18u;
            std::memcpy(dst, &dh, 2);
            for (int j = 0; j < 16; ++j) {
                const uint32_t q0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround(x[j] * inv)) + 8, 0, 15));
                const uint32_t q1 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround(x[j + 16] * inv)) + 8, 0, 15));
                dst[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4u));
            }
        }
    }
    return out;
}

// Encodes an FP32 matrix [N, K] (K multiple of 256) into GGML Q4_K superblocks.
std::vector<uint8_t> encode_q4_k(const std::vector<float>& mat, uint32_t N, uint32_t K) {
    const uint32_t nb = K / 256u;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 144u, 0u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* x = mat.data() + static_cast<size_t>(r) * K + b * 256u;
            float sub_sc[8]{}, sub_mn[8]{};
            float max_sc = 0.0f, max_mn = 0.0f;
            for (int sb = 0; sb < 8; ++sb) {
                float mn = x[sb * 32], mx = x[sb * 32];
                for (int j = 1; j < 32; ++j) {
                    mn = std::min(mn, x[sb * 32 + j]);
                    mx = std::max(mx, x[sb * 32 + j]);
                }
                const float neg_mn = std::max(0.0f, -mn);
                const float sc = std::max(0.0f, (mx + neg_mn) / 15.0f);
                sub_sc[sb] = sc;
                sub_mn[sb] = neg_mn;
                max_sc = std::max(max_sc, sc);
                max_mn = std::max(max_mn, neg_mn);
            }
            const uint16_t dh = f32_to_fp16(max_sc / 63.0f);
            const uint16_t mh = f32_to_fp16(max_mn / 63.0f);
            const float d = fp16_bits_to_f32(dh);
            const float dm = fp16_bits_to_f32(mh);

            uint8_t qsc[8]{}, qmn[8]{};
            for (int sb = 0; sb < 8; ++sb) {
                qsc[sb] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(d > 0 ? sub_sc[sb] / d : 0.0f)), 0, 63));
                qmn[sb] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(dm > 0 ? sub_mn[sb] / dm : 0.0f)), 0, 63));
            }
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 144u;
            std::memcpy(blk + 0, &dh, 2);
            std::memcpy(blk + 2, &mh, 2);
            uint8_t* sc_bytes = blk + 4;
            for (int j = 0; j < 4; ++j) {
                sc_bytes[j]     = static_cast<uint8_t>((qsc[j] & 63u) | ((qsc[j + 4] >> 4u) << 6u));
                sc_bytes[j + 4] = static_cast<uint8_t>((qmn[j] & 63u) | ((qmn[j + 4] >> 4u) << 6u));
                sc_bytes[j + 8] = static_cast<uint8_t>((qsc[j + 4] & 0xFu) | ((qmn[j + 4] & 0xFu) << 4u));
            }
            uint8_t* qs = blk + 16;
            for (int c = 0; c < 4; ++c) {
                const float d1 = d * qsc[c * 2],     m1 = dm * qmn[c * 2];
                const float d2 = d * qsc[c * 2 + 1], m2 = dm * qmn[c * 2 + 1];
                const float inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
                const float inv2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const uint32_t q0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround((x[c * 64 + l] + m1) * inv1)), 0, 15));
                    const uint32_t q1 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround((x[c * 64 + 32 + l] + m2) * inv2)), 0, 15));
                    qs[c * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4u));
                }
            }
        }
    }
    return out;
}

class GgufBuilder {
public:
    void add_str(const std::string& k, const std::string& v) {
        Kv e; e.key = k; e.type = GgufValType::STRING; e.str = v; kvs_.push_back(std::move(e));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv e; e.key = k; e.type = GgufValType::UINT32; e.u32 = v; kvs_.push_back(std::move(e));
    }
    void add_f32(const std::string& k, float v) {
        Kv e; e.key = k; e.type = GgufValType::FLOAT32; e.f32 = v; kvs_.push_back(std::move(e));
    }
    void add_str_arr(const std::string& k, std::vector<std::string> v) {
        Kv e; e.key = k; e.type = GgufValType::ARRAY; e.elem_type = GgufValType::STRING; e.arr_str = std::move(v); kvs_.push_back(std::move(e));
    }
    void add_tensor(const std::string& name, std::vector<uint64_t> ne, GgmlType t, std::vector<uint8_t> data) {
        tens_.push_back(Ten{name, std::move(ne), t, std::move(data)});
    }
    void add_f32_1d(const std::string& name, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        add_tensor(name, {v.size()}, GgmlType::F32, std::move(b));
    }

    void write(const std::string& path) const {
        std::vector<uint8_t> out;
        auto push = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        auto push_u32 = [&](uint32_t v) { push(&v, 4); };
        auto push_u64 = [&](uint64_t v) { push(&v, 8); };
        auto push_str = [&](const std::string& s) { push_u64(s.size()); push(s.data(), s.size()); };

        push_u32(0x46554747u);
        push_u32(3u);
        push_u64(tens_.size());
        push_u64(kvs_.size());
        for (const auto& kv : kvs_) {
            push_str(kv.key);
            push_u32(static_cast<uint32_t>(kv.type));
            if (kv.type == GgufValType::STRING) push_str(kv.str);
            else if (kv.type == GgufValType::UINT32) push_u32(kv.u32);
            else if (kv.type == GgufValType::FLOAT32) push(&kv.f32, 4);
            else if (kv.type == GgufValType::ARRAY) {
                push_u32(static_cast<uint32_t>(kv.elem_type));
                push_u64(kv.arr_str.size());
                for (const auto& s : kv.arr_str) push_str(s);
            }
        }
        uint64_t rel = 0u;
        std::vector<uint64_t> rels;
        for (const auto& t : tens_) {
            rels.push_back(rel);
            rel = (rel + t.data.size() + 31ull) & ~31ull;
        }
        for (size_t i = 0; i < tens_.size(); ++i) {
            push_str(tens_[i].name);
            push_u32(static_cast<uint32_t>(tens_[i].ne.size()));
            for (uint64_t d : tens_[i].ne) push_u64(d);
            push_u32(static_cast<uint32_t>(tens_[i].type));
            push_u64(rels[i]);
        }
        while ((out.size() & 31u) != 0u) out.push_back(0u);
        const size_t base = out.size();
        for (size_t i = 0; i < tens_.size(); ++i) {
            while (out.size() < base + rels[i]) out.push_back(0u);
            push(tens_[i].data.data(), tens_[i].data.size());
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }

private:
    struct Kv {
        std::string key;
        GgufValType type = GgufValType::UINT32;
        GgufValType elem_type = GgufValType::STRING;
        uint32_t u32 = 0u;
        float f32 = 0.0f;
        std::string str;
        std::vector<std::string> arr_str;
    };
    struct Ten {
        std::string name;
        std::vector<uint64_t> ne;
        GgmlType type = GgmlType::F32;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs_;
    std::vector<Ten> tens_;
};

class SafetensorsBuilder {
public:
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& vals) {
        std::vector<uint16_t> b(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) b[i] = f32_to_bf16_bits(vals[i]);
        append(name, "BF16", shape, b.data(), b.size() * 2u);
    }
    void add_raw(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                 const void* p, size_t n) {
        append(name, dtype, shape, p, n);
    }
    void write(const std::string& path) const {
        Json::Object hdr;
        for (const auto& e : entries_) {
            Json::Object o;
            o["dtype"] = e.dtype;
            Json::Array sh;
            for (int64_t d : e.shape) sh.push_back(Json(d));
            o["shape"] = Json(std::move(sh));
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(e.b0)));
            offs.push_back(Json(static_cast<int64_t>(e.b1)));
            o["data_offsets"] = Json(std::move(offs));
            hdr[e.name] = Json(std::move(o));
        }
        std::string hj = Json(std::move(hdr)).dump();
        while (((8u + hj.size()) & 63u) != 0u) hj.push_back(' ');
        const uint64_t hlen = hj.size();
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hj.data(), static_cast<std::streamsize>(hj.size()));
        ofs.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
    }
private:
    struct Entry { std::string name, dtype; std::vector<int64_t> shape; size_t b0, b1; };
    std::vector<Entry> entries_;
    std::vector<uint8_t> blob_;
    void append(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                const void* p, size_t n) {
        while ((blob_.size() & 15u) != 0u) blob_.push_back(0u);
        const size_t b0 = blob_.size();
        const auto* u = static_cast<const uint8_t*>(p);
        blob_.insert(blob_.end(), u, u + n);
        entries_.push_back(Entry{name, dtype, shape, b0, blob_.size()});
    }
};

// Simple CPU FP32 reference forward for a BlockPlan model given exact dequantized weight matrices.
struct CpuLayer {
    std::vector<float> pre_m_norm, post_m_norm, pre_f_norm, post_f_norm;
    std::vector<float> q, k, v, o, qb, kb, vb, qn, kn;
    std::vector<float> gate, up, down;
    bool sandwich = false, qk_norm = false, qkv_bias = false, geglu = false, plus1 = false;
    bool interleaved_rope = false;
    double rope_theta = 10000.0;
    int sliding_window = 0;
};

std::vector<float> cpu_ref_forward(
    const std::vector<int>& toks,
    int V, int D, int I, int Hq, int Hkv, int Dh, float eps, float embed_scale, float softcap,
    bool plus1,
    const std::vector<float>& embed,
    const std::vector<float>& final_norm,
    const std::vector<float>& lm_head,
    const std::vector<CpuLayer>& layers)
{
    const int T = static_cast<int>(toks.size());
    std::vector<float> h(static_cast<size_t>(T) * D);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            h[static_cast<size_t>(t) * D + d] = embed[static_cast<size_t>(toks[t]) * D + d] * embed_scale;
        }
    }

    auto rmsnorm = [&](const std::vector<float>& x, const std::vector<float>& w, int rows, int dim, bool p1) {
        std::vector<float> y(static_cast<size_t>(rows) * dim);
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int d = 0; d < dim; ++d) {
                const float v = x[static_cast<size_t>(r) * dim + d];
                sq += double(v) * double(v);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / dim) + eps);
            for (int d = 0; d < dim; ++d) {
                const float wt = p1 ? (1.0f + w[d]) : w[d];
                y[static_cast<size_t>(r) * dim + d] = x[static_cast<size_t>(r) * dim + d] * inv * wt;
            }
        }
        return y;
    };

    auto matmul = [](const std::vector<float>& x, const std::vector<float>& w, int M, int N, int K) {
        std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += double(x[static_cast<size_t>(m) * K + k]) * double(w[static_cast<size_t>(n) * K + k]);
                }
                y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
            }
        }
        return y;
    };

    auto apply_rope = [&](std::vector<float>& buf, int H, double theta, bool interleaved) {
        for (int t = 0; t < T; ++t) {
            for (int hd = 0; hd < H; ++hd) {
                float* ptr = buf.data() + (static_cast<size_t>(t) * H + hd) * Dh;
                const int half = Dh / 2;
                for (int j = 0; j < half; ++j) {
                    const double freq = std::pow(theta, -2.0 * j / double(Dh));
                    const double ang = double(t) * freq;
                    const float c = static_cast<float>(std::cos(ang));
                    const float s = static_cast<float>(std::sin(ang));
                    const int i0 = interleaved ? (2 * j) : j;
                    const int i1 = interleaved ? (2 * j + 1) : (j + half);
                    const float x0 = ptr[i0], x1 = ptr[i1];
                    ptr[i0] = x0 * c - x1 * s;
                    ptr[i1] = x1 * c + x0 * s;
                }
            }
        }
    };

    const int QN = Hq * Dh, KVN = Hkv * Dh, gqa = Hq / Hkv;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(Dh));

    for (const auto& L : layers) {
        auto xn = rmsnorm(h, L.pre_m_norm, T, D, L.plus1);
        auto Q = matmul(xn, L.q, T, QN, D);
        auto K = matmul(xn, L.k, T, KVN, D);
        auto Vv = matmul(xn, L.v, T, KVN, D);
        if (L.qkv_bias) {
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < QN; ++i) Q[static_cast<size_t>(t) * QN + i] += L.qb[i];
                for (int i = 0; i < KVN; ++i) {
                    K[static_cast<size_t>(t) * KVN + i] += L.kb[i];
                    Vv[static_cast<size_t>(t) * KVN + i] += L.vb[i];
                }
            }
        }
        if (L.qk_norm) {
            Q = rmsnorm(Q, L.qn, T * Hq, Dh, L.plus1);
            K = rmsnorm(K, L.kn, T * Hkv, Dh, L.plus1);
        }
        apply_rope(Q, Hq, L.rope_theta, L.interleaved_rope);
        apply_rope(K, Hkv, L.rope_theta, L.interleaved_rope);

        std::vector<float> ao(static_cast<size_t>(T) * QN, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int k_start = (L.sliding_window > 0) ? std::max(0, t - L.sliding_window + 1) : 0;
            for (int hq = 0; hq < Hq; ++hq) {
                const int hkv = hq / gqa;
                const float* qp = Q.data() + (static_cast<size_t>(t) * Hq + hq) * Dh;
                std::vector<float> scores(static_cast<size_t>(t - k_start + 1));
                float mx = -1e30f;
                for (int s = k_start; s <= t; ++s) {
                    const float* kp = K.data() + (static_cast<size_t>(s) * Hkv + hkv) * Dh;
                    double dot = 0.0;
                    for (int d = 0; d < Dh; ++d) dot += double(qp[d]) * double(kp[d]);
                    scores[static_cast<size_t>(s - k_start)] = static_cast<float>(dot) * inv_sd;
                    mx = std::max(mx, scores[static_cast<size_t>(s - k_start)]);
                }
                double sum = 0.0;
                for (float& sc : scores) { sc = std::exp(sc - mx); sum += sc; }
                float* op = ao.data() + (static_cast<size_t>(t) * Hq + hq) * Dh;
                for (int s = k_start; s <= t; ++s) {
                    const float w = static_cast<float>(scores[static_cast<size_t>(s - k_start)] / sum);
                    const float* vp = Vv.data() + (static_cast<size_t>(s) * Hkv + hkv) * Dh;
                    for (int d = 0; d < Dh; ++d) op[d] += w * vp[d];
                }
            }
        }
        auto bo = matmul(ao, L.o, T, D, QN);
        if (L.sandwich) bo = rmsnorm(bo, L.post_m_norm, T, D, L.plus1);
        for (size_t i = 0; i < h.size(); ++i) h[i] += bo[i];

        auto fn = rmsnorm(h, L.pre_f_norm, T, D, L.plus1);
        auto mg = matmul(fn, L.gate, T, I, D);
        auto mu = matmul(fn, L.up,   T, I, D);
        std::vector<float> mid(static_cast<size_t>(T) * I);
        for (size_t i = 0; i < mid.size(); ++i) {
            const float x = mg[i];
            float act = 0.0f;
            if (L.geglu) {
                const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
                act = 0.5f * x * (1.0f + std::tanh(std::clamp(inner, -15.0f, 15.0f)));
            } else {
                act = x / (1.0f + std::exp(-x));
            }
            mid[i] = act * mu[i];
        }
        auto mo = matmul(mid, L.down, T, D, I);
        if (L.sandwich) mo = rmsnorm(mo, L.post_f_norm, T, D, L.plus1);
        for (size_t i = 0; i < h.size(); ++i) h[i] += mo[i];
    }

    auto fh = rmsnorm(h, final_norm, T, D, plus1);
    std::vector<float> last_row(fh.begin() + static_cast<std::ptrdiff_t>(T - 1) * D, fh.end());
    auto logits = matmul(last_row, lm_head, 1, V, D);
    if (softcap > 0.0f) {
        for (float& lv : logits) lv = softcap * std::tanh(std::clamp(lv / softcap, -15.0f, 15.0f));
    }
    return logits;
}

// ============================================================================
// Test 1: GGML -> Tile288 / Tile576 bit-exact repack parity
// ============================================================================
bool test_ggml_tile_repack_parity() {
    uint64_t rng = 0x1122334455667788ull;
    const uint32_t K = 256u;

    // Odd N = 77 tests partial last 32-row slab padding!
    const uint32_t N_odd = 77u;
    std::vector<float> m0(N_odd * K);
    for (float& v : m0) v = rand_sym(rng, 0.5f);

    const std::vector<uint8_t> q4k_bytes = encode_q4_k(m0, N_odd, K);
    const std::vector<uint8_t> q80_bytes = encode_q8_0(m0, N_odd, K);
    const std::vector<uint8_t> q40_bytes = encode_q4_0(m0, N_odd, K);

    auto check_t288 = [&](GgmlType gt, const std::vector<uint8_t>& raw, const char* label) -> bool {
        const size_t nb = TileQ4Cache::tile_nbytes(N_odd, K, TileKind::TILE288);
        std::vector<uint8_t> fast(nb, 0xAAu);
        CHECK(TileQ4Cache::repack_ggml_to_tile288(gt, raw.data(), N_odd, K, fast.data()), "%s repack failed", label);

        // Reference: full dequant -> row quantize -> repack_tile288
        const uint32_t KW = K / 8u, G = K / 64u;
        const size_t rb = static_cast<size_t>(K / ggml_block_size(gt)) * ggml_type_size(gt);
        std::vector<uint32_t> w(N_odd * KW);
        std::vector<uint16_t> s(N_odd * G), b(N_odd * G);
        std::vector<float> row(K);
        for (uint32_t r = 0; r < N_odd; ++r) {
            CHECK(ggml_dequantize_row(gt, raw.data() + r * rb, K, row.data()), "%s ref dequant failed", label);
            quantize_row_f32_to_q4_g64(row.data(), K, w.data() + r * KW, s.data() + r * G, b.data() + r * G);
        }
        std::vector<uint8_t> ref(nb, 0xBBu);
        TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(w.data()),
                                    reinterpret_cast<const uint8_t*>(s.data()),
                                    reinterpret_cast<const uint8_t*>(b.data()),
                                    N_odd, K, ref.data());
        CHECK(fast == ref, "%s Tile288 bytes differ from reference", label);
        return true;
    };

    if (!check_t288(GgmlType::Q4_K, q4k_bytes, "Q4_K")) return false;
    if (!check_t288(GgmlType::Q8_0, q80_bytes, "Q8_0")) return false;
    if (!check_t288(GgmlType::Q4_0, q40_bytes, "Q4_0")) return false;

    // Tile576 parity (N = 96, mixed Q4_K + Q8_0 pair!)
    const uint32_t N576 = 96u;
    std::vector<float> ga(N576 * K), ub(N576 * K);
    for (float& v : ga) v = rand_sym(rng, 0.4f);
    for (float& v : ub) v = rand_sym(rng, 0.4f);
    const auto g_raw = encode_q4_k(ga, N576, K);
    const auto u_raw = encode_q8_0(ub, N576, K);
    const size_t nb576 = TileQ4Cache::tile_nbytes(N576, K, TileKind::TILE576);
    std::vector<uint8_t> fast576(nb576), ref576(nb576);
    CHECK(TileQ4Cache::repack_ggml_to_tile576(GgmlType::Q4_K, g_raw.data(), GgmlType::Q8_0, u_raw.data(),
                                              N576, K, fast576.data()), "Tile576 mixed repack failed");

    const uint32_t KW = K / 8u, G = K / 64u;
    std::vector<uint32_t> w0(N576 * KW), w1(N576 * KW);
    std::vector<uint16_t> s0(N576 * G), b0(N576 * G), s1(N576 * G), b1(N576 * G);
    std::vector<float> row(K);
    for (uint32_t r = 0; r < N576; ++r) {
        ggml_dequantize_row(GgmlType::Q4_K, g_raw.data() + r * 144u, K, row.data());
        quantize_row_f32_to_q4_g64(row.data(), K, w0.data() + r * KW, s0.data() + r * G, b0.data() + r * G);
        ggml_dequantize_row(GgmlType::Q8_0, u_raw.data() + r * (8u * 34u), K, row.data());
        quantize_row_f32_to_q4_g64(row.data(), K, w1.data() + r * KW, s1.data() + r * G, b1.data() + r * G);
    }
    TileQ4Cache::repack_tile576(reinterpret_cast<const uint8_t*>(w0.data()),
                                reinterpret_cast<const uint8_t*>(s0.data()),
                                reinterpret_cast<const uint8_t*>(b0.data()),
                                reinterpret_cast<const uint8_t*>(w1.data()),
                                reinterpret_cast<const uint8_t*>(s1.data()),
                                reinterpret_cast<const uint8_t*>(b1.data()),
                                N576, K, ref576.data());
    CHECK(fast576 == ref576, "Tile576 mixed Q4_K+Q8_0 bytes differ from reference");
    return true;
}

// ============================================================================
// Test 2: Synthetic GGUF Llama-3 Model End-to-End through ModelRegistry
// ============================================================================
bool test_gguf_llama_e2e(MetalContext& ctx, const std::string& tmp_root) {
    constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
    constexpr int QN = Hq * Dh, KVN = Hkv * Dh;
    uint64_t rng = 0xCAFEBABE12345678ull;

    auto mk_mat = [&](int N, int K, float sc) {
        std::vector<float> m(static_cast<size_t>(N) * K);
        for (float& v : m) v = rand_sym(rng, sc);
        return m;
    };
    auto mk_norm = [&](int N) {
        std::vector<float> v(static_cast<size_t>(N));
        for (float& x : v) x = 1.0f + rand_sym(rng, 0.1f);
        return v;
    };

    // Helper: dequantize a Q8_0 encoded matrix back through Q4_g64 so CPU reference matches the exact Q4 weights on GPU.
    auto sim_q4_roundtrip = [](const std::vector<uint8_t>& raw, GgmlType gt, int N, int K) {
        std::vector<float> out(static_cast<size_t>(N) * K);
        const size_t rb = static_cast<size_t>(K / ggml_block_size(gt)) * ggml_type_size(gt);
        const uint32_t KW = static_cast<uint32_t>(K) / 8u, G = static_cast<uint32_t>(K) / 64u;
        std::vector<float> row(static_cast<size_t>(K));
        std::vector<uint32_t> qw(KW);
        std::vector<uint16_t> qs(G), qb(G);
        for (int r = 0; r < N; ++r) {
            ggml_dequantize_row(gt, raw.data() + static_cast<size_t>(r) * rb, static_cast<uint32_t>(K), row.data());
            quantize_row_f32_to_q4_g64(row.data(), static_cast<uint32_t>(K), qw.data(), qs.data(), qb.data());
            for (int c = 0; c < K; ++c) {
                const int g = c / 64;
                const uint32_t q = (qw[static_cast<size_t>(c / 8)] >> ((c % 8) * 4)) & 0xFu;
                out[static_cast<size_t>(r) * K + c] = bf16_bits_to_f32(qs[g]) * static_cast<float>(q) + bf16_bits_to_f32(qb[g]);
            }
        }
        return out;
    };

    GgufBuilder gb;
    gb.add_str("general.architecture", "llama");
    gb.add_u32("llama.block_count", NL);
    gb.add_u32("llama.embedding_length", D);
    gb.add_u32("llama.feed_forward_length", I);
    gb.add_u32("llama.attention.head_count", Hq);
    gb.add_u32("llama.attention.head_count_kv", Hkv);
    gb.add_u32("llama.attention.key_length", Dh);
    gb.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gb.add_f32("llama.rope.freq_base", 500000.0f);
    gb.add_u32("llama.context_length", 2048u);
    gb.add_u32("tokenizer.ggml.bos_token_id", 0u);
    gb.add_u32("tokenizer.ggml.eos_token_id", 1u);
    std::vector<std::string> vocab(V);
    for (int i = 0; i < V; ++i) vocab[static_cast<size_t>(i)] = "t" + std::to_string(i);
    gb.add_str_arr("tokenizer.ggml.tokens", vocab);

    const auto emb_f32 = mk_mat(V, D, 0.25f);
    const auto emb_q80 = encode_q8_0(emb_f32, V, D);
    gb.add_tensor("token_embd.weight", {D, V}, GgmlType::Q8_0, emb_q80);
    std::vector<float> emb_ref(V * D);
    for (int r = 0; r < V; ++r) {
        ggml_dequantize_row(GgmlType::Q8_0, emb_q80.data() + static_cast<size_t>(r) * (D / 32) * 34u, D, emb_ref.data() + static_cast<size_t>(r) * D);
    }

    const auto fn_f32 = mk_norm(D);
    gb.add_f32_1d("output_norm.weight", fn_f32);
    const auto lm_f32 = mk_mat(V, D, 0.08f);
    const auto lm_q4k = encode_q4_k(lm_f32, V, D);
    gb.add_tensor("output.weight", {D, V}, GgmlType::Q4_K, lm_q4k);
    const auto lm_ref = sim_q4_roundtrip(lm_q4k, GgmlType::Q4_K, V, D);
    auto dequant_ggml_mat = [](const std::vector<uint8_t>& raw, GgmlType gt, int N, int K) {
        const size_t rb = (static_cast<size_t>(K) / ggml_block_size(gt)) * ggml_type_size(gt);
        std::vector<float> out(static_cast<size_t>(N) * K);
        for (int r = 0; r < N; ++r) {
            (void)ggml_dequantize_row(gt, raw.data() + static_cast<size_t>(r) * rb, static_cast<uint32_t>(K),
                                      out.data() + static_cast<size_t>(r) * K);
        }
        return out;
    };
    const auto lm_native_ref = dequant_ggml_mat(lm_q4k, GgmlType::Q4_K, V, D);

    std::vector<CpuLayer> cpu_layers(NL);
    std::vector<CpuLayer> native_layers(NL);
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        CpuLayer& cl = cpu_layers[static_cast<size_t>(l)];
        CpuLayer& nl = native_layers[static_cast<size_t>(l)];
        cl.interleaved_rope = nl.interleaved_rope = true;
        cl.rope_theta = nl.rope_theta = 500000.0;
        cl.pre_m_norm = nl.pre_m_norm = mk_norm(D);
        cl.pre_f_norm = nl.pre_f_norm = mk_norm(D);
        gb.add_f32_1d(p + "attn_norm.weight", cl.pre_m_norm);
        gb.add_f32_1d(p + "ffn_norm.weight",  cl.pre_f_norm);

        auto add_q4k = [&](const std::string& nm, int N, int K, float sc, std::vector<float>& out_nat) {
            auto raw = encode_q4_k(mk_mat(N, K, sc), N, K);
            gb.add_tensor(nm, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, GgmlType::Q4_K, raw);
            out_nat = dequant_ggml_mat(raw, GgmlType::Q4_K, N, K);
            return sim_q4_roundtrip(raw, GgmlType::Q4_K, N, K);
        };
        auto add_q80 = [&](const std::string& nm, int N, int K, float sc, std::vector<float>& out_nat) {
            auto raw = encode_q8_0(mk_mat(N, K, sc), N, K);
            gb.add_tensor(nm, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, GgmlType::Q8_0, raw);
            out_nat = dequant_ggml_mat(raw, GgmlType::Q8_0, N, K);
            return sim_q4_roundtrip(raw, GgmlType::Q8_0, N, K);
        };
        auto add_q40 = [&](const std::string& nm, int N, int K, float sc, std::vector<float>& out_nat) {
            auto raw = encode_q4_0(mk_mat(N, K, sc), N, K);
            gb.add_tensor(nm, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, GgmlType::Q4_0, raw);
            out_nat = dequant_ggml_mat(raw, GgmlType::Q4_0, N, K);
            return sim_q4_roundtrip(raw, GgmlType::Q4_0, N, K);
        };

        cl.q    = add_q4k(p + "attn_q.weight",      QN,  D, 0.08f, nl.q);
        cl.k    = add_q80(p + "attn_k.weight",      KVN, D, 0.08f, nl.k);
        cl.v    = add_q40(p + "attn_v.weight",      KVN, D, 0.08f, nl.v);
        cl.o    = add_q4k(p + "attn_output.weight", D,   QN, 0.08f, nl.o);
        cl.gate = add_q4k(p + "ffn_gate.weight",    I,   D, 0.08f, nl.gate);
        cl.up   = add_q80(p + "ffn_up.weight",      I,   D, 0.08f, nl.up);
        cl.down = add_q4k(p + "ffn_down.weight",    D,   I, 0.08f, nl.down);
    }

    const std::string gguf_path = tmp_root + "/tiny_llama3.gguf";
    gb.write(gguf_path);

    const std::vector<int> prompt = {5, 19, 42, 7, 103, 12, 88, 3, 211, 64};
    const auto ref_logits = cpu_ref_forward(prompt, V, D, I, Hq, Hkv, Dh, 1e-5f, 1.0f, 0.0f, false,
                                            emb_ref, fn_f32, lm_ref, cpu_layers);
    const int ref_argmax = static_cast<int>(std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
    const auto native_ref_logits = cpu_ref_forward(prompt, V, D, I, Hq, Hkv, Dh, 1e-5f, 1.0f, 0.0f, false,
                                                   emb_ref, fn_f32, lm_native_ref, native_layers);
    const int native_ref_argmax = static_cast<int>(
        std::max_element(native_ref_logits.begin(), native_ref_logits.end()) - native_ref_logits.begin());

    // Defect #34 (TileQ4Cache): TileQ4Cache::open_or_build_from_gguf must still refuse silent lossy 4-bit conversion!
    {
        GgufFile gf;
        gf.open(gguf_path);
        TileQ4Cache tc_deny;
        bool refused = false;
        try {
            (void)tc_deny.open_or_build_from_gguf(
                ctx.device(), gf, {TileSpec{"L0.attn.q", "blk.0.attn_q.weight", "", static_cast<uint32_t>(QN), static_cast<uint32_t>(D), TileKind::TILE288}},
                false, /*allow_lossy_q4=*/false);
        } catch (const std::exception& ex) {
            refused = (std::string(ex.what()).find("allow-lossy-q4") != std::string::npos);
        }
        CHECK(refused, "TileQ4Cache::open_or_build_from_gguf must refuse silent lossy 4-bit conversion");
    }

    // Native multi-quant GGUF execution (allow_lossy_q4=false): zero lossy requant, exact native CPU parity!
    {
        ModelLoadConfig nat_cfg;
        nat_cfg.model_dir = gguf_path;
        nat_cfg.kv_bits = 16;
        nat_cfg.kv_bits_explicit = true;
        nat_cfg.max_seq_len = 512;
        nat_cfg.max_seq_explicit = true;
        nat_cfg.allow_lossy_q4 = false;
        auto m_nat = ModelRegistry::load(ctx, nat_cfg);
        CHECK(m_nat->info().arch == "llama", "Expected native GGUF arch=llama, got %s", m_nat->info().arch.c_str());
        int am_nat = -1;
        const float* lg_nat = m_nat->forward(prompt.data(), static_cast<int>(prompt.size()), &am_nat);
        std::vector<float> v_nat(lg_nat, lg_nat + V);
        float max_nat_err = 0.0f;
        for (int i = 0; i < V; ++i) max_nat_err = std::max(max_nat_err, std::fabs(v_nat[i] - native_ref_logits[i]));
        CHECK(am_nat == native_ref_argmax && max_nat_err < 0.05f,
              "Native GGUF Llama-3 CPU ref parity failed: am %d vs %d, max_err=%.6f", am_nat, native_ref_argmax, max_nat_err);
        m_nat->reset();
        int am_inc = -1;
        std::vector<float> v_inc(V);
        for (size_t i = 0; i < prompt.size(); ++i) {
            const float* p = m_nat->forward(&prompt[i], 1, &am_inc);
            if (i + 1 == prompt.size()) std::memcpy(v_inc.data(), p, V * sizeof(float));
        }
        float max_inc_diff = 0.0f;
        for (int i = 0; i < V; ++i) max_inc_diff = std::max(max_inc_diff, std::fabs(v_nat[i] - v_inc[i]));
        CHECK(am_nat == am_inc && max_inc_diff < 0.02f,
              "Native GGUF Llama-3 prefill vs M=1 diff=%.6f", max_inc_diff);
        std::printf("    Native GGUF (%s): CPU ref max_err=%.5f, prefill-vs-M1=%.5f (argmax=%d)\n",
                    m_nat->info().quant_desc.c_str(), max_nat_err, max_inc_diff, am_nat);
    }

    // Load through ModelRegistry across KV16, KV8, KV4 with explicit opt-in!
    for (int kvb : {16, 8, 4}) {
        ModelLoadConfig cfg;
        cfg.model_dir = gguf_path;
        cfg.kv_bits = kvb;
        cfg.kv_bits_explicit = true;
        cfg.max_seq_len = 512;
        cfg.max_seq_explicit = true;
        cfg.allow_lossy_q4 = true;
        auto m = ModelRegistry::load(ctx, cfg);
        CHECK(m->info().arch == "llama", "Expected arch=llama, got %s", m->info().arch.c_str());

        int am_pf = -1;
        const float* lg_pf = m->forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> v_pf(lg_pf, lg_pf + V);

        if (kvb == 16) {
            float max_ref_err = 0.0f;
            for (int i = 0; i < V; ++i) max_ref_err = std::max(max_ref_err, std::fabs(v_pf[i] - ref_logits[i]));
            CHECK(am_pf == ref_argmax && max_ref_err < 0.05f,
                  "GGUF Llama-3 CPU ref parity failed: am %d vs %d, max_err=%.6f", am_pf, ref_argmax, max_ref_err);
        }

        // Incremental M=1 decode parity
        m->reset();
        int am_inc = -1;
        std::vector<float> v_inc(V);
        for (size_t i = 0; i < prompt.size(); ++i) {
            const float* p = m->forward(&prompt[i], 1, &am_inc);
            if (i + 1 == prompt.size()) std::memcpy(v_inc.data(), p, V * sizeof(float));
        }
        float max_inc_diff = 0.0f;
        for (int i = 0; i < V; ++i) max_inc_diff = std::max(max_inc_diff, std::fabs(v_pf[i] - v_inc[i]));
        CHECK(am_pf == am_inc && max_inc_diff < 0.02f,
              "GGUF Llama-3 KV%d prefill vs M=1 diff=%.6f (am %d vs %d)", kvb, max_inc_diff, am_pf, am_inc);

        // forward_greedy parity on next token
        const int next_tok = am_pf;
        const int g_tok = m->forward_greedy(next_tok);
        m->reset();
        std::vector<int> full = prompt;
        full.push_back(next_tok);
        int am_full = -1;
        m->forward(full.data(), static_cast<int>(full.size()), &am_full);
        CHECK(g_tok == am_full, "GGUF Llama-3 KV%d forward_greedy mismatch: %d vs %d", kvb, g_tok, am_full);

        // O(1) pure-attention rewind_to() + COW RAM snapshot + MICACHE3 disk save/load on KV8
        if (kvb == 8) {
            m->reset();
            const std::vector<int> pfx = {5, 19, 42, 7, 103};
            const std::vector<int> brA = {12, 88, 3};
            const std::vector<int> brB = {99, 14, 71};
            m->forward(pfx.data(), static_cast<int>(pfx.size()));
            CHECK(m->save_ram_snapshot(pfx, {}, 1), "GGUF Llama-3 save_ram_snapshot failed");
            const std::string ckpt = tmp_root + "/llama3.micache";
            CHECK(m->save_state_to_file(ckpt, pfx), "GGUF Llama-3 save_state_to_file failed");

            m->forward(brA.data(), static_cast<int>(brA.size()));
            CHECK(m->rewind_to(static_cast<int>(pfx.size())), "Pure-attention O(1) rewind_to failed");
            int am_rw = -1;
            const float* lg_rw = m->forward(brB.data(), static_cast<int>(brB.size()), &am_rw);
            std::vector<float> v_rw(lg_rw, lg_rw + V);

            // Restore from MICACHE3 disk checkpoint and run brB
            std::vector<int> rest_toks;
            CHECK(m->load_state_from_file(ckpt, rest_toks) && rest_toks == pfx, "MICACHE3 restore failed");
            int am_disk = -1;
            const float* lg_disk = m->forward(brB.data(), static_cast<int>(brB.size()), &am_disk);
            std::vector<float> v_disk(lg_disk, lg_disk + V);

            // Fresh reference
            m->reset();
            std::vector<int> pfx_b = pfx;
            pfx_b.insert(pfx_b.end(), brB.begin(), brB.end());
            int am_bref = -1;
            const float* lg_bref = m->forward(pfx_b.data(), static_cast<int>(pfx_b.size()), &am_bref);
            float d_rw = 0.0f, d_disk = 0.0f;
            for (int i = 0; i < V; ++i) {
                d_rw   = std::max(d_rw,   std::fabs(v_rw[i] - lg_bref[i]));
                d_disk = std::max(d_disk, std::fabs(v_disk[i] - lg_bref[i]));
            }
            CHECK(am_rw == am_bref && d_rw < 1e-3f, "rewind_to mismatch: d_rw=%.6f", d_rw);
            CHECK(am_disk == am_bref && d_disk < 1e-3f, "MICACHE3 mismatch: d_disk=%.6f", d_disk);
        }
    }

    // Verify MOMETAL_NO_TILE_CACHE=1 fallback on GGUF matches TileQ4 logits AND passes rewind_to() parity (Defect #53)!
    {
        const char* prev_ntc = std::getenv("MOMETAL_NO_TILE_CACHE");
        const std::string saved_ntc = prev_ntc ? std::string(prev_ntc) : std::string();
        ::setenv("MOMETAL_NO_TILE_CACHE", "1", 1);
        ModelLoadConfig cfg;
        cfg.model_dir = gguf_path;
        cfg.kv_bits = 16;
        cfg.kv_bits_explicit = true;
        cfg.max_seq_len = 512;
        cfg.max_seq_explicit = true;
        cfg.allow_lossy_q4 = true;
        auto m = ModelRegistry::load(ctx, cfg);
        int am_nt = -1;
        const float* lg_nt = m->forward(prompt.data(), static_cast<int>(prompt.size()), &am_nt);
        float max_err = 0.0f;
        for (int i = 0; i < V; ++i) max_err = std::max(max_err, std::fabs(lg_nt[i] - ref_logits[i]));
        CHECK(am_nt == ref_argmax && max_err < 0.05f, "GGUF no-tile fallback parity failed: max_err=%.6f", max_err);

        // Defect #53: rewind_to() parity with tile cache disabled must stay < 1e-3f.
        m->reset();
        const std::vector<int> pfx = {5, 19, 42, 7, 103};
        const std::vector<int> brA = {12, 88, 3};
        const std::vector<int> brB = {99, 14, 71};
        m->forward(pfx.data(), static_cast<int>(pfx.size()));
        m->forward(brA.data(), static_cast<int>(brA.size()));
        CHECK(m->rewind_to(static_cast<int>(pfx.size())), "GGUF no-tile rewind_to failed");
        int am_rw = -1;
        const float* lg_rw = m->forward(brB.data(), static_cast<int>(brB.size()), &am_rw);
        std::vector<float> v_rw(lg_rw, lg_rw + V);
        m->reset();
        std::vector<int> pfx_b = pfx;
        pfx_b.insert(pfx_b.end(), brB.begin(), brB.end());
        int am_bref = -1;
        const float* lg_bref = m->forward(pfx_b.data(), static_cast<int>(pfx_b.size()), &am_bref);
        float d_rw = 0.0f;
        for (int i = 0; i < V; ++i) d_rw = std::max(d_rw, std::fabs(v_rw[i] - lg_bref[i]));
        CHECK(am_rw == am_bref && d_rw < 1e-3f, "GGUF no-tile rewind_to mismatch: d_rw=%.6f", d_rw);

        if (prev_ntc) ::setenv("MOMETAL_NO_TILE_CACHE", saved_ntc.c_str(), 1);
        else ::unsetenv("MOMETAL_NO_TILE_CACHE");
    }

    return true;
}

// ============================================================================
// Test 3: Dense-BF16 Safetensors Qwen2 (QKV bias), Qwen3 (QK-norm), Gemma3 (RMS+1, GEGLU, Sandwich, Softcap)
// ============================================================================
bool test_hf_bf16_families_e2e(MetalContext& ctx, const std::string& tmp_root) {
    constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
    constexpr int QN = Hq * Dh, KVN = Hkv * Dh;

    auto run_family = [&](const std::string& mtype, bool qkv_bias, bool qk_norm, bool is_gemma3) -> bool {
        uint64_t rng = 0xDEADBEEF00000001ull + (qkv_bias ? 10u : 0u) + (qk_norm ? 20u : 0u) + (is_gemma3 ? 30u : 0u);
        const std::string dir = tmp_root + "/hf_" + mtype;
        fs::create_directories(dir);

        auto mk_mat = [&](int N, int K, float sc) {
            std::vector<float> m(static_cast<size_t>(N) * K);
            for (float& v : m) v = rand_sym(rng, sc);
            return m;
        };
        auto mk_norm = [&](int N, bool p1) {
            std::vector<float> v(static_cast<size_t>(N));
            for (float& x : v) x = (p1 ? 0.0f : 1.0f) + rand_sym(rng, 0.1f);
            return v;
        };
        auto bf16_round = [](const std::vector<float>& v) {
            std::vector<float> out(v.size());
            for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_bits_to_f32(f32_to_bf16_bits(v[i]));
            return out;
        };
        auto q4_round = [](const std::vector<float>& v, int N, int K) {
            std::vector<float> out(v.size());
            const uint32_t KW = static_cast<uint32_t>(K) / 8u, G = static_cast<uint32_t>(K) / 64u;
            std::vector<float> bf(static_cast<size_t>(K));
            std::vector<uint32_t> qw(KW);
            std::vector<uint16_t> qs(G), qb(G);
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < K; ++c) bf[c] = bf16_bits_to_f32(f32_to_bf16_bits(v[static_cast<size_t>(r) * K + c]));
                quantize_row_f32_to_q4_g64(bf.data(), static_cast<uint32_t>(K), qw.data(), qs.data(), qb.data());
                for (int c = 0; c < K; ++c) {
                    const int g = c / 64;
                    const uint32_t q = (qw[static_cast<size_t>(c / 8)] >> ((c % 8) * 4)) & 0xFu;
                    out[static_cast<size_t>(r) * K + c] = bf16_bits_to_f32(qs[g]) * static_cast<float>(q) + bf16_bits_to_f32(qb[g]);
                }
            }
            return out;
        };

        // Write config.json
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{"
               << "\"model_type\":\"" << mtype << "\","
               << "\"hidden_size\":" << D << ","
               << "\"intermediate_size\":" << I << ","
               << "\"num_hidden_layers\":" << NL << ","
               << "\"vocab_size\":" << V << ","
               << "\"num_attention_heads\":" << Hq << ","
               << "\"num_key_value_heads\":" << Hkv << ","
               << "\"head_dim\":" << Dh << ","
               << "\"rms_norm_eps\":1e-6,"
               << "\"rope_theta\":1000000.0,"
               << "\"tie_word_embeddings\":false";
            if (is_gemma3) {
                cf << ",\"sliding_window\":4,\"sliding_window_pattern\":2,\"rope_local_base_freq\":10000.0,\"final_logit_softcapping\":25.0";
            }
            cf << "}";
        }

        SafetensorsBuilder sb;
        const auto emb = mk_mat(V, D, is_gemma3 ? 0.05f : 0.25f);
        sb.add_bf16("model.embed_tokens.weight", {V, D}, emb);
        const auto emb_ref = bf16_round(emb);

        const auto fn = mk_norm(D, is_gemma3);
        sb.add_bf16("model.norm.weight", {D}, fn);
        const auto fn_ref = bf16_round(fn);

        const auto lm = mk_mat(V, D, 0.08f);
        sb.add_bf16("lm_head.weight", {V, D}, lm);
        const auto lm_ref = q4_round(lm, V, D);
        const auto lm_bf16_ref = bf16_round(lm);

        std::vector<CpuLayer> clayers(NL);
        std::vector<CpuLayer> bf16_layers(NL);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            CpuLayer& cl = clayers[static_cast<size_t>(l)];
            CpuLayer& bl = bf16_layers[static_cast<size_t>(l)];
            cl.plus1 = bl.plus1 = is_gemma3;
            cl.sandwich = bl.sandwich = is_gemma3;
            cl.geglu = bl.geglu = is_gemma3;
            cl.qk_norm = bl.qk_norm = qk_norm;
            cl.qkv_bias = bl.qkv_bias = qkv_bias;
            cl.interleaved_rope = bl.interleaved_rope = false;
            const bool is_sl = is_gemma3 && (((l + 1) % 2) != 0);
            cl.sliding_window = bl.sliding_window = is_sl ? 4 : 0;
            cl.rope_theta = bl.rope_theta = is_sl ? 10000.0 : 1000000.0;

            auto add_n = [&](const std::string& nm, int N) {
                auto v = mk_norm(N, is_gemma3);
                sb.add_bf16(nm, {N}, v);
                return bf16_round(v);
            };
            auto add_b = [&](const std::string& nm, int N) {
                auto v = mk_mat(1, N, 0.1f);
                sb.add_bf16(nm, {N}, v);
                return bf16_round(v);
            };
            auto add_m = [&](const std::string& nm, int N, int K, std::vector<float>& out_bf16) {
                auto v = mk_mat(N, K, 0.07f);
                sb.add_bf16(nm, {N, K}, v);
                out_bf16 = bf16_round(v);
                return q4_round(v, N, K);
            };

            cl.pre_m_norm = bl.pre_m_norm = add_n(p + "input_layernorm.weight", D);
            if (is_gemma3) {
                cl.post_m_norm = bl.post_m_norm = add_n(p + "post_attention_layernorm.weight", D);
                cl.pre_f_norm  = bl.pre_f_norm  = add_n(p + "pre_feedforward_layernorm.weight", D);
                cl.post_f_norm = bl.post_f_norm = add_n(p + "post_feedforward_layernorm.weight", D);
            } else {
                cl.pre_f_norm = bl.pre_f_norm = add_n(p + "post_attention_layernorm.weight", D);
            }

            cl.q = add_m(p + "self_attn.q_proj.weight", QN, D, bl.q);
            cl.k = add_m(p + "self_attn.k_proj.weight", KVN, D, bl.k);
            cl.v = add_m(p + "self_attn.v_proj.weight", KVN, D, bl.v);
            cl.o = add_m(p + "self_attn.o_proj.weight", D, QN, bl.o);
            if (qkv_bias) {
                cl.qb = bl.qb = add_b(p + "self_attn.q_proj.bias", QN);
                cl.kb = bl.kb = add_b(p + "self_attn.k_proj.bias", KVN);
                cl.vb = bl.vb = add_b(p + "self_attn.v_proj.bias", KVN);
            }
            if (qk_norm) {
                cl.qn = bl.qn = add_n(p + "self_attn.q_norm.weight", Dh);
                cl.kn = bl.kn = add_n(p + "self_attn.k_norm.weight", Dh);
            }
            cl.gate = add_m(p + "mlp.gate_proj.weight", I, D, bl.gate);
            cl.up   = add_m(p + "mlp.up_proj.weight",   I, D, bl.up);
            cl.down = add_m(p + "mlp.down_proj.weight", D, I, bl.down);
        }
        sb.write(dir + "/model.safetensors");

        const std::vector<int> prompt = {3, 17, 55, 102, 8, 220, 44, 19};
        const float es = is_gemma3 ? std::sqrt(static_cast<float>(D)) : 1.0f;
        const float sc = is_gemma3 ? 25.0f : 0.0f;
        const auto ref = cpu_ref_forward(prompt, V, D, I, Hq, Hkv, Dh, 1e-6f, es, sc, is_gemma3,
                                         emb_ref, fn_ref, lm_ref, clayers);
        const int ref_am = static_cast<int>(std::max_element(ref.begin(), ref.end()) - ref.begin());
        const auto bf16_ref = cpu_ref_forward(prompt, V, D, I, Hq, Hkv, Dh, 1e-6f, es, sc, is_gemma3,
                                              emb_ref, fn_ref, lm_bf16_ref, bf16_layers);
        const int bf16_ref_am = static_cast<int>(std::max_element(bf16_ref.begin(), bf16_ref.end()) - bf16_ref.begin());

        // Defect #34 (TileQ4Cache): dense BF16 safetensors must still be refused by TileQ4Cache unless allow_lossy_q4=true!
        const std::vector<TileSpec> probe_specs = {
            TileSpec{"L0.attn.q", "model.layers.0.self_attn.q_proj", "", static_cast<uint32_t>(QN), static_cast<uint32_t>(D), TileKind::TILE288}
        };
        {
            TileQ4Cache tc_deny;
            bool refused = false;
            try {
                (void)tc_deny.open_or_build(ctx.device(), dir, probe_specs, false, /*allow_lossy_q4=*/false);
            } catch (const std::exception& ex) {
                refused = (std::string(ex.what()).find("allow-lossy-q4") != std::string::npos);
            }
            CHECK(refused, "TileQ4Cache::open_or_build on HF %s dense BF16 must refuse silent lossy 4-bit conversion", mtype.c_str());
        }

        // Native BF16 execution via ModelRegistry with allow_lossy_q4=false (full precision, zero Q4 requantization)!
        {
            ModelLoadConfig nat_cfg;
            nat_cfg.model_dir = dir;
            nat_cfg.kv_bits = 16;
            nat_cfg.kv_bits_explicit = true;
            nat_cfg.max_seq_len = 512;
            nat_cfg.max_seq_explicit = true;
            nat_cfg.allow_lossy_q4 = false;
            auto m_bf16 = ModelRegistry::load(ctx, nat_cfg);
            int am_nat = -1;
            const float* lg_nat = m_bf16->forward(prompt.data(), static_cast<int>(prompt.size()), &am_nat);
            std::vector<float> v_nat(lg_nat, lg_nat + V);
            float max_nat_err = 0.0f;
            for (int i = 0; i < V; ++i) max_nat_err = std::max(max_nat_err, std::fabs(v_nat[i] - bf16_ref[i]));
            CHECK(am_nat == bf16_ref_am && max_nat_err < 0.05f,
                  "HF %s native BF16 CPU ref parity failed: am %d vs %d, max_err=%.6f",
                  mtype.c_str(), am_nat, bf16_ref_am, max_nat_err);
            m_bf16->reset();
            int am_inc = -1;
            std::vector<float> v_inc(V);
            for (size_t i = 0; i < prompt.size(); ++i) {
                const float* p = m_bf16->forward(&prompt[i], 1, &am_inc);
                if (i + 1 == prompt.size()) std::memcpy(v_inc.data(), p, V * sizeof(float));
            }
            float max_inc = 0.0f;
            for (int i = 0; i < V; ++i) max_inc = std::max(max_inc, std::fabs(v_nat[i] - v_inc[i]));
            CHECK(am_nat == am_inc && max_inc < 0.02f,
                  "HF %s native BF16 prefill vs M=1 diff=%.6f", mtype.c_str(), max_inc);
            std::printf("    HF Native BF16 %-11s: CPU ref max_err=%.5f, prefill-vs-M1=%.5f (argmax=%d)\n",
                        mtype.c_str(), max_nat_err, max_inc, am_nat);
        }

        ModelLoadConfig cfg;
        cfg.model_dir = dir;
        cfg.kv_bits = 16;
        cfg.kv_bits_explicit = true;
        cfg.max_seq_len = 512;
        cfg.max_seq_explicit = true;
        cfg.allow_lossy_q4 = true;
        auto m = ModelRegistry::load(ctx, cfg);

        // Defect #34: even AFTER a lossy TileQ4 cache has been built on disk, TileQ4Cache::open_or_build(allow_lossy_q4=false) must STILL refuse!
        {
            TileQ4Cache tc_build;
            CHECK(tc_build.open_or_build(ctx.device(), dir, probe_specs, false, /*allow_lossy_q4=*/true),
                  "TileQ4Cache::open_or_build(allow_lossy_q4=true) should build lossy cache");
            TileQ4Cache tc_deny_cached;
            bool refused = false;
            try {
                (void)tc_deny_cached.open_or_build(ctx.device(), dir, probe_specs, false, /*allow_lossy_q4=*/false);
            } catch (const std::exception& ex) {
                refused = (std::string(ex.what()).find("allow-lossy-q4") != std::string::npos);
            }
            CHECK(refused, "TileQ4Cache cached lossy TileQ4 for HF %s must still refuse when allow_lossy_q4=false", mtype.c_str());
        }

        int am_pf = -1;
        const float* lg_pf = m->forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> v_pf(lg_pf, lg_pf + V);

        float max_ref_err = 0.0f;
        for (int i = 0; i < V; ++i) max_ref_err = std::max(max_ref_err, std::fabs(v_pf[i] - ref[i]));
        CHECK(am_pf == ref_am && max_ref_err < 0.05f,
              "HF %s CPU ref parity failed: am %d vs %d, max_err=%.6f", mtype.c_str(), am_pf, ref_am, max_ref_err);

        // Incremental M=1 decode parity
        m->reset();
        int am_inc = -1;
        std::vector<float> v_inc(V);
        for (size_t i = 0; i < prompt.size(); ++i) {
            const float* p = m->forward(&prompt[i], 1, &am_inc);
            if (i + 1 == prompt.size()) std::memcpy(v_inc.data(), p, V * sizeof(float));
        }
        float max_inc = 0.0f;
        for (int i = 0; i < V; ++i) max_inc = std::max(max_inc, std::fabs(v_pf[i] - v_inc[i]));
        CHECK(am_pf == am_inc && max_inc < 0.02f,
              "HF %s prefill vs M=1 diff=%.6f", mtype.c_str(), max_inc);

        std::printf("    HF BF16->TileQ4 %-11s: CPU ref max_err=%.5f, prefill-vs-M1=%.5f (argmax=%d)\n",
                    mtype.c_str(), max_ref_err, max_inc, am_pf);
        return true;
    };

    if (!run_family("qwen2",       /*qkv_bias=*/true,  /*qk_norm=*/false, /*is_gemma3=*/false)) return false;
    if (!run_family("qwen3",       /*qkv_bias=*/false, /*qk_norm=*/true,  /*is_gemma3=*/false)) return false;
    if (!run_family("gemma3_text", /*qkv_bias=*/false, /*qk_norm=*/true,  /*is_gemma3=*/true))  return false;
    return true;
}

// ============================================================================
// Test 4: Defect #35 — MLX Q4 with F16 scales/biases vs BF16 scales/biases parity (TileCache ON & OFF)
// ============================================================================
bool test_mlx_f16_scales_parity(MetalContext& ctx, const std::string& tmp_root) {
    constexpr int V = 256, D = 256, I = 512, Hq = 4, Hkv = 2, Dh = 64, NL = 2;
    constexpr int QN = Hq * Dh, KVN = Hkv * Dh;

    auto write_q4_checkpoint = [&](const std::string& dir, bool use_f16_scales) {
        fs::create_directories(dir);
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{\"model_type\":\"qwen3\",\"hidden_size\":" << D
               << ",\"intermediate_size\":" << I << ",\"num_hidden_layers\":" << NL
               << ",\"vocab_size\":" << V << ",\"num_attention_heads\":" << Hq
               << ",\"num_key_value_heads\":" << Hkv << ",\"head_dim\":" << Dh
               << ",\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"tie_word_embeddings\":false"
               << ",\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}}\n";
        }
        uint64_t rng = 0x5151F16000000001ull;
        SafetensorsBuilder sb;
        auto add_norm = [&](const std::string& name, int n) {
            std::vector<uint16_t> v(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = f32_to_bf16_bits(1.0f + rand_sym(rng, 0.05f));
            sb.add_raw(name, "BF16", {n}, v.data(), v.size() * 2u);
        };
        auto add_q4 = [&](const std::string& pfx, int N, int K, float sc_mag) {
            const size_t nw = static_cast<size_t>(N) * static_cast<size_t>(K / 8);
            const size_t ng = static_cast<size_t>(N) * static_cast<size_t>(K / 64);
            std::vector<uint32_t> w(nw);
            for (size_t i = 0; i < nw; ++i) w[i] = static_cast<uint32_t>(splitmix64(rng));
            std::vector<uint16_t> s(ng), b(ng);
            for (size_t i = 0; i < ng; ++i) {
                const float sc = sc_mag * (0.5f + 0.5f * std::fabs(rand_sym(rng, 1.0f)));
                const float bi = -7.5f * sc;
                // Quantize through BF16 first so exact F16 representation is identical in value to BF16!
                const uint16_t sc_bf = f32_to_bf16_bits(sc);
                const uint16_t bi_bf = f32_to_bf16_bits(bi);
                if (use_f16_scales) {
                    s[i] = f32_to_fp16(bf16_bits_to_f32(sc_bf));
                    b[i] = f32_to_fp16(bf16_bits_to_f32(bi_bf));
                } else {
                    s[i] = sc_bf;
                    b[i] = bi_bf;
                }
            }
            const char* sb_dt = use_f16_scales ? "F16" : "BF16";
            sb.add_raw(pfx + ".weight", "U32", {N, K / 8}, w.data(), w.size() * 4u);
            sb.add_raw(pfx + ".scales", sb_dt, {N, K / 64}, s.data(), s.size() * 2u);
            sb.add_raw(pfx + ".biases", sb_dt, {N, K / 64}, b.data(), b.size() * 2u);
        };

        add_q4("model.embed_tokens", V, D, 0.04f);
        add_norm("model.norm.weight", D);
        add_q4("lm_head", V, D, 0.02f);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            add_norm(p + "input_layernorm.weight", D);
            add_norm(p + "post_attention_layernorm.weight", D);
            add_q4(p + "self_attn.q_proj", QN, D, 0.015f);
            add_q4(p + "self_attn.k_proj", KVN, D, 0.015f);
            add_q4(p + "self_attn.v_proj", KVN, D, 0.015f);
            add_q4(p + "self_attn.o_proj", D, QN, 0.015f);
            add_norm(p + "self_attn.q_norm.weight", Dh);
            add_norm(p + "self_attn.k_norm.weight", Dh);
            add_q4(p + "mlp.gate_proj", I, D, 0.015f);
            add_q4(p + "mlp.up_proj",   I, D, 0.015f);
            add_q4(p + "mlp.down_proj", D, I, 0.015f);
        }
        sb.write(dir + "/model.safetensors");
    };

    const std::string dir_bf16 = tmp_root + "/mlx_q4_bf16_sb";
    const std::string dir_f16  = tmp_root + "/mlx_q4_f16_sb";
    write_q4_checkpoint(dir_bf16, false);
    write_q4_checkpoint(dir_f16,  true);

    const std::vector<int> prompt = {4, 17, 63, 128, 9, 211, 42};
    auto eval_dir = [&](const std::string& dir, bool no_tile) -> std::vector<float> {
        if (no_tile) ::setenv("MOMETAL_NO_TILE_CACHE", "1", 1);
        else ::unsetenv("MOMETAL_NO_TILE_CACHE");
        ModelLoadConfig cfg;
        cfg.model_dir = dir;
        cfg.kv_bits = 16;
        cfg.kv_bits_explicit = true;
        cfg.max_seq_len = 512;
        cfg.max_seq_explicit = true;
        // Native MLX Q4 (both BF16 and F16 scales) MUST load with allow_lossy_q4=false!
        cfg.allow_lossy_q4 = false;
        auto m = ModelRegistry::load(ctx, cfg);
        const float* lg = m->forward(prompt.data(), static_cast<int>(prompt.size()));
        std::vector<float> out(lg, lg + V);
        ::unsetenv("MOMETAL_NO_TILE_CACHE");
        return out;
    };

    const auto ref_tile = eval_dir(dir_bf16, false);
    const auto f16_tile = eval_dir(dir_f16,  false);
    const auto f16_raw  = eval_dir(dir_f16,  true);
    float d_tile = 0.0f, d_raw = 0.0f;
    for (int i = 0; i < V; ++i) {
        d_tile = std::max(d_tile, std::fabs(ref_tile[i] - f16_tile[i]));
        d_raw  = std::max(d_raw,  std::fabs(ref_tile[i] - f16_raw[i]));
    }
    CHECK(d_tile < 1e-3f && d_raw < 1e-3f,
          "MLX F16 scales/biases parity failed: d_tile=%.6f d_raw=%.6f", d_tile, d_raw);
    std::printf("    MLX Q4 F16 scales parity: tile_diff=%.6f raw_diff=%.6f\n", d_tile, d_raw);
    return true;
}

} // namespace

int main() {
    std::printf("=== BlockPlan + GGUF + Unified TileQ4Cache GPU Foundation Suite ===\n");
    TempDirGuard tmp;
    std::string tmpl = (fs::temp_directory_path() / "mometal_block_found_XXXXXX").string();
    char* created = ::mkdtemp(tmpl.data());
    if (!created) {
        std::fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }
    tmp.path = created;
    const std::string tile_dir = tmp.path + "/tile_cache";
    fs::create_directories(tile_dir);
    ::setenv("MOMETAL_TILE_CACHE_DIR", tile_dir.c_str(), 1);

    auto run_test = [&](const char* name, std::function<bool()> fn) {
        std::printf("[RUN ] %s\n", name);
        std::fflush(stdout);
        try {
            if (fn()) {
                std::printf("[PASS] %s\n", name);
                ++g_passed;
            } else {
                std::printf("[FAIL] %s\n", name);
                ++g_failed;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "  [FAIL] Exception in %s: %s\n", name, ex.what());
            ++g_failed;
        }
    };

    @autoreleasepool {
        MetalContext ctx;
        std::printf("Device: %s\n", ctx.device_name().c_str());

        run_test("1. GGML (Q4_K/Q8_0/Q4_0) -> Tile288/Tile576 bit-exact repack parity", [&]() {
            return test_ggml_tile_repack_parity();
        });
        run_test("2. Synthetic GGUF Llama-3 E2E (CPU ref, KV16/8/4, rewind_to, snapshot, MICACHE3, fallback)", [&]() {
            return test_gguf_llama_e2e(ctx, tmp.path);
        });
        run_test("3. Synthetic Dense-BF16 Safetensors Qwen2 + Qwen3 + Gemma3 E2E (CPU ref + TileQ4)", [&]() {
            return test_hf_bf16_families_e2e(ctx, tmp.path);
        });
        run_test("4. Defect #35: MLX Q4 with F16 scales/biases parity (TileCache ON & OFF)", [&]() {
            return test_mlx_f16_scales_parity(ctx, tmp.path);
        });
    }

    std::printf("=== Block Foundation Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
