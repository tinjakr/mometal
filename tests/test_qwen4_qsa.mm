// Qwen4 QSA indexer and sparse attention checks.
//
//   test_qwen4_qsa --synthetic
//     Kernel check on random data (no model weights), twice: as configured, then with the two-stage top-k of few-row calls
//     from 520 blocks on in slices of 513 blocks (the model uses it from 16384 blocks on). A 4124-token sequence in uneven
//     chunks (512-row prefill chunks, single tokens, 8-row and odd-sized rounds) through the indexer prep, selection and
//     sparse attention, against a CPU reference in double precision: every block key (relative L2 below 1e-4), the
//     selected block set of every row that selects (a difference is allowed only between blocks whose scores agree to
//     1e-4 relative), and the attention output over the GPU's selection (relative L2 below 4e-3: Q and P are half in the
//     pass), single-split and split (partials combined on the CPU).
//
//   test_qwen4_qsa --time N
//     GPU times of the QSA steps at context N on random data, and the selection of 1 and 8 rows with the two-stage top-k
//     against the one-stage top-k (must be identical).
//
//   test_qwen4_qsa --model MODEL_DIR --ref REF_DIR --n N --layer L
//     One attention layer of the real model fed mlx-lm's float32 attention input of every prompt position, in 512-token
//     chunks, against mlx-lm's float32 selection and output (sparse_attention on) for the last 64 positions. REF_DIR holds
//       n<N>_L<L>_x.f32      float32 [N, hidden]   the attention input of every position
//       n<N>_L<L>_sel.i32    int32 [64, topk]      the picked blocks of the last 64 positions, ascending, -1 padded
//       n<N>_L<L>_score.f32  float32 [64, N / 4]   their indexer scores (-inf where not visible)
//       n<N>_L<L>_out.f32    float32 [64, hidden]  their attention output (after o_proj)
//     Prints the selection agreement (rows equal, mean overlap, and the score gap of each differing block against the
//     reference's threshold) and the output error, beside the same layer run with dense causal attention (what the
//     model computed before the indexer). Passes when the mean overlap is at least 0.99 and the sparse output is closer
//     to the reference than the dense one by at least 4x.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "qwen4.hpp"
#include "qwen4_qsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using q4m::Qsa;
using q4m::QsaDims;

float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}
uint16_t bf16_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return static_cast<uint16_t>(u >> 16);
}

id<MTLBuffer> shared_buffer(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (b == nil) throw std::runtime_error("buffer allocation failed");
    std::memset([b contents], 0, [b length]);
    return b;
}

struct PagedTestFixture {
    id<MTLBuffer> k_slab = nil;
    id<MTLBuffer> v_slab = nil;
    id<MTLBuffer> bk_slab = nil;
    id<MTLBuffer> slab_table_buf = nil;
    id<MTLBuffer> phys_pt = nil;
    uint32_t npages = 0;

    void init(id<MTLDevice> dev, uint32_t max_toks, uint32_t Hkv, uint32_t Dh, uint32_t ID, bool bkeys_f16) {
        npages = (max_toks + 31u) / 32u + 8u;
        k_slab = shared_buffer(dev, size_t(npages) * 32u * Hkv * Dh * 2u);
        v_slab = shared_buffer(dev, size_t(npages) * 32u * Hkv * Dh * 2u);
        bk_slab = shared_buffer(dev, size_t(npages) * 8u * ID * (bkeys_f16 ? 2u : 4u));
        slab_table_buf = shared_buffer(dev, sizeof(q4m::Q4KvSlabTableHost));
        q4m::Q4KvSlabTableHost tbl{};
        tbl.k_slab[0] = [k_slab gpuAddress];
        tbl.v_slab[0] = [v_slab gpuAddress];
        tbl.bk_slab[0] = [bk_slab gpuAddress];
        std::memcpy([slab_table_buf contents], &tbl, sizeof(tbl));
        phys_pt = shared_buffer(dev, size_t(npages) * sizeof(uint32_t));
        uint32_t* pt = static_cast<uint32_t*>([phys_pt contents]);
        for (uint32_t i = 0; i < npages; ++i) pt[i] = i;
    }

    void bind_to(q4m::KvCache& kv) const {
        kv.k_slabs[0] = k_slab;
        kv.v_slabs[0] = v_slab;
        kv.bk_slabs[0] = bk_slab;
        kv.slab_table.k_slab[0] = [k_slab gpuAddress];
        kv.slab_table.v_slab[0] = [v_slab gpuAddress];
        kv.slab_table.bk_slab[0] = [bk_slab gpuAddress];
        std::memcpy([(id<MTLBuffer>)kv.buf_slab_table contents], &kv.slab_table, sizeof(kv.slab_table));
    }

    void use_in(id<MTLComputeCommandEncoder> enc) const {
        const MTLResourceUsage u = MTLResourceUsageRead | MTLResourceUsageWrite;
        [enc useResource:k_slab usage:u];
        [enc useResource:v_slab usage:u];
        [enc useResource:bk_slab usage:u];
    }
};

void run_cb(id<MTLCommandQueue> queue, const std::function<void(id<MTLComputeCommandEncoder>)>& fn) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    fn(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(std::string("command buffer failed: ") + (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown"));
}

// RMSNorm then NeoX RoPE on the first `rot` dims, in double, except the rotation angle: position times frequency
// rounded to float as the kernels (and mlx's RoPE) compute it. That rounding, and an ulp of difference between the GPU's
// and the CPU's exp2 for the frequency, move the angle by up to about position x 1e-7 rad (4e-4 rad at position 4096):
// part of the model's float arithmetic, not of the kernels under test, hence the 1e-4 tolerances below.
void norm_rope(std::vector<double>& v, const std::vector<float>& w, double eps, uint32_t rot, double theta, double pos) {
    const size_t n = v.size();
    double ss = 0.0;
    for (double x : v) ss += x * x;
    const double inv = 1.0 / std::sqrt(ss / double(n) + eps);
    for (size_t i = 0; i < n; ++i) v[i] = v[i] * inv * w[i];
    const uint32_t half = rot / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float freq = std::exp2(-std::log2(float(theta)) * (float(i) * (2.0f / float(rot))));
        const double ang = double(float(pos) * freq);
        const double c = std::cos(ang), s = std::sin(ang);
        const double x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

int synthetic(bool two_stage) {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    QsaDims d;   // Qwen4-35B-A3B: 4 x 128 indexer heads, compress 4, top 512 blocks, 16 / 2 heads of 256, rotary 64
    if (two_stage) {
        d.topk2_min_blocks = 520;
        d.topk2_slice = 513;
    }
    Qsa qsa;
    qsa.init(dev, d);
    const uint32_t IH = d.IH, ID = d.ID, CR = d.compress, PW = (IH + 1) * ID, Hq = d.Hq, Hkv = d.Hkv, Dh = d.Dh, G = Hq / Hkv;
    const std::vector<uint32_t> chunks = {512, 512, 512, 512, 3, 1, 1, 1, 512, 300, 1, 8, 5, 512, 1, 7, 8, 512, 191, 1, 1, 1, 1, 8, 1};
    const uint32_t T = std::accumulate(chunks.begin(), chunks.end(), 0u);
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // Norm weights (bf16), projections of every token, Q / gate / K / V.
    std::vector<float> qln(ID), kln(ID);
    for (uint32_t i = 0; i < ID; ++i) {
        qln[i] = bf16_round(1.0f + 0.2f * nd(rng));
        kln[i] = bf16_round(1.0f + 0.2f * nd(rng));
    }
    id<MTLBuffer> qln_b = shared_buffer(dev, ID * 2), kln_b = shared_buffer(dev, ID * 2);
    for (uint32_t i = 0; i < ID; ++i) {
        static_cast<uint16_t*>([qln_b contents])[i] = bf16_bits(qln[i]);
        static_cast<uint16_t*>([kln_b contents])[i] = bf16_bits(kln[i]);
    }
    q4m::QsaWeights w;
    w.q_ln.buffer = qln_b;
    w.q_ln.dtype = mi::DType::BF16;
    w.q_ln.shape = {int64_t(ID)};
    w.k_ln = w.q_ln;
    w.k_ln.buffer = kln_b;
    std::vector<float> proj(size_t(T) * PW);
    for (float& x : proj) x = nd(rng);
    // A shared direction in the keys and queries makes the scores spread like a trained indexer's (a few strong blocks).
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < 16; ++i) proj[size_t(t) * PW + IH * ID + i] += 2.0f * std::sin(0.01f * float(t) * float(i + 1));
    const uint32_t cap = T + 64;
    PagedTestFixture fix;
    fix.init(dev, cap, Hkv, Dh, ID, d.bkeys_f16);
    std::vector<float> kf(size_t(cap) * Hkv * Dh), vf(size_t(cap) * Hkv * Dh);
    _Float16* k_dst = static_cast<_Float16*>([fix.k_slab contents]);
    _Float16* v_dst = static_cast<_Float16*>([fix.v_slab contents]);
    for (uint32_t t = 0; t < cap; ++t) {
        const uint32_t pg = t >> 5u, toff = t & 31u;
        for (uint32_t h = 0; h < Hkv; ++h) {
            const size_t paged_row = (size_t(pg) * Hkv + h) * 32u + toff;
            const size_t flat_row = size_t(t) * Hkv + h;
            for (uint32_t i = 0; i < Dh; ++i) {
                const _Float16 kh = static_cast<_Float16>(nd(rng)), vh = static_cast<_Float16>(nd(rng));
                k_dst[paged_row * Dh + i] = kh;
                v_dst[paged_row * Dh + i] = vh;
                kf[flat_row * Dh + i] = float(kh);
                vf[flat_row * Dh + i] = float(vh);
            }
        }
    }
    const uint32_t R = d.max_rows;
    id<MTLBuffer> qb = shared_buffer(dev, size_t(R) * Hq * Dh * 4), gb = shared_buffer(dev, size_t(R) * Hq * Dh * 4);
    id<MTLBuffer> ob = shared_buffer(dev, size_t(R) * Hq * Dh * 2);
    id<MTLBuffer> pob = shared_buffer(dev, size_t(32768) * Dh * 2), plb = shared_buffer(dev, size_t(32768) * 4);
    q4m::QsaState st = qsa.new_state();
    st.bkeys = fix.slab_table_buf;

    // CPU reference state.
    std::vector<std::vector<double>> bk_ref;   // block keys
    int fails = 0;
    double worst_bk = 0.0, worst_attn = 0.0;
    size_t rows_checked = 0, rows_equal = 0, tie_swaps = 0;
    uint32_t pos = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const uint32_t M = chunks[ci];
        std::memcpy([(id<MTLBuffer>)qsa.proj() contents], proj.data() + size_t(pos) * PW, size_t(M) * PW * 4);
        const bool sparse = qsa.sparse(pos, M);
        float* qp = static_cast<float*>([qb contents]);
        float* gp = static_cast<float*>([gb contents]);
        for (size_t i = 0; i < size_t(M) * Hq * Dh; ++i) {
            qp[i] = nd(rng);
            gp[i] = nd(rng);
        }
        // M <= 8 rounds alternate between one split and eight (exercises both BK=16 split and single-split paths).
        const uint32_t splits = (M <= 8u && (pos & 1u)) ? 8u : 1u;
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            fix.use_in(enc);
            if (!sparse) {   // the model's dense chunks keep only the key rows: copy them to the key-only layout
                float* pr = static_cast<float*>([(id<MTLBuffer>)qsa.proj() contents]);
                for (uint32_t m = 0; m < M; ++m) std::memmove(pr + size_t(m) * ID, proj.data() + (size_t(pos) + m) * PW + IH * ID, ID * 4);
            }
            qsa.encode_prep(enc, w, st, M, pos, sparse, fix.phys_pt);
            if (sparse) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                qsa.encode_select(enc, st, M, pos, 3, fix.phys_pt);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                qsa.encode_attn(enc, qb, fix.slab_table_buf, fix.phys_pt, gb, splits == 1 ? ob : pob, plb, M, pos, splits);
            }
        });
        // Block keys completed by this chunk.
        for (uint32_t t = pos; t < pos + M; ++t) {
            if (t % CR != CR - 1) continue;
            std::vector<double> v(ID, 0.0);
            for (uint32_t r = 0; r < CR; ++r)
                for (uint32_t i = 0; i < ID; ++i) v[i] += proj[size_t(t + 1 - CR + r) * PW + IH * ID + i];
            for (double& x : v) x /= CR;
            norm_rope(v, kln, d.eps, d.rotary_dim, d.rope_theta, double(t + 1 - CR));
            const float* g = static_cast<const float*>([fix.bk_slab contents]) + size_t(t / CR) * ID;
            double e = 0.0, n = 0.0;
            for (uint32_t i = 0; i < ID; ++i) {
                e += (g[i] - v[i]) * (g[i] - v[i]);
                n += v[i] * v[i];
            }
            worst_bk = std::max(worst_bk, std::sqrt(e / n));
            bk_ref.push_back(v);
        }
        if (sparse) {
            const uint32_t* sel = static_cast<const uint32_t*>([(id<MTLBuffer>)qsa.sel() contents]);
            const uint32_t* cnt = static_cast<const uint32_t*>([(id<MTLBuffer>)qsa.cnt() contents]);
            const uint32_t SS = qsa.sel_stride();
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t t = pos + m, nc = (t + 1) / CR;
                const bool own = (t + 1) % CR != 0;
                // CPU queries and scores.
                std::vector<std::vector<double>> qh(IH, std::vector<double>(ID));
                for (uint32_t h = 0; h < IH; ++h) {
                    for (uint32_t i = 0; i < ID; ++i) qh[h][i] = proj[size_t(t) * PW + h * ID + i];
                    norm_rope(qh[h], qln, d.eps, d.rotary_dim, d.rope_theta, double(t));
                }
                std::vector<double> sc(nc);
                for (uint32_t j = 0; j < nc; ++j) {
                    double s = 0.0;
                    for (uint32_t h = 0; h < IH; ++h) {
                        double dot = 0.0;
                        for (uint32_t i = 0; i < ID; ++i) dot += qh[h][i] * bk_ref[j][i];
                        s += std::max(dot, 0.0);
                    }
                    sc[j] = s / std::sqrt(double(ID));
                }
                std::vector<uint32_t> want;
                if (nc <= d.topk) {
                    want.resize(nc);
                    std::iota(want.begin(), want.end(), 0u);
                } else {
                    std::vector<uint32_t> idx(nc);
                    std::iota(idx.begin(), idx.end(), 0u);
                    std::partial_sort(idx.begin(), idx.begin() + d.topk, idx.end(),
                                      [&](uint32_t a, uint32_t b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
                    want.assign(idx.begin(), idx.begin() + d.topk);
                    std::sort(want.begin(), want.end());
                }
                const uint32_t n_list = cnt[m];
                const uint32_t* row = sel + size_t(m) * SS;
                const uint32_t n_pick = std::min(nc, d.topk);
                if (n_list != n_pick + (own ? 1u : 0u) || (own && row[n_pick] != nc)) {
                    std::printf("FAIL row %u: list length %u, expected %u (own block %s)\n", t, n_list, n_pick + (own ? 1u : 0u),
                                own ? "yes" : "no");
                    ++fails;
                    continue;
                }
                std::vector<uint32_t> got(row, row + n_pick);
                if (!std::is_sorted(got.begin(), got.end())) {
                    std::printf("FAIL row %u: picks not ascending\n", t);
                    ++fails;
                }
                ++rows_checked;
                if (got == want) {
                    ++rows_equal;
                } else {
                    // Every difference must be a near-tie with the threshold.
                    std::vector<uint32_t> only_g, only_w;
                    std::set_difference(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(only_g));
                    std::set_difference(want.begin(), want.end(), got.begin(), got.end(), std::back_inserter(only_w));
                    double thr = 1e30;
                    for (uint32_t j : want) thr = std::min(thr, sc[j]);
                    bool ok = only_g.size() == only_w.size();
                    for (uint32_t j : only_g) ok = ok && j < nc && std::abs(sc[j] - thr) <= 1e-4 * thr;
                    for (uint32_t j : only_w) ok = ok && std::abs(sc[j] - thr) <= 1e-4 * thr;
                    tie_swaps += only_g.size();
                    if (!ok) {
                        std::printf("FAIL row %u: %zu blocks differ beyond float ties (first GPU-only %u score %.6g, threshold %.6g)\n", t,
                                    only_g.size(), only_g.empty() ? 0u : only_g[0], only_g.empty() ? 0.0 : sc[only_g[0]], thr);
                        ++fails;
                    }
                }
                // Attention over the GPU's list, against the kernel's output.
                std::vector<uint32_t> keys;
                for (uint32_t li = 0; li < n_list; ++li)
                    for (uint32_t r = 0; r < CR; ++r)
                        if (row[li] * CR + r <= t) keys.push_back(row[li] * CR + r);
                double e = 0.0, n = 0.0;
                for (uint32_t h = 0; h < Hq; ++h) {
                    const uint32_t g = h / G;
                    const float* q = qp + (size_t(m) * Hq + h) * Dh;
                    std::vector<double> s(keys.size());
                    double mx = -1e300;
                    for (size_t k = 0; k < keys.size(); ++k) {
                        double dot = 0.0;
                        const float* kr = kf.data() + (size_t(keys[k]) * Hkv + g) * Dh;
                        for (uint32_t i = 0; i < Dh; ++i) dot += double(q[i]) * kr[i];
                        s[k] = dot / std::sqrt(double(Dh));
                        mx = std::max(mx, s[k]);
                    }
                    double l = 0.0;
                    for (double& x : s) l += (x = std::exp(x - mx));
                    std::vector<double> o(Dh, 0.0);
                    for (size_t k = 0; k < keys.size(); ++k) {
                        const float* vr = vf.data() + (size_t(keys[k]) * Hkv + g) * Dh;
                        for (uint32_t i = 0; i < Dh; ++i) o[i] += s[k] / l * vr[i];
                    }
                    std::vector<double> gpu(Dh);
                    if (splits == 1) {
                        for (uint32_t i = 0; i < Dh; ++i) gpu[i] = double(static_cast<const _Float16*>([ob contents])[(size_t(m) * Hq + h) * Dh + i]);
                    } else {   // combine the split partials by their base-2 LSE, then gate
                        const float* lse = static_cast<const float*>([plb contents]) + (size_t(m) * Hq + h) * splits;
                        double lm = -1e300;
                        for (uint32_t sp = 0; sp < splits; ++sp)
                            if (std::isfinite(lse[sp])) lm = std::max(lm, double(lse[sp]));
                        double ws = 0.0;
                        std::fill(gpu.begin(), gpu.end(), 0.0);
                        for (uint32_t sp = 0; sp < splits; ++sp) {
                            if (!std::isfinite(lse[sp])) continue;
                            const double wsp = std::exp2(double(lse[sp]) - lm);
                            ws += wsp;
                            const _Float16* po = static_cast<const _Float16*>([pob contents]) + ((size_t(m) * Hq + h) * splits + sp) * Dh;
                            for (uint32_t i = 0; i < Dh; ++i) gpu[i] += wsp * double(po[i]);
                        }
                        for (uint32_t i = 0; i < Dh; ++i) {
                            const double z = gp[(size_t(m) * Hq + h) * Dh + i];
                            gpu[i] = gpu[i] / ws / (1.0 + std::exp(-z));
                        }
                    }
                    for (uint32_t i = 0; i < Dh; ++i) {
                        const double z = gp[(size_t(m) * Hq + h) * Dh + i];
                        const double want_o = o[i] / (1.0 + std::exp(-z));
                        e += (gpu[i] - want_o) * (gpu[i] - want_o);
                        n += want_o * want_o;
                    }
                }
                worst_attn = std::max(worst_attn, std::sqrt(e / n));
            }
        }
        pos += M;
    }
    std::printf("synthetic (%s top-k of few-row calls from %u blocks): %u tokens in %zu chunks; block keys: worst rel L2 %.2e (%zu blocks)\n",
                two_stage ? "two-stage" : "default", d.topk2_min_blocks, T, chunks.size(), worst_bk, bk_ref.size());
    std::printf("selection: %zu rows checked, %zu identical to the CPU top-k, %zu blocks swapped at near-ties\n", rows_checked,
                rows_equal, tie_swaps);
    std::printf("attention over the selection: worst rel L2 %.2e\n", worst_attn);
    if (worst_bk > 1e-4) {
        std::printf("FAIL block keys\n");
        ++fails;
    }
    if (worst_attn > 4e-3) {
        std::printf("FAIL attention\n");
        ++fails;
    }
    if (rows_checked == 0) {
        std::printf("FAIL no row selected\n");
        ++fails;
    }
    std::printf(fails == 0 ? "PASS\n" : "FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}

template <class T>
std::vector<T> read_raw(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    if (n != 0 && bytes != n * sizeof(T)) throw std::runtime_error(path + ": unexpected size " + std::to_string(bytes));
    std::vector<T> v(bytes / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

int model_layer(const std::string& model_dir, const std::string& ref, uint32_t N, int layer, bool time) {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    const std::string P = "model.layers." + std::to_string(layer) + ".self_attn";
    mi::SafetensorsStore st;
    st.load_dir_only(ctx.device(), model_dir, {P + "."}, true, true);
    q4m::BranchDims bd;   // the Qwen4-35B-A3B defaults (config.json text_config)
    q4m::AttnWeights aw = q4m::load_attn(st, P);
    aw.idx = q4m::load_qsa(st, P + ".indexer", bd.qsa_dims);
    const uint32_t D = bd.D, K = bd.qsa_dims.topk, NR = 64;
    const std::string base = ref + "/n" + std::to_string(N) + "_L" + std::to_string(layer);
    const std::vector<float> x = read_raw<float>(base + "_x.f32", size_t(N) * D);
    const std::vector<int32_t> rsel = read_raw<int32_t>(base + "_sel.i32", size_t(NR) * K);
    const std::vector<float> rsc = read_raw<float>(base + "_score.f32", 0);
    const std::vector<float> rout = read_raw<float>(base + "_out.f32", size_t(NR) * D);
    const size_t sw = rsc.size() / NR;
    std::vector<float> outs[2];
    std::vector<std::vector<uint32_t>> picks(NR);
    for (int mode = 0; mode < 2; ++mode) {   // 0: QSA, 1: dense causal attention
        q4m::BranchDims b = bd;
        b.qsa = (mode == 0);
        q4m::Branches br;
        br.init(dev, b, {&aw.q, &aw.k, &aw.v, &aw.o, &aw.idx.proj, &aw.idx.proj_k}, nullptr, ctx.estimated_gpu_cores(),
                ctx.estimated_bandwidth_gbs());
        q4m::KvCache kv = br.new_kv_cache();
        PagedTestFixture fix;
        fix.init(dev, N + 1024, b.Hkv, b.Dh, b.qsa_dims.ID, b.bkeys_f16);
        fix.bind_to(kv);
        id<MTLBuffer> xb = shared_buffer(dev, size_t(b.max_rows) * D * 2), yb = shared_buffer(dev, size_t(b.max_rows) * D * 4);
        for (uint32_t pos = 0; pos < N; pos += b.max_rows) {
            const uint32_t M = std::min(b.max_rows, N - pos);
            _Float16* xp = static_cast<_Float16*>([xb contents]);
            for (size_t i = 0; i < size_t(M) * D; ++i) xp[i] = static_cast<_Float16>(x[size_t(pos) * D + i]);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                fix.use_in(enc);
                br.encode_attn(enc, aw, kv, xb, yb, M, pos, nil, nil, fix.phys_pt);
            });
            if (pos + M == N) {
                const float* y = static_cast<const float*>([yb contents]);
                outs[mode].assign(y + size_t(M - NR) * D, y + size_t(M) * D);
                if (mode == 0) {
                    const uint32_t* sel = static_cast<const uint32_t*>([(id<MTLBuffer>)br.qsa().sel() contents]);
                    for (uint32_t r = 0; r < NR; ++r)
                        picks[r].assign(sel + size_t(M - NR + r) * br.qsa().sel_stride(), sel + size_t(M - NR + r) * br.qsa().sel_stride() + K);
                }
            }
        }
        if (time) {   // decode steps after the prompt (inputs: the prompt's last rows), 8 per command buffer, median of 7
            std::vector<double> t1, t8;
            uint32_t pos = N;
            for (uint32_t M : {1u, 8u}) {
                for (int k = 0; k < 8; ++k) {
                    _Float16* xp = static_cast<_Float16*>([xb contents]);
                    for (size_t i = 0; i < size_t(M) * D; ++i) xp[i] = static_cast<_Float16>(x[size_t(N - 8) * D + i]);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    fix.use_in(enc);
                    for (int r = 0; r < 8; ++r, pos += M) {
                        br.encode_attn(enc, aw, kv, xb, yb, M, pos, nil, nil, fix.phys_pt);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (k > 0) (M == 1 ? t1 : t8).push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / 8.0);
                }
            }
            std::sort(t1.begin(), t1.end());
            std::sort(t8.begin(), t8.end());
            std::printf("  %s attention layer GPU time after %u tokens: M=1 %.4f ms, M=8 %.4f ms\n", mode == 0 ? "QSA  " : "dense", N,
                        t1[t1.size() / 2], t8[t8.size() / 2]);
        }
    }
    size_t equal = 0, beyond = 0;
    double overlap = 0.0, worst_gap = 0.0;
    for (uint32_t r = 0; r < NR; ++r) {
        std::vector<uint32_t> want;
        for (uint32_t k = 0; k < K; ++k)
            if (rsel[size_t(r) * K + k] >= 0) want.push_back(static_cast<uint32_t>(rsel[size_t(r) * K + k]));
        std::vector<uint32_t> got = picks[r], common;
        std::set_intersection(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(common));
        overlap += double(common.size()) / double(want.size());
        if (got == want) {
            ++equal;
            continue;
        }
        double thr = 1e30;
        for (uint32_t j : want) thr = std::min(thr, double(rsc[size_t(r) * sw + j]));
        for (uint32_t j : got) {
            if (std::binary_search(want.begin(), want.end(), j)) continue;
            const double gap = (thr - double(rsc[size_t(r) * sw + j])) / thr;   // how far below the threshold the swapped-in block is
            worst_gap = std::max(worst_gap, gap);
            if (gap > 1e-3) ++beyond;
        }
    }
    overlap /= NR;
    auto rel = [&](const std::vector<float>& a) {
        double e = 0.0, n = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            e += (double(a[i]) - rout[i]) * (double(a[i]) - rout[i]);
            n += double(rout[i]) * rout[i];
        }
        return std::sqrt(e / n);
    };
    const double e_sparse = rel(outs[0]), e_dense = rel(outs[1]);
    std::printf("layer %d, %u tokens, last %u positions:\n", layer, N, NR);
    std::printf("  selection vs mlx-lm f32: %zu/%u rows identical, mean overlap %.4f, worst score gap of a swapped-in block %.2e "
                "(relative to the threshold), %zu swaps beyond 1e-3\n",
                equal, NR, overlap, worst_gap, beyond);
    std::printf("  attention output rel L2 vs mlx-lm f32: QSA %.3e | dense causal %.3e\n", e_sparse, e_dense);
    const bool ok = overlap >= 0.99 && e_sparse * 4.0 <= e_dense;
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}

// GPU time of the QSA steps at context N on random data (no weights): each step repeated `reps` times in one command
// buffer with barriers between, the time per repetition, median of 5 command buffers.
int timing(uint32_t N) {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    QsaDims d, d1;
    d1.topk2_min_blocks = 0xFFFFFFFFu;   // one-stage top-k at every size
    Qsa qsa, qsa1;
    qsa.init(dev, d);
    qsa1.init(dev, d1);
    const uint32_t ID = d.ID, Hq = d.Hq, Hkv = d.Hkv, Dh = d.Dh, R = d.max_rows;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    PagedTestFixture fix;
    fix.init(dev, N + R, Hkv, Dh, ID, d.bkeys_f16);
    q4m::QsaState st = qsa.new_state();
    st.bkeys = fix.slab_table_buf;
    const size_t n_blocks = size_t(fix.npages) * 8u;
    {
        float* bk = static_cast<float*>([fix.bk_slab contents]);
        for (size_t i = 0; i < n_blocks * ID; ++i) bk[i] = nd(rng);
        float* pr = static_cast<float*>([(id<MTLBuffer>)qsa.proj() contents]);
        for (size_t i = 0; i < size_t(R) * (d.IH + 1) * ID; ++i) pr[i] = nd(rng);
    }
    id<MTLBuffer> lnb = shared_buffer(dev, ID * 2);
    for (uint32_t i = 0; i < ID; ++i) static_cast<uint16_t*>([lnb contents])[i] = bf16_bits(1.0f);
    q4m::QsaWeights w;
    w.q_ln.buffer = lnb;
    w.q_ln.dtype = mi::DType::BF16;
    w.q_ln.shape = {int64_t(ID)};
    w.k_ln = w.q_ln;
    for (id<MTLBuffer> b : {fix.k_slab, fix.v_slab})
        for (size_t i = 0; i < [b length] / 2; ++i) static_cast<_Float16*>([b contents])[i] = static_cast<_Float16>(nd(rng));
    id<MTLBuffer> qb = shared_buffer(dev, size_t(R) * Hq * Dh * 4), gb = shared_buffer(dev, size_t(R) * Hq * Dh * 4);
    for (id<MTLBuffer> b : {qb, gb})
        for (size_t i = 0; i < size_t(R) * Hq * Dh; ++i) static_cast<float*>([b contents])[i] = nd(rng);
    id<MTLBuffer> ob = shared_buffer(dev, size_t(32768) * Dh * 2), plb = shared_buffer(dev, size_t(32768) * 4);
    auto time_ms = [&](uint32_t reps, const std::function<void(id<MTLComputeCommandEncoder>)>& fn) {
        std::vector<double> t;
        for (int k = 0; k < 6; ++k) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fix.use_in(enc);
            for (uint32_t r = 0; r < reps; ++r) {
                fn(enc);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (k > 0) t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / reps);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    std::memcpy([(id<MTLBuffer>)qsa1.proj() contents], [(id<MTLBuffer>)qsa.proj() contents], size_t(R) * (d.IH + 1) * ID * 4);
    for (int k = 0; k < 20; ++k)   // warm-up: bring the GPU clock up
        time_ms(2, [&](id<MTLComputeCommandEncoder> e) { qsa.encode_select(e, st, R, N, 3, fix.phys_pt); });
    std::printf("QSA step GPU times at context %u (random data), ms per call:\n", N);
    for (uint32_t M : {1u, 8u, 512u}) {
        const uint32_t reps = M == 512 ? 4 : 50;
        const double prep = time_ms(reps, [&](id<MTLComputeCommandEncoder> e) { qsa.encode_prep(e, w, st, M, N, true, fix.phys_pt); });
        const double sel = time_ms(reps, [&](id<MTLComputeCommandEncoder> e) { qsa.encode_select(e, st, M, N, 3, fix.phys_pt); });
        const double sc = time_ms(reps, [&](id<MTLComputeCommandEncoder> e) { qsa.encode_select(e, st, M, N, 1, fix.phys_pt); });
        const double tk = time_ms(reps, [&](id<MTLComputeCommandEncoder> e) { qsa.encode_select(e, st, M, N, 2, fix.phys_pt); });
        run_cb(queue, [&](id<MTLComputeCommandEncoder> e) {   // qsa1's queries and scores, for its top-k alone
            fix.use_in(e);
            qsa1.encode_prep(e, w, st, M, N, true, fix.phys_pt);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            qsa1.encode_select(e, st, M, N, 1, fix.phys_pt);
        });
        const double tk1 = time_ms(reps, [&](id<MTLComputeCommandEncoder> e) { qsa1.encode_select(e, st, M, N, 2, fix.phys_pt); });
        std::printf("  M=%u: prep %.4f, select %.4f (scores %.4f, top-k %.4f; one-stage top-k %.4f), attention", M, prep, sel, sc, tk, tk1);
        for (uint32_t sp : {1u, 4u, 8u, 16u, 32u}) {
            if (M * Hq * sp > 32768) continue;
            const double at = time_ms(reps, [&](id<MTLComputeCommandEncoder> e) { qsa.encode_attn(e, qb, fix.slab_table_buf, fix.phys_pt, gb, ob, plb, M, N, sp); });
            std::printf(" | %u split%s %.4f", sp, sp == 1 ? "" : "s", at);
        }
        std::printf("\n");
    }
    // The two-stage top-k against the one-stage one on the same queries and block keys: random keys, then every key equal
    // (all scores tie: the lowest blocks win).
    int fails = 0;
    for (int dup = 0; dup < 2; ++dup) {
        if (dup == 1) {
            float* bk = static_cast<float*>([fix.bk_slab contents]);
            for (size_t b = 1; b < n_blocks; ++b) std::memcpy(bk + b * ID, bk, ID * 4);
        }
        for (uint32_t M : {1u, 8u}) {
            std::vector<uint32_t> lists[2];
            for (int k = 0; k < 2; ++k) {
                Qsa& qq = k == 0 ? qsa : qsa1;
                run_cb(queue, [&](id<MTLComputeCommandEncoder> e) {
                    fix.use_in(e);
                    qq.encode_prep(e, w, st, M, N, true, fix.phys_pt);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    qq.encode_select(e, st, M, N, 3, fix.phys_pt);
                });
                const uint32_t* sel = static_cast<const uint32_t*>([(id<MTLBuffer>)qq.sel() contents]);
                const uint32_t* cnt = static_cast<const uint32_t*>([(id<MTLBuffer>)qq.cnt() contents]);
                for (uint32_t m = 0; m < M; ++m) {
                    lists[k].push_back(cnt[m]);
                    lists[k].insert(lists[k].end(), sel + size_t(m) * qq.sel_stride(), sel + size_t(m) * qq.sel_stride() + cnt[m]);
                }
            }
            const bool same = lists[0] == lists[1];
            std::printf("  %s keys, M=%u: two-stage selection %s the one-stage one\n", dup ? "equal" : "random", M,
                        same ? "identical to" : "DIFFERS from");
            fails += same ? 0 : 1;
        }
    }
    std::printf(fails == 0 ? "PASS\n" : "FAIL\n");
    return fails == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            std::vector<std::string> a(argv + 1, argv + argc);
            if (a.size() == 1 && a[0] == "--synthetic") return synthetic(false) | synthetic(true);
            if (a.size() == 2 && a[0] == "--time") return timing(static_cast<uint32_t>(std::stoul(a[1])));
            std::string model, ref;
            uint32_t n = 0;
            int layer = -1;
            bool time = false;
            for (size_t i = 0; i + 1 < a.size(); i += 2) {
                if (a[i] == "--model") model = a[i + 1];
                else if (a[i] == "--ref") ref = a[i + 1];
                else if (a[i] == "--n") n = static_cast<uint32_t>(std::stoul(a[i + 1]));
                else if (a[i] == "--layer") layer = std::stoi(a[i + 1]);
                else if (a[i] == "--time-decode") time = a[i + 1] == "1";
            }
            if (model.empty() || ref.empty() || n == 0 || layer < 0) {
                std::fprintf(stderr, "usage: %s --synthetic | --time N | --model DIR --ref DIR --n N --layer L [--time-decode 1]\n",
                             argv[0]);
                return 2;
            }
            return model_layer(model, ref, n, layer, time);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "test_qwen4_qsa: %s\n", e.what());
            return 1;
        }
    }
}
