// Qwen4 hyper-connection residual (src/models/qwen4/qwen4_hc.mm) against the mlx-lm reference activations.
//
// Loads only the hyper-connection weights of layers 0, 3 and 39 and of the final mixer. Inputs are the f32 reference
// activations of prompt p_chat; every output is compared with the f32 reference (refdump_f32), and the mlx-lm bf16 run
// (refdump) is compared with the same f32 tensor: the engine's error must not exceed the bf16 run's (max abs and
// relative L2). Rows: the 31 p_chat tokens, the dec0 and dec1 decode tokens, then p_chat rows 0..3 again (M = 37).
//
// Build (from the repository root):
//   cmake --build build --target test_qwen4_hc
// Run:
//   ./test_qwen4_hc MODEL_DIR REFDUMP_F32_DIR REFDUMP_BF16_DIR [--time]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "qwen4_parts.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint32_t D = 2048, HC = 4, KH = HC * D, P_ROWS = 31, M37 = 37;

int g_pass = 0, g_fail = 0;
std::string g_f32, g_bf16;
id<MTLDevice> g_dev;
id<MTLCommandQueue> g_q;

std::vector<float> read_f32(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("missing " + path);
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
    if (static_cast<size_t>(f.gcount()) != n * 4) throw std::runtime_error("short read " + path);
    return v;
}

// The 37 test rows of a per-token tensor of `width` floats.
std::vector<float> rows37(const std::string& dir, const std::string& key, uint32_t width) {
    const std::string base = dir + "/p_chat/";
    std::vector<float> p = read_f32(base + key + ".f32", size_t(P_ROWS) * width);
    std::vector<float> d0 = read_f32(base + "dec0." + key + ".f32", width);
    std::vector<float> d1 = read_f32(base + "dec1." + key + ".f32", width);
    std::vector<float> out(p);
    out.insert(out.end(), d0.begin(), d0.end());
    out.insert(out.end(), d1.begin(), d1.end());
    out.insert(out.end(), p.begin(), p.begin() + 4 * width);
    return out;
}

struct Err { double max_abs = 0, rel_l2 = 0; };
Err err(const std::vector<float>& a, const std::vector<float>& ref) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
        mx = std::max(mx, std::fabs(d));
    }
    return {mx, std::sqrt(num / std::max(den, 1e-300))};
}

// Checks the engine against the f32 reference and against the bf16 run's error on the same tensor.
void report(const std::string& what, const std::vector<float>& got, const std::vector<float>& ref, const std::vector<float>* bf16) {
    const Err e = err(got, ref);
    bool ok = std::isfinite(e.max_abs) && std::isfinite(e.rel_l2);
    if (bf16 != nullptr) {
        const Err b = err(*bf16, ref);
        ok = ok && e.max_abs <= b.max_abs && e.rel_l2 <= b.rel_l2;
        std::printf("  %-44s engine max_abs %.3e rel_l2 %.3e | mlx bf16 max_abs %.3e rel_l2 %.3e  %s\n", what.c_str(), e.max_abs,
                    e.rel_l2, b.max_abs, b.rel_l2, ok ? "ok" : "FAIL");
    } else {
        std::printf("  %-44s engine max_abs %.3e rel_l2 %.3e  %s\n", what.c_str(), e.max_abs, e.rel_l2, ok ? "ok" : "FAIL");
    }
    (ok ? g_pass : g_fail)++;
}

// With HC_DUMP_DIR set, engine outputs are written there as raw float32 (for offline analysis).
void dump(const std::string& name, const std::vector<float>& v) {
    const char* dir = std::getenv("HC_DUMP_DIR");
    if (dir == nullptr) return;
    std::ofstream f(std::string(dir) + "/" + name + ".f32", std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
}

void expect_close(const std::string& what, const std::vector<float>& a, const std::vector<float>& b, double tol_rel) {
    const Err e = err(a, b);
    const bool ok = e.rel_l2 <= tol_rel;
    std::printf("  %-44s max_abs %.3e rel_l2 %.3e (tol %.0e)  %s\n", what.c_str(), e.max_abs, e.rel_l2, tol_rel, ok ? "ok" : "FAIL");
    (ok ? g_pass : g_fail)++;
}

id<MTLBuffer> buf_f32(const std::vector<float>& v) {
    return [g_dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
}
id<MTLBuffer> buf_zero(size_t bytes) {
    id<MTLBuffer> b = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    std::memset([b contents], 0, bytes);
    return b;
}
std::vector<float> f32_of(id<MTLBuffer> b, size_t n) {
    const float* p = static_cast<const float*>([b contents]);
    return std::vector<float>(p, p + n);
}
std::vector<float> f32_of_half(id<MTLBuffer> b, size_t n) {
    const __fp16* p = static_cast<const __fp16*>([b contents]);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = float(p[i]);
    return v;
}

bool g_concurrent = false;   // encode into MTLDispatchTypeConcurrent encoders

template <class Fn>
double run(Fn&& fn) {
    id<MTLCommandBuffer> cb = [g_q commandBuffer];
    id<MTLComputeCommandEncoder> enc =
        g_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
    fn(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("command buffer failed");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}

// A copy of the weights in fresh buffers at byte offset `off` (0: 16-byte aligned, selects the aligned library).
q4m::HcWeights aligned_copy(const q4m::HcWeights& w, size_t off = 0) {
    auto cp = [off](const mi::TensorView& t) {
        mi::TensorView o = t;
        id<MTLBuffer> b = [g_dev newBufferWithLength:t.nbytes + off options:MTLResourceStorageModeShared];
        std::memcpy(static_cast<uint8_t*>([b contents]) + off, t.host_ptr, t.nbytes);
        o.buffer = b;
        o.offset = off;
        o.host_ptr = static_cast<const uint8_t*>([b contents]) + off;
        return o;
    };
    q4m::HcWeights a = w;
    a.norm = cp(w.norm);
    for (q4m::Q4W* q : {&a.down, &a.up}) { q->w = cp(q->w); q->s = cp(q->s); q->b = cp(q->b); }
    return a;
}

struct MixOut { std::vector<float> x, inj; };

MixOut mix(q4m::HyperConn& hc, const q4m::HcWeights& w, const std::vector<float>& h, uint32_t M, bool combine) {
    id<MTLBuffer> hb = buf_f32(std::vector<float>(h.begin(), h.begin() + size_t(M) * KH));
    id<MTLBuffer> xb = buf_zero(size_t(M) * D * 2), ib = buf_zero(size_t(M) * HC * 4);
    run([&](id<MTLComputeCommandEncoder> enc) {
        if (combine) hc.encode_mix(enc, w, hb, xb, ib, M);
        else hc.encode_final(enc, w, hb, xb, M);
    });
    return {f32_of_half(xb, size_t(M) * D), f32_of(ib, size_t(M) * HC)};
}

// M rows at a time (the last chunk smaller), concatenated.
MixOut mix_chunks(q4m::HyperConn& hc, const q4m::HcWeights& w, const std::vector<float>& h, uint32_t rows, uint32_t M, bool combine) {
    MixOut out;
    for (uint32_t r0 = 0; r0 < rows; r0 += M) {
        const uint32_t m = std::min(M, rows - r0);
        const std::vector<float> hc_rows(h.begin() + size_t(r0) * KH, h.begin() + size_t(r0 + m) * KH);
        MixOut o = mix(hc, w, hc_rows, m, combine);
        out.x.insert(out.x.end(), o.x.begin(), o.x.end());
        out.inj.insert(out.inj.end(), o.inj.begin(), o.inj.end());
    }
    return out;
}

void test_mix(q4m::HyperConn& hc_mm, q4m::HyperConn& hc_small, const mi::SafetensorsStore& st, int L, const std::string& tag,
              const std::string& prefix) {
    const q4m::HcWeights w = q4m::load_hc(st, prefix);
    const std::string k = "L" + std::to_string(L) + "." + tag;
    const std::vector<float> h = rows37(g_f32, k + ".in", KH);
    const std::vector<float> x_ref = rows37(g_f32, k + ".mixed", D), x_bf = rows37(g_bf16, k + ".mixed", D);
    const std::vector<float> i_ref = rows37(g_f32, k + ".inject", HC), i_bf = rows37(g_bf16, k + ".inject", HC);
    std::printf("%s (%s; down w offset %% 16 = %zu)\n", k.c_str(), prefix.c_str(), w.down.w.offset % 16);
    const MixOut a = mix(hc_mm, w, h, M37, true);
    report(k + ".mixed  M=37 gemm", a.x, x_ref, &x_bf);
    report(k + ".inject M=37 gemm", a.inj, i_ref, &i_bf);
    const MixOut b = mix_chunks(hc_mm, w, h, M37, 1, true);
    dump(k + ".mixed.m37", a.x); dump(k + ".inject.m37", a.inj); dump(k + ".mixed.m1", b.x); dump(k + ".inject.m1", b.inj);
    report(k + ".mixed  M=1 x 37", b.x, x_ref, &x_bf);
    report(k + ".inject M=1 x 37", b.inj, i_ref, &i_bf);
    const MixOut c = mix_chunks(hc_small, w, h, M37, M37, true);   // small path, chunks of 4 rows
    report(k + ".mixed  M=37 gemv (4-row chunks)", c.x, x_ref, &x_bf);
    report(k + ".inject M=37 gemv (4-row chunks)", c.inj, i_ref, &i_bf);
    {   // 64-row tiles: the 37 rows repeated 8 times (rows are independent).
        std::vector<float> h8, x8, x8b, i8, i8b;
        for (int r = 0; r < 8; ++r) {
            h8.insert(h8.end(), h.begin(), h.end());
            x8.insert(x8.end(), x_ref.begin(), x_ref.end()); x8b.insert(x8b.end(), x_bf.begin(), x_bf.end());
            i8.insert(i8.end(), i_ref.begin(), i_ref.end()); i8b.insert(i8b.end(), i_bf.begin(), i_bf.end());
        }
        const MixOut e = mix(hc_mm, w, h8, 8 * M37, true);
        report(k + ".mixed  M=296 gemm (rows x 8)", e.x, x8, &x8b);
        report(k + ".inject M=296 gemm (rows x 8)", e.inj, i8, &i8b);
    }
    for (uint32_t m : {2u, 3u, 5u, 8u, 33u}) {
        const MixOut e = mix_chunks(hc_mm, w, h, M37, m, true);
        expect_close(k + ".mixed  M=" + std::to_string(m) + " chunks vs M=37", e.x, a.x, 2e-3);
    }
    // The aligned library on a 16-byte aligned copy of the weights must give the same result.
    const q4m::HcWeights wa = aligned_copy(w);
    const MixOut a2 = mix(hc_mm, wa, h, M37, true), b2 = mix_chunks(hc_mm, wa, h, M37, 1, true);
    expect_close(k + ".mixed  aligned copy, M=37", a2.x, a.x, std::getenv("MOMETAL_STRICT_MATH") != nullptr ? 0.0 : 1e-4);
    // Under relaxed math (the engine default) the compiler may reassociate the two variants differently.
    const double tol_al = std::getenv("MOMETAL_STRICT_MATH") != nullptr ? 0.0 : 1e-4;
    expect_close(k + ".mixed  aligned copy, M=1", b2.x, b.x, tol_al);
    // dec0 alone (M = 1, the first decode step).
    const std::vector<float> h0(h.begin() + size_t(P_ROWS) * KH, h.begin() + size_t(P_ROWS + 1) * KH);
    const MixOut d = mix(hc_mm, w, h0, 1, true);
    const std::vector<float> xd(x_ref.begin() + size_t(P_ROWS) * D, x_ref.begin() + size_t(P_ROWS + 1) * D);
    const std::vector<float> xdb(x_bf.begin() + size_t(P_ROWS) * D, x_bf.begin() + size_t(P_ROWS + 1) * D);
    report("dec0." + k + ".mixed M=1", d.x, xd, &xdb);
}

void test_inject(q4m::HyperConn& hc, int L, const std::string& branch) {
    const std::string l = "L" + std::to_string(L);
    struct Step { std::string h, y, inj, out; } steps[2] = {
        {l + ".attn_hc.in", l + "." + branch + ".out", l + ".attn_hc.inject", l + ".mlp_hc.in"},
        {l + ".mlp_hc.in", l + ".moe.out", l + ".mlp_hc.inject", l + ".out"}};
    for (const Step& s : steps) {
        const std::vector<float> h = rows37(g_f32, s.h, KH), y = rows37(g_f32, s.y, D), inj = rows37(g_f32, s.inj, HC);
        const std::vector<float> ref = rows37(g_f32, s.out, KH), bf = rows37(g_bf16, s.out, KH);
        for (uint32_t M : {M37, 1u}) {
            std::vector<float> got;
            for (uint32_t r0 = 0; r0 < M37; r0 += M) {
                id<MTLBuffer> hb = buf_f32(std::vector<float>(h.begin() + size_t(r0) * KH, h.begin() + size_t(r0 + M) * KH));
                id<MTLBuffer> yb = buf_f32(std::vector<float>(y.begin() + size_t(r0) * D, y.begin() + size_t(r0 + M) * D));
                id<MTLBuffer> ib = buf_f32(std::vector<float>(inj.begin() + size_t(r0) * HC, inj.begin() + size_t(r0 + M) * HC));
                run([&](id<MTLComputeCommandEncoder> enc) { hc.encode_inject(enc, hb, yb, ib, M); });
                const std::vector<float> o = f32_of(hb, size_t(M) * KH);
                got.insert(got.end(), o.begin(), o.end());
            }
            report(s.out + " = inject(" + s.h.substr(s.h.find('.') + 1) + ") M=" + std::to_string(M), got, ref, &bf);
        }
    }
}

void test_tile(q4m::HyperConn& hc) {
    std::vector<float> e = read_f32(g_f32 + "/p_chat/embed.f32", size_t(P_ROWS) * D);
    std::vector<float> ref = read_f32(g_f32 + "/p_chat/L0.attn_hc.in.f32", size_t(P_ROWS) * KH);
    e.insert(e.end(), e.begin(), e.begin() + 6 * D);
    ref.insert(ref.end(), ref.begin(), ref.begin() + 6 * KH);
    for (uint32_t M : {M37, 1u}) {
        std::vector<float> got;
        for (uint32_t r0 = 0; r0 < M37; r0 += M) {
            id<MTLBuffer> eb = buf_f32(std::vector<float>(e.begin() + size_t(r0) * D, e.begin() + size_t(r0 + M) * D));
            id<MTLBuffer> hb = buf_zero(size_t(M) * KH * 4);
            run([&](id<MTLComputeCommandEncoder> enc) { hc.encode_tile(enc, eb, hb, M); });
            const std::vector<float> o = f32_of(hb, size_t(M) * KH);
            got.insert(got.end(), o.begin(), o.end());
        }
        expect_close("tile(embed) == L0.attn_hc.in M=" + std::to_string(M), got, ref, 0.0);
    }
}

void test_final(q4m::HyperConn& hc_mm, q4m::HyperConn& hc_small, const mi::SafetensorsStore& st) {
    const q4m::HcWeights w = q4m::load_hc(st, "model.hyper_connection_mixer");
    const std::vector<float> h = rows37(g_f32, "final_mixer.in", KH);
    const std::vector<float> ref = rows37(g_f32, "final_mixer.mixed", D), bf = rows37(g_bf16, "final_mixer.mixed", D);
    std::printf("final mixer (down w offset %% 16 = %zu)\n", w.down.w.offset % 16);
    const MixOut a = mix(hc_mm, w, h, M37, false), b = mix_chunks(hc_mm, w, h, M37, 1, false);
    dump("final_mixer.mixed.m37", a.x); dump("final_mixer.mixed.m1", b.x);
    report("final_mixer.mixed M=37 gemm", a.x, ref, &bf);
    report("final_mixer.mixed M=1 x 37", b.x, ref, &bf);
    report("final_mixer.mixed M=37 gemv (4-row chunks)", mix_chunks(hc_small, w, h, M37, M37, false).x, ref, &bf);
}

// A concurrent-dispatch encoder: encode_mix places its own barriers, so every path must match the serial encoder.
void test_concurrent(q4m::HyperConn& hc_mm, q4m::HyperConn& hc_small, const mi::SafetensorsStore& st) {
    const q4m::HcWeights w = q4m::load_hc(st, "model.layers.3.attn_hyper_connection");
    std::vector<float> h = rows37(g_f32, "L3.attn_hc.in", KH);
    std::vector<float> h8;
    for (int r = 0; r < 8; ++r) h8.insert(h8.end(), h.begin(), h.end());
    struct Case { q4m::HyperConn* hc; const std::vector<float>* h; uint32_t M; const char* what; } cases[] = {
        {&hc_mm, &h, 1, "M=1 gemv"}, {&hc_mm, &h, 3, "M=3 gemv"}, {&hc_small, &h, 37, "M=37 gemv (4-row chunks)"},
        {&hc_mm, &h, 9, "M=9 gemm 16-row split-K"}, {&hc_mm, &h, 37, "M=37 gemm 16-row"}, {&hc_mm, &h8, 296, "M=296 gemm 64-row"}};
    for (const Case& c : cases) {
        g_concurrent = false;
        const MixOut a = mix(*c.hc, w, *c.h, c.M, true);
        g_concurrent = true;
        const MixOut b = mix(*c.hc, w, *c.h, c.M, true);
        g_concurrent = false;
        expect_close(std::string("concurrent encoder == serial, mixed ") + c.what, b.x, a.x, 0.0);
        expect_close(std::string("concurrent encoder == serial, inject ") + c.what, b.inj, a.inj, 0.0);
    }
}

// Final mixer on prompt p_300 (input L39.out): M = 300 (64-row tiles, partial last tile) and M = 1 row by row.
void test_final_300(q4m::HyperConn& hc_mm, const mi::SafetensorsStore& st) {
    const q4m::HcWeights w = q4m::load_hc(st, "model.hyper_connection_mixer");
    constexpr uint32_t M = 300;
    const std::vector<float> h = read_f32(g_f32 + "/p_300/L39.out.f32", size_t(M) * KH);
    const std::vector<float> ref = read_f32(g_f32 + "/p_300/final_mixer.mixed.f32", size_t(M) * D);
    const std::vector<float> bf = read_f32(g_bf16 + "/p_300/final_mixer.mixed.f32", size_t(M) * D);
    report("p_300 final_mixer.mixed M=300 gemm", mix(hc_mm, w, h, M, false).x, ref, &bf);
    report("p_300 final_mixer.mixed M=1 x 300", mix_chunks(hc_mm, w, h, M, 1, false).x, ref, &bf);
}

// GPU time per encode_mix call: n_copies calls in one command buffer, each on its own 16-byte aligned copy of the
// weights so that they stream from DRAM as in the model (81 different mixes per token). Median of reps.
double time_mix(q4m::HyperConn& hc, const std::vector<q4m::HcWeights>& ws, uint32_t M, int n_copies, int reps) {
    std::vector<float> h(size_t(M) * KH);
    const std::vector<float> src = rows37(g_f32, "L39.attn_hc.in", KH);
    for (uint32_t m = 0; m < M; ++m) std::copy(src.begin() + size_t(m % M37) * KH, src.begin() + size_t(m % M37 + 1) * KH, h.begin() + size_t(m) * KH);
    id<MTLBuffer> hb = buf_f32(h), xb = buf_zero(size_t(M) * D * 2), ib = buf_zero(size_t(M) * HC * 4);
    run([&](id<MTLComputeCommandEncoder> enc) { hc.encode_mix(enc, ws[0], hb, xb, ib, M); });   // warm-up
    std::vector<double> per;
    for (int r = 0; r < reps; ++r) {
        const double ms = run([&](id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < n_copies; ++i) hc.encode_mix(enc, ws[size_t(i) % ws.size()], hb, xb, ib, M);
        });
        per.push_back(ms * 1e3 / n_copies);
    }
    std::sort(per.begin(), per.end());
    return per[per.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 4) {
            std::fprintf(stderr, "usage: %s MODEL_DIR REFDUMP_F32_DIR REFDUMP_BF16_DIR [--time]\n", argv[0]);
            return 2;
        }
        const std::string model_dir = argv[1];
        g_f32 = argv[2];
        g_bf16 = argv[3];
        const bool timing = argc > 4 && std::string(argv[4]) == "--time";
        mi::MetalContext ctx;
        g_dev = (id<MTLDevice>)ctx.device();
        g_q = (id<MTLCommandQueue>)ctx.queue();
        try {
            mi::SafetensorsStore st;
            std::vector<std::string> pre = {"model.hyper_connection_mixer."};
            for (int L : {0, 3, 39})
                for (const char* t : {"attn", "mlp"}) pre.push_back("model.layers." + std::to_string(L) + "." + t + "_hyper_connection.");
            st.load_dir_only(g_dev, model_dir, pre, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
            std::printf("loaded %zu tensors (%.1f MB mapped)\n", st.tensor_count(), st.total_mapped_bytes() / 1e6);

            q4m::Dims d;
            q4m::HyperConn hc_mm, hc_small;
            const auto t0 = std::chrono::steady_clock::now();
            unsetenv("MOMETAL_HC_SMALL_MAX");
            hc_mm.init(g_dev, d);
            setenv("MOMETAL_HC_SMALL_MAX", "512", 1);
            hc_small.init(g_dev, d);
            unsetenv("MOMETAL_HC_SMALL_MAX");
            std::printf("init (2 x generate + compile): %.0f ms\n",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            test_tile(hc_mm);
            for (int L : {0, 3, 39}) {
                const std::string p = "model.layers." + std::to_string(L);
                test_mix(hc_mm, hc_small, st, L, "attn_hc", p + ".attn_hyper_connection");
                test_mix(hc_mm, hc_small, st, L, "mlp_hc", p + ".mlp_hyper_connection");
                test_inject(hc_mm, L, L % 4 == 3 ? "attn" : "gdn");
            }
            test_final(hc_mm, hc_small, st);
            test_final_300(hc_mm, st);
            test_concurrent(hc_mm, hc_small, st);
            if (timing) {
                const q4m::HcWeights w = q4m::load_hc(st, "model.layers.39.attn_hyper_connection");
                std::vector<q4m::HcWeights> ws;
                for (int i = 0; i < 64; ++i) ws.push_back(aligned_copy(w));
                std::printf("timing: encode_mix GPU time per call, L39 attn_hc weights, 64 aligned copies (us; median of 7)\n");
                for (int i = 0; i < 3; ++i) time_mix(hc_mm, ws, 512, 16, 3);   // GPU clock warm-up
                std::printf("  %5s %10s %16s\n", "M", "default", "GEMV path only");
                for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 8u, 16u, 32u, 37u, 48u, 64u, 128u, 256u, 512u}) {
                    const int n = M <= 64 ? 64 : 16;
                    const double t_def = time_mix(hc_mm, ws, M, n, 7);
                    if (M <= 8) std::printf("  %5u %10.1f %16.1f\n", M, t_def, time_mix(hc_small, ws, M, n, 7));
                    else std::printf("  %5u %10.1f\n", M, t_def);
                }
                std::vector<q4m::HcWeights> wu;
                for (int i = 0; i < 64; ++i) wu.push_back(aligned_copy(w, 15));
                std::printf("  64 copies at byte offset 15 (unaligned library): M=1 %.1f us, M=8 %.1f us, M=512 %.1f us\n",
                            time_mix(hc_mm, wu, 1, 64, 7), time_mix(hc_mm, wu, 8, 64, 7), time_mix(hc_mm, wu, 512, 16, 7));
                std::printf("  64 aligned copies (aligned library), again:  M=1 %.1f us, M=8 %.1f us, M=512 %.1f us\n",
                            time_mix(hc_mm, ws, 1, 64, 7), time_mix(hc_mm, ws, 8, 64, 7), time_mix(hc_mm, ws, 512, 16, 7));
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
        std::printf("%d passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
}
