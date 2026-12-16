// Qwen4 sparse MoE block against the mlx-lm reference activations, plus timing of one layer.
//
// Build (from the repository root; the test compiles src/models/qwen4/qwen4_moe.mm into itself to read the block's
// intermediate buffers through q4m::moe_detail::Core):
//   cmake --build build --target test_qwen4_moe
// Run:
//   test_qwen4_moe --refdir DIR --model DIR [--layers 0,3,21] [--unaligned 0|1] [--iso DIR] [--time 0|1] [--out DIR]
// --refdir names refdump_f32 (with sibling refdump/ for bf16). --iso DIR reads <DIR>/L<i>_bf16_<key>.f32 (optional
// mlx-lm bf16 single-block MoE reference) for a third column; without it the bar is the bf16 dump alone. The bar per
// tensor: max abs and relative L2 against refdump_f32 no larger than mlx-lm bf16's (the smaller of dump and block).
// Exit code 0 when every check passes.
#include "../src/models/qwen4/qwen4_moe.mm"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <vector>

namespace {

std::string g_model;
int g_fail = 0;

template <class T>
std::vector<T> read_raw(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<T> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (static_cast<size_t>(f.gcount()) != n * sizeof(T)) throw std::runtime_error("short read " + path);
    return v;
}

bool file_exists(const std::string& p) { return std::ifstream(p).good(); }

constexpr uint32_t D = 2048, E = 256, K = 8, NROW = 33;   // 31 p_chat rows, then dec0 and dec1

// The reference tensors of one layer for the 33 rows.
struct Ref {
    std::vector<float> in, logits, w, sg, shared, out;
    std::vector<int32_t> idx;
};

Ref load_ref(const std::string& dir, int L) {
    Ref r;
    auto get = [&](const std::string& key, size_t width, auto& dst, const char* ext) {
        using T = typename std::decay_t<decltype(dst)>::value_type;
        auto a = read_raw<T>(dir + "/p_chat/L" + std::to_string(L) + ".moe." + key + ext, 31 * width);
        dst.insert(dst.end(), a.begin(), a.end());
        for (const char* p : {"dec0.", "dec1."}) {
            auto b = read_raw<T>(dir + "/p_chat/" + p + "L" + std::to_string(L) + ".moe." + key + ext, width);
            dst.insert(dst.end(), b.begin(), b.end());
        }
    };
    get("in", D, r.in, ".f32");
    get("router_logits", E, r.logits, ".f32");
    get("idx", K, r.idx, ".i32");
    get("w", K, r.w, ".f32");
    get("shared_gate", 1, r.sg, ".f32");
    get("shared", D, r.shared, ".f32");
    get("out", D, r.out, ".f32");
    return r;
}

// mlx-lm's block in bf16 on the float32 input (moe_iso.py), same keys; empty when absent.
Ref load_iso(const std::string& dir, int L) {
    Ref r;
    if (dir.empty()) return r;
    const std::string p = dir + "/L" + std::to_string(L) + "_bf16_";
    if (!file_exists(p + "out.f32")) return r;
    r.logits = read_raw<float>(p + "router_logits.f32", NROW * E);
    r.idx = read_raw<int32_t>(p + "idx.i32", NROW * K);
    r.w = read_raw<float>(p + "w.f32", NROW * K);
    r.sg = read_raw<float>(p + "shared_gate.f32", NROW);
    r.shared = read_raw<float>(p + "shared.f32", NROW * D);
    r.out = read_raw<float>(p + "out.f32", NROW * D);
    return r;
}

struct Err {
    double max_abs = 0, num = 0, den = 0;
    size_t n = 0;
    void add(double a, double ref) {
        const double e = a - ref;
        max_abs = std::max(max_abs, std::fabs(e));
        num += e * e;
        den += ref * ref;
        ++n;
    }
    double rel() const { return den > 0 ? std::sqrt(num / den) : 0.0; }
};

struct Out {
    std::vector<float> y, logits, w, sg, shared;   // shared: prefill path only
    std::vector<uint32_t> idx;
    double gpu_ms = 0;
};

struct Ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    q4m::moe_detail::Core core;
};

id<MTLBuffer> half_rows(Ctx& c, const std::vector<float>& src, const std::vector<int>& rows) {
    id<MTLBuffer> b = [c.dev newBufferWithLength:rows.size() * D * 2 options:MTLResourceStorageModeShared];
    _Float16* p = static_cast<_Float16*>([b contents]);
    for (size_t m = 0; m < rows.size(); ++m)
        for (uint32_t i = 0; i < D; ++i) p[m * D + i] = static_cast<_Float16>(src[static_cast<size_t>(rows[m]) * D + i]);
    return b;
}

Out run(Ctx& c, const q4m::MoeWeights& w, id<MTLBuffer> x, uint32_t M, int path) {
    id<MTLBuffer> y = [c.dev newBufferWithLength:static_cast<size_t>(M) * D * 4 options:MTLResourceStorageModeShared];
    std::memset([y contents], 0xFF, static_cast<size_t>(M) * D * 4);   // NaN: unwritten outputs show up
    c.core.force_path = path;
    id<MTLCommandBuffer> cb = [c.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    c.core.encode(enc, w, x, y, M);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("command buffer: ") + [[cb.error localizedDescription] UTF8String]);
    Out o;
    o.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    auto cp = [](id<MTLBuffer> b, size_t n, auto& dst) {
        using T = typename std::decay_t<decltype(dst)>::value_type;
        dst.assign(static_cast<const T*>([b contents]), static_cast<const T*>([b contents]) + n);
    };
    cp(y, static_cast<size_t>(M) * D, o.y);
    cp(c.core.logits, static_cast<size_t>(M) * E, o.logits);
    cp(c.core.idx, static_cast<size_t>(M) * K, o.idx);
    cp(c.core.wt, static_cast<size_t>(M) * K, o.w);
    cp(c.core.sg, M, o.sg);
    const bool prefill = (path >= 2) || (path == 0 && M > q4m::MOE_DECODE_MAX_ROWS);
    if (prefill) {
        const _Float16* s = static_cast<const _Float16*>([c.core.slots contents]) + static_cast<size_t>(M) * K * D;
        o.shared.resize(static_cast<size_t>(M) * D);
        for (size_t i = 0; i < o.shared.size(); ++i) o.shared[i] = static_cast<float>(s[i]);
    }
    return o;
}

// Compares engine rows (batch row m holds reference row rows[m]) against the f32 reference, and the mlx bf16 tensors
// (dump and, when present, the isolated block) on the same reference rows.
struct Report {
    std::map<std::string, Err> eng, bf, iso;
    int flips = 0, hard_flips = 0, bf_flips = 0, iso_flips = -1;   // iso_flips -1: no bf16 block files
    double max_flip_gap = 0;
    std::vector<std::string> notes;
};

std::set<int32_t> set_of(const int32_t* p) { return std::set<int32_t>(p, p + K); }

void compare(Report& rep, const Out& o, const std::vector<int>& rows, const Ref& f32, const Ref& bf, const Ref& iso, double logit_tol) {
    std::set<int> seen;
    for (size_t m = 0; m < rows.size(); ++m) {
        const int r = rows[m];
        const bool first = seen.insert(r).second;   // mlx columns once per reference row
        for (uint32_t e = 0; e < E; ++e) {
            rep.eng["logits"].add(o.logits[m * E + e], f32.logits[r * E + e]);
            if (first) rep.bf["logits"].add(bf.logits[r * E + e], f32.logits[r * E + e]);
            if (first && !iso.logits.empty()) rep.iso["logits"].add(iso.logits[r * E + e], f32.logits[r * E + e]);
        }
        // Expert sets; a difference is a near-tie flip when every swapped expert's f32 logit is within logit_tol of
        // the boundary between the K-th and (K+1)-th largest f32 logits.
        std::vector<float> lg(f32.logits.begin() + r * E, f32.logits.begin() + (r + 1) * E);
        std::vector<float> srt = lg;
        std::sort(srt.begin(), srt.end(), std::greater<float>());
        const double boundary = 0.5 * (srt[K - 1] + srt[K]);
        std::vector<int32_t> eidx(o.idx.begin() + m * K, o.idx.begin() + (m + 1) * K);
        const std::set<int32_t> se(eidx.begin(), eidx.end()), sr = set_of(&f32.idx[r * K]);
        bool sets_equal = (se == sr);
        if (!sets_equal) {
            ++rep.flips;
            double gap = 0;
            for (int32_t x : se) if (!sr.count(x)) gap = std::max(gap, std::fabs(lg[x] - boundary));
            for (int32_t x : sr) if (!se.count(x)) gap = std::max(gap, std::fabs(lg[x] - boundary));
            rep.max_flip_gap = std::max(rep.max_flip_gap, gap);
            if (gap > logit_tol) ++rep.hard_flips;
        }
        if (first && set_of(&bf.idx[r * K]) != sr) ++rep.bf_flips;
        if (first && !iso.idx.empty()) rep.iso_flips = std::max(rep.iso_flips, 0) + (set_of(&iso.idx[r * K]) != sr ? 1 : 0);
        if (sets_equal) {
            for (uint32_t k = 0; k < K; ++k) rep.eng["w"].add(o.w[m * K + k], f32.w[r * K + k]);
        }
        if (first && set_of(&bf.idx[r * K]) == sr)
            for (uint32_t k = 0; k < K; ++k) rep.bf["w"].add(bf.w[r * K + k], f32.w[r * K + k]);
        if (first && !iso.idx.empty() && set_of(&iso.idx[r * K]) == sr)
            for (uint32_t k = 0; k < K; ++k) rep.iso["w"].add(iso.w[r * K + k], f32.w[r * K + k]);
        rep.eng["shared_gate"].add(o.sg[m], f32.sg[r]);
        if (first) rep.bf["shared_gate"].add(bf.sg[r], f32.sg[r]);
        if (first && !iso.sg.empty()) rep.iso["shared_gate"].add(iso.sg[r], f32.sg[r]);
        for (uint32_t i = 0; i < D; ++i) {
            if (!o.shared.empty()) rep.eng["shared"].add(o.shared[m * D + i], f32.shared[r * D + i]);
            if (first) rep.bf["shared"].add(bf.shared[r * D + i], f32.shared[r * D + i]);
            if (first && !iso.shared.empty()) rep.iso["shared"].add(iso.shared[r * D + i], f32.shared[r * D + i]);
            rep.eng["out"].add(o.y[m * D + i], f32.out[r * D + i]);
            if (first) rep.bf["out"].add(bf.out[r * D + i], f32.out[r * D + i]);
            if (first && !iso.out.empty()) rep.iso["out"].add(iso.out[r * D + i], f32.out[r * D + i]);
            if (sets_equal) rep.eng["out(no flip rows)"].add(o.y[m * D + i], f32.out[r * D + i]);
        }
    }
}

void print_report(const std::string& title, const Report& rep, bool require_shared) {
    std::printf("  %s\n", title.c_str());
    std::printf("    %-18s %12s %12s | %12s %12s | %12s %12s | %s\n", "tensor", "eng maxabs", "eng relL2", "bf16dump max", "bf16dump rel",
                "bf16blk max", "bf16blk rel", "verdict");
    for (const char* key : {"logits", "w", "shared_gate", "shared", "out", "out(no flip rows)"}) {
        auto it = rep.eng.find(key);
        if (it == rep.eng.end() || it->second.n == 0) {
            if (std::strcmp(key, "shared") == 0 && require_shared) { std::printf("    shared: not produced\n"); ++g_fail; }
            continue;
        }
        const Err& e = it->second;
        const std::string bkey = std::strcmp(key, "out(no flip rows)") == 0 ? "out" : key;
        const Err& b = rep.bf.count(bkey) ? rep.bf.at(bkey) : Err{};
        const Err* s = rep.iso.count(bkey) ? &rep.iso.at(bkey) : nullptr;
        // The bar: no larger than mlx-lm's bf16 error on the same tensor (the isolated block when available, which is
        // the tighter of the two, else the dump).
        const double bar_max = s ? std::min(s->max_abs, b.max_abs) : b.max_abs, bar_rel = s ? std::min(s->rel(), b.rel()) : b.rel();
        const bool ok = e.max_abs <= bar_max && e.rel() <= bar_rel;
        if (!ok) ++g_fail;
        std::printf("    %-18s %12.3e %12.3e | %12.3e %12.3e | %12s %12s | %s\n", key, e.max_abs, e.rel(), b.max_abs, b.rel(),
                    s ? std::to_string(s->max_abs).c_str() : "-", s ? std::to_string(s->rel()).c_str() : "-", ok ? "ok" : "FAIL");
    }
    std::printf("    expert sets: %d rows differ from f32 (%d beyond the near-tie tolerance, largest gap %.3e); mlx bf16 dump: %d rows; "
                "bf16 block: %s rows\n",
                rep.flips, rep.hard_flips, rep.max_flip_gap, rep.bf_flips, rep.iso_flips < 0 ? "-" : std::to_string(rep.iso_flips).c_str());
    if (rep.hard_flips) ++g_fail;
}

std::vector<int> iota_rows(int n, int mod) {
    std::vector<int> r(n);
    for (int i = 0; i < n; ++i) r[i] = i % mod;
    return r;
}

void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
}

// Bytes of weights a call reads at least once: router, shared expert gate, shared expert, and each distinct expert.
double active_bytes(const Out& o, uint32_t M) {
    std::set<uint32_t> ex(o.idx.begin(), o.idx.begin() + static_cast<size_t>(M) * K);
    const double expert = 3.0 * (512.0 * 2048 / 2 + 2.0 * 512 * 32 * 2);   // gate, up, down: words + scales + biases
    return 256.0 * 2048 * 2 + (2048 / 2 + 32 * 4) + expert * (ex.size() + 1);
}

int run_synthetic_moe() {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();
    if (dev == nil || q == nil) return 1;

    q4m::Dims d{};
    d.D = 1024u; d.HC = 4u; d.R = 64u; d.E = 64u; d.K = 4u; d.I = 128u; d.SI = 128u; d.max_rows = 32u;
    q4m::Moe moe;
    moe.init(dev, d);

    uint64_t rng = 0x40E123456789ABCDull;
    auto sm64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    auto f2bf = [](float x) -> uint16_t {
        uint32_t u = 0u; std::memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16u) & 1u);
        return static_cast<uint16_t>(u >> 16u);
    };
    auto bf2f = [](uint16_t b) -> float {
        uint32_t u = uint32_t(b) << 16u; float f = 0.0f; std::memcpy(&f, &u, 4); return f;
    };
    auto mk_sh = [&](size_t bytes) { return [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared]; };
    auto mk_q4 = [&](uint32_t E_cnt, uint32_t N, uint32_t K, float smag) -> q4m::Q4W {
        const size_t lead = E_cnt ? size_t(E_cnt) : 1u;
        const size_t nw = lead * N * (K / 8u), ng = lead * N * (K / 64u);
        id<MTLBuffer> bw = mk_sh(nw * 4u), bs = mk_sh(ng * 2u), bb = mk_sh(ng * 2u);
        uint32_t* wp = static_cast<uint32_t*>([bw contents]);
        uint16_t* sp = static_cast<uint16_t*>([bs contents]);
        uint16_t* bp = static_cast<uint16_t*>([bb contents]);
        for (size_t i = 0; i < nw; ++i) wp[i] = static_cast<uint32_t>(sm64());
        for (size_t i = 0; i < ng; ++i) {
            const float sc = smag * (0.5f + static_cast<float>(sm64() & 0xFFFFu) / 65535.0f);
            sp[i] = f2bf(sc);
            bp[i] = f2bf(-7.5f * bf2f(sp[i]));
        }
        q4m::Q4W w{}; w.experts = E_cnt; w.out = N; w.in = K;
        std::vector<int64_t> wsh = E_cnt ? std::vector<int64_t>{int64_t(E_cnt), int64_t(N), int64_t(K / 8u)} : std::vector<int64_t>{int64_t(N), int64_t(K / 8u)};
        std::vector<int64_t> ssh = E_cnt ? std::vector<int64_t>{int64_t(E_cnt), int64_t(N), int64_t(K / 64u)} : std::vector<int64_t>{int64_t(N), int64_t(K / 64u)};
        auto mk_tv = [](id<MTLBuffer> buf, size_t nbytes, mi::DType dt, std::vector<int64_t> sh) {
            mi::TensorView t{};
            t.buffer = buf; t.offset = 0; t.nbytes = nbytes;
            t.host_ptr = static_cast<const uint8_t*>([buf contents]);
            t.dtype = dt; t.shape = std::move(sh);
            return t;
        };
        w.w = mk_tv(bw, nw * 4u, mi::DType::U32, wsh);
        w.s = mk_tv(bs, ng * 2u, mi::DType::BF16, ssh);
        w.b = mk_tv(bb, ng * 2u, mi::DType::BF16, ssh);
        return w;
    };

    q4m::MoeWeights mw{};
    id<MTLBuffer> brout = mk_sh(size_t(d.E) * d.D * 2u);
    uint16_t* rp = static_cast<uint16_t*>([brout contents]);
    for (size_t i = 0; i < size_t(d.E) * d.D; ++i) rp[i] = f2bf((-0.1f + 0.2f * (static_cast<float>(sm64() & 0xFFFFu) / 65535.0f)));
    mw.router.buffer = brout; mw.router.offset = 0; mw.router.nbytes = size_t(d.E) * d.D * 2u;
    mw.router.host_ptr = static_cast<const uint8_t*>([brout contents]);
    mw.router.dtype = mi::DType::BF16; mw.router.shape = {int64_t(d.E), int64_t(d.D)};
    mw.gate = mk_q4(d.E, d.I, d.D, 0.01f);
    mw.up   = mk_q4(d.E, d.I, d.D, 0.01f);
    mw.down = mk_q4(d.E, d.D, d.I, 0.01f);
    mw.sh_gate   = mk_q4(0u, d.SI, d.D, 0.01f);
    mw.sh_up     = mk_q4(0u, d.SI, d.D, 0.01f);
    mw.sh_down   = mk_q4(0u, d.D, d.SI, 0.01f);
    mw.sh_router = mk_q4(0u, 1u, d.D, 0.02f);

    id<MTLBuffer> bx = mk_sh(16u * d.D * 2u);
    id<MTLBuffer> by = mk_sh(16u * d.D * 4u);
    id<MTLBuffer> by_inj = mk_sh(16u * d.D * 4u);
    id<MTLBuffer> bh = mk_sh(16u * d.HC * d.D * 4u);
    id<MTLBuffer> binj = mk_sh(16u * d.HC * 4u);
    id<MTLBuffer> bidx_copy = mk_sh(16u * d.K * 4u);
    __fp16* xp = static_cast<__fp16*>([bx contents]);
    for (uint32_t i = 0; i < 16u * d.D; ++i) xp[i] = static_cast<__fp16>(-0.5f + static_cast<float>(sm64() & 0xFFFFu) / 65535.0f);
    float* ip = static_cast<float*>([binj contents]);
    for (uint32_t i = 0; i < 16u * d.HC; ++i) ip[i] = 0.5f + static_cast<float>(sm64() & 255u) / 255.0f;

    int fails = 0;
    for (uint32_t M : {1u, 4u, 8u, 16u}) {
        std::vector<float> h0(size_t(M) * d.HC * d.D, 0.25f);
        std::memcpy([bh contents], h0.data(), h0.size() * 4u);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        moe.encode(enc, mw, bx, by, M);
        const bool used_inj = moe.encode_inject(enc, mw, bx, by_inj, bh, binj, M);
        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(id<MTLBuffer>)moe.idx_buf() sourceOffset:0 toBuffer:bidx_copy destinationOffset:0 size:size_t(M) * d.K * 4u];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mi::MetalContext::check_command_buffer(cb, "test_qwen4_moe synthetic");

        // Compare top-K expert IDs and E_uniq(M) against CPU router argmax
        std::set<uint32_t> gpu_eu, cpu_eu;
        const uint32_t* gidx = static_cast<const uint32_t*>([bidx_copy contents]);
        bool idx_ok = true;
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<std::pair<float, uint32_t>> sc(d.E);
            for (uint32_t e = 0; e < d.E; ++e) {
                double acc = 0.0;
                for (uint32_t k = 0; k < d.D; ++k) acc += double(float(xp[m * d.D + k])) * double(bf2f(rp[e * d.D + k]));
                sc[e] = {float(acc), e};
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            std::vector<uint32_t> topk(d.K);
            for (uint32_t j = 0; j < d.K; ++j) { topk[j] = sc[j].second; cpu_eu.insert(sc[j].second); }
            std::sort(topk.begin(), topk.end());
            for (uint32_t j = 0; j < d.K; ++j) {
                gpu_eu.insert(gidx[m * d.K + j]);
                if (gidx[m * d.K + j] != topk[j]) idx_ok = false;
            }
        }
        // Check encode_inject vs encode + h inject parity
        double max_y = 0.0, max_h = 0.0;
        const float* yf = static_cast<const float*>([by contents]);
        const float* yif = static_cast<const float*>([by_inj contents]);
        const float* hf = static_cast<const float*>([bh contents]);
        for (uint32_t i = 0; i < M * d.D; ++i) {
            if (!std::isfinite(yf[i])) max_y = INFINITY;
            if (used_inj) max_y = std::max(max_y, std::fabs(double(yf[i]) - yif[i]));
        }
        if (used_inj) {
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t s = 0; s < d.HC; ++s)
                    for (uint32_t k = 0; k < d.D; ++k) {
                        const double ref = 0.25 + double(ip[m * d.HC + s]) * double(yf[m * d.D + k]);
                        max_h = std::max(max_h, std::fabs(double(hf[(m * d.HC + s) * d.D + k]) - ref));
                    }
        }
        const bool ok = idx_ok && gpu_eu == cpu_eu && used_inj && max_y < 1e-4 && max_h < 1e-4;
        std::printf("  %s M=%2u E_uniq=%zu/%u (cpu=%zu) inj=%d max_y=%.2e max_h=%.2e\n",
                    ok ? "ok  " : "FAIL", M, gpu_eu.size(), M * d.K, cpu_eu.size(), used_inj ? 1 : 0, max_y, max_h);
        if (!ok) ++fails;
    }
    std::printf("test_qwen4_moe synthetic: %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc == 1 || (argc == 2 && (std::strcmp(argv[1], "--synthetic") == 0 || std::strcmp(argv[1], "synthetic") == 0))) {
            try {
                return run_synthetic_moe();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FAIL: %s\n", e.what());
                return 1;
            }
        }
        std::string refdir, bfdir, isodir;
        std::string outdir = (std::filesystem::temp_directory_path() / "mometal_test_qwen4_moe").string();
        std::vector<int> layers = {0, 3, 21};
        bool unaligned = true, timing = true;
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string a = argv[i], v = argv[i + 1];
            if (a == "--refdir") refdir = v;
            else if (a == "--model") g_model = v;
            else if (a == "--unaligned") unaligned = (v != "0");
            else if (a == "--iso") isodir = v;
            else if (a == "--time") timing = (v != "0");
            else if (a == "--out") outdir = v;
            else if (a == "--layers") {
                layers.clear();
                std::stringstream ss(v);
                for (std::string t; std::getline(ss, t, ',');) layers.push_back(std::stoi(t));
            }
        }
        if (refdir.empty() || g_model.empty()) {
            std::fprintf(stderr, "usage: %s --refdir REFDUMP_F32 --model MODEL_DIR [--layers 0,3,21] [--iso DIR] [--time 0|1] [--out DIR]\n", argv[0]);
            return 2;
        }
        if (bfdir.empty()) bfdir = refdir.substr(0, refdir.rfind('/')) + "/refdump";
        {
            std::error_code dir_ec;
            std::filesystem::create_directories(outdir, dir_ec);
        }

        mi::MetalContext ctx;
        Ctx c;
        c.dev = (id<MTLDevice>)ctx.device();
        c.q = (id<MTLCommandQueue>)ctx.queue();
        q4m::Dims dims;   // the Qwen4-35B-A3B defaults, max_rows 512
        const auto t0 = std::chrono::steady_clock::now();
        c.core.init(c.dev, dims);
        const double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("init (specialize %d offline TFC kernels, allocate scratch): %.1f ms\n", q4m::MOE_COUNT, init_ms);
        std::printf("weights loaded with allow_unaligned_q4/bf16 = %d (the engine's setting is 1)\n", unaligned ? 1 : 0);

        std::unique_ptr<mi::SafetensorsStore> st;
        q4m::MoeWeights w;
        Ref f32, bf;
        for (int L : layers) {
            st = std::make_unique<mi::SafetensorsStore>();   // one layer's mlp at a time
            const std::string pre = "model.layers." + std::to_string(L) + ".mlp";
            st->load_dir_only(c.dev, g_model, {pre + "."}, true, unaligned, unaligned);
            w = q4m::load_moe(*st, pre);
            f32 = load_ref(refdir, L);
            bf = load_ref(bfdir, L);
            const Ref iso = load_iso(isodir, L);
            std::printf("\nlayer %d  (weight offset %% 16: router %zu, gate %zu, up %zu, down %zu, sh_gate %zu, sh_up %zu, sh_down %zu; "
                        "kernels: router %s, gate/up %s, down %s)%s\n",
                        L, w.router.offset % 16, w.gate.w.offset % 16, w.up.w.offset % 16, w.down.w.offset % 16, w.sh_gate.w.offset % 16,
                        w.sh_up.w.offset % 16, w.sh_down.w.offset % 16, w.router.offset % 16 ? "U" : "A16",
                        q4m::moe_detail::Core::a16({&w.gate.w, &w.up.w, &w.sh_gate.w, &w.sh_up.w}) ? "A16" : "U",
                        q4m::moe_detail::Core::a16({&w.down.w, &w.sh_down.w}) ? "A16" : "U", iso.out.empty() ? "  [no bf16 block file]" : "");

            // Prefill path: the 31 p_chat rows; 37 rows (31 + dec0 + dec1 + rows 0..3 again); 512 rows (the 33 cycled).
            const std::vector<int> r31 = iota_rows(31, 31), r37 = iota_rows(37, NROW), r512 = iota_rows(512, NROW);
            const double tol = 2e-3;
            Out o37;
            for (int path : {2, 4, 3}) {   // tiled (simdgroup-matrix; 32- and 64-row work items) and grouped GEMV prefill paths
                const std::string pn = path == 2 ? "tiled prefill path" : (path == 4 ? "tiled prefill path, 64-row items" : "grouped GEMV prefill path");
                {
                    Report rep;
                    const Out o = run(c, w, half_rows(c, f32.in, r31), 31, path);
                    compare(rep, o, r31, f32, bf, iso, tol);
                    print_report(pn + ", M = 31 (p_chat)", rep, true);
                }
                {
                    Report rep;
                    id<MTLBuffer> x = half_rows(c, f32.in, r37);
                    const Out o = run(c, w, x, 37, path);
                    compare(rep, o, r37, f32, bf, iso, tol);
                    print_report(pn + ", M = 37 (31 p_chat + dec0 + dec1 + rows 0..3)", rep, true);
                    const Out again = run(c, w, x, 37, path);
                    const bool same = std::memcmp(again.y.data(), o.y.data(), o.y.size() * 4) == 0;
                    bool dup = true;
                    for (int m = 33; m < 37; ++m) dup = dup && std::memcmp(&o.y[m * D], &o.y[(m - 33) * D], D * 4) == 0;
                    std::printf("    determinism: rerun bitwise equal %s; repeated rows 33..36 equal rows 0..3 %s\n", same ? "yes" : "NO", dup ? "yes" : "NO");
                    if (!same || !dup) ++g_fail;
                    if (path == 2) o37 = o;
                    write_f32(outdir + "/L" + std::to_string(L) + (path == 2 ? "_tiled37_out.f32" : (path == 4 ? "_tiled64_37_out.f32" : "_gemv37_out.f32")), o.y);
                }
                {
                    Report rep;
                    const Out o = run(c, w, half_rows(c, f32.in, r512), 512, path);
                    compare(rep, o, r512, f32, bf, iso, tol);
                    print_report(pn + ", M = 512 (the 33 rows cycled; experts get up to 512 rows)", rep, true);
                    bool dup = true;
                    for (int m = NROW; m < 512; ++m) dup = dup && std::memcmp(&o.y[m * D], &o.y[(m % NROW) * D], D * 4) == 0;
                    std::printf("    determinism: every repeated row bitwise equal to its first copy %s\n", dup ? "yes" : "NO");
                    if (!dup) ++g_fail;
                }
            }
            // Decode path: each of the 33 rows alone (M = 1), and 8 rows at once.
            Out dec;
            {
                Report rep;
                for (int r = 0; r < static_cast<int>(NROW); ++r) {
                    const Out o = run(c, w, half_rows(c, f32.in, {r}), 1, 0);
                    dec.y.insert(dec.y.end(), o.y.begin(), o.y.end());
                    dec.logits.insert(dec.logits.end(), o.logits.begin(), o.logits.end());
                    dec.idx.insert(dec.idx.end(), o.idx.begin(), o.idx.end());
                    dec.w.insert(dec.w.end(), o.w.begin(), o.w.end());
                    dec.sg.insert(dec.sg.end(), o.sg.begin(), o.sg.end());
                }
                compare(rep, dec, iota_rows(NROW, NROW), f32, bf, iso, tol);
                print_report("decode path, M = 1, row by row (31 p_chat rows, dec0, dec1)", rep, false);
                Report rd;   // dec0 and dec1 alone
                Out d01;
                for (int r : {31, 32}) {
                    d01.y.insert(d01.y.end(), dec.y.begin() + r * D, dec.y.begin() + (r + 1) * D);
                    d01.logits.insert(d01.logits.end(), dec.logits.begin() + r * E, dec.logits.begin() + (r + 1) * E);
                    d01.idx.insert(d01.idx.end(), dec.idx.begin() + r * K, dec.idx.begin() + (r + 1) * K);
                    d01.w.insert(d01.w.end(), dec.w.begin() + r * K, dec.w.begin() + (r + 1) * K);
                    d01.sg.push_back(dec.sg[r]);
                }
                compare(rd, d01, {31, 32}, f32, bf, iso, tol);
                print_report("decode path, M = 1, dec0.* and dec1.* only", rd, false);
                write_f32(outdir + "/L" + std::to_string(L) + "_decode1_out.f32", dec.y);
            }
            {
                const std::vector<int> r8 = {0, 5, 10, 15, 20, 25, 31, 32};
                id<MTLBuffer> x = half_rows(c, f32.in, r8);
                Report rd, rp, rv;
                const Out od = run(c, w, x, 8, 1), op = run(c, w, x, 8, 2), ov = run(c, w, x, 8, 3);
                compare(rd, od, r8, f32, bf, iso, tol);
                compare(rp, op, r8, f32, bf, iso, tol);
                compare(rv, ov, r8, f32, bf, iso, tol);
                print_report("decode path, M = 8", rd, false);
                print_report("tiled prefill path forced, M = 8", rp, true);
                print_report("grouped GEMV prefill path forced, M = 8", rv, true);
                Err dx, dv;
                for (size_t i = 0; i < od.y.size(); ++i) { dx.add(od.y[i], op.y[i]); dv.add(od.y[i], ov.y[i]); }
                std::printf("    decode vs tiled path at M = 8: out max abs diff %.3e, rel %.3e; decode vs grouped GEMV: %.3e, %.3e\n",
                            dx.max_abs, dx.rel(), dv.max_abs, dv.rel());
                Err d1;   // M = 1 decode rows vs M = 37 prefill rows
                for (int r = 0; r < static_cast<int>(NROW); ++r)
                    for (uint32_t i = 0; i < D; ++i) d1.add(dec.y[r * D + i], o37.y[r * D + i]);
                std::printf("    decode M = 1 vs tiled path M = 37 on the same 33 rows: out max abs diff %.3e, rel %.3e\n", d1.max_abs, d1.rel());
                // Fused decode encode_inject (M = 1, 2, 3, 4) vs decode encode() + h += inject * y.
                c.core.force_path = 0;
                c.core.stop_after = 0;
                for (uint32_t m_inj : {1u, 2u, 3u, 4u}) {
                    std::vector<int> rr;
                    for (uint32_t m = 0; m < m_inj; ++m) rr.push_back(static_cast<int>(m));
                    id<MTLBuffer> x_in = half_rows(c, f32.in, rr);
                    const Out ref_o = run(c, w, x_in, m_inj, 1);
                    c.core.force_path = 0;
                    c.core.stop_after = 0;
                    const size_t h_elems = size_t(m_inj) * 4u * D;
                    id<MTLBuffer> y_in = [c.dev newBufferWithLength:size_t(m_inj) * D * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> h_in = [c.dev newBufferWithLength:h_elems * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> inj_b = [c.dev newBufferWithLength:size_t(m_inj) * 4u * 4 options:MTLResourceStorageModeShared];
                    float* hp = static_cast<float*>([h_in contents]);
                    float* ip = static_cast<float*>([inj_b contents]);
                    std::vector<float> h0(h_elems);
                    for (size_t i = 0; i < h_elems; ++i) h0[i] = hp[i] = 0.01f * float((i % 97) - 48);
                    for (uint32_t i = 0; i < m_inj * 4u; ++i) ip[i] = 0.5f + 0.1f * float(i % 7);
                    id<MTLCommandBuffer> cb = [c.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    const bool ok_inj = c.core.encode_inject(enc, w, x_in, y_in, h_in, inj_b, m_inj);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (!ok_inj || cb.error) { std::printf("    encode_inject M=%u FAILED\n", m_inj); ++g_fail; continue; }
                    const float* yp = static_cast<const float*>([y_in contents]);
                    Err ey, eh;
                    for (size_t i = 0; i < size_t(m_inj) * D; ++i) ey.add(yp[i], ref_o.y[i]);
                    for (uint32_t m = 0; m < m_inj; ++m)
                        for (uint32_t s = 0; s < 4u; ++s)
                            for (uint32_t d = 0; d < D; ++d) {
                                const size_t hi = (size_t(m) * 4u + s) * D + d;
                                eh.add(hp[hi], h0[hi] + ref_o.y[size_t(m) * D + d] * ip[m * 4u + s]);
                            }
                    const bool pass_inj = ey.rel() <= 1e-4 && eh.rel() <= 1e-4;
                    std::printf("    encode_inject M = %u vs decode: y max %.3e rel %.3e | h max %.3e rel %.3e | %s\n",
                                m_inj, ey.max_abs, ey.rel(), eh.max_abs, eh.rel(), pass_inj ? "ok" : "FAIL");
                    if (!pass_inj) ++g_fail;
                }
            }
        }

        if (timing && !layers.empty()) {
            const int L = layers.back();
            std::printf("\ntiming, layer %d (GPU time from command buffer timestamps; bound = active weight bytes / 400 GB/s)\n", L);
            // Cache flush: read 512 MB before each cold sample.
            const size_t fl_n = 512ull << 20;
            id<MTLBuffer> fl = [c.dev newBufferWithLength:fl_n options:MTLResourceStorageModePrivate];
            id<MTLBuffer> fl_out = [c.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
            NSError* err = nil;
            id<MTLLibrary> fl_lib = [c.dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
                                                                   "kernel void flush(const device float4* a [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
                                                                   " float4 v = a[i]; if (v.x == 1234.5f) o[0] = v.y; }"
                                                        options:nil
                                                          error:&err];
            id<MTLComputePipelineState> fl_pso = [c.dev newComputePipelineStateWithFunction:[fl_lib newFunctionWithName:@"flush"] error:&err];
            auto flush = [&]() {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:fl_pso];
                [enc setBuffer:fl offset:0 atIndex:0];
                [enc setBuffer:fl_out offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(fl_n / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };
            // Inputs: the 33 real rows (M <= 37) and random rows with the RMS of the real ones (M = 512, routing spread out).
            double rms = 0;
            for (float v : f32.in) rms += double(v) * v;
            rms = std::sqrt(rms / f32.in.size());
            std::mt19937 rng(1234);
            std::normal_distribution<float> nd(0.0f, static_cast<float>(rms));
            std::vector<float> rnd(512ull * D);
            for (float& v : rnd) v = nd(rng);
            id<MTLBuffer> y = [c.dev newBufferWithLength:512ull * D * 4 options:MTLResourceStorageModeShared];
            auto time_case = [&](const char* label, uint32_t M, int path, const std::vector<id<MTLBuffer>>& xs) {
                c.core.force_path = path;
                // warm: N encodes in one command buffer, inputs rotating
                const int N = M <= 8 ? 200 : 20;
                double warm = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    id<MTLCommandBuffer> cb = [c.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (int i = 0; i < N; ++i) {
                        c.core.encode(enc, w, xs[i % xs.size()], y, M);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    warm = std::min(warm, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N);
                }
                // cold: one encode per command buffer after a cache flush
                std::vector<double> cold;
                for (int i = 0; i < 15; ++i) {
                    flush();
                    id<MTLCommandBuffer> cb = [c.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    c.core.encode(enc, w, xs[i % xs.size()], y, M);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    cold.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
                }
                std::sort(cold.begin(), cold.end());
                const Out o = run(c, w, xs[0], M, path);
                const double bytes = active_bytes(o, M), bound = bytes / 400e9 * 1e6;
                std::printf("  %-34s warm %8.1f us   cold median %8.1f us   active weights %6.1f MB -> bound %7.1f us   (cold / bound %.2f)\n",
                            label, warm, cold[cold.size() / 2], bytes / 1e6, bound, cold[cold.size() / 2] / bound);
            };
            // Per stage: warm time of the first n dispatches, n = 1, 2, ...; the difference is the stage's share.
            auto stages = [&](const char* label, uint32_t M, int path, const std::vector<id<MTLBuffer>>& xs, int n_stages) {
                c.core.force_path = path;
                const int N = M <= 8 ? 200 : 20;
                std::printf("  stages, %s:", label);
                double prev = 0;
                for (int s = 1; s <= n_stages; ++s) {
                    c.core.stop_after = s;
                    double best = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        id<MTLCommandBuffer> cb = [c.q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (int i = 0; i < N; ++i) {
                            c.core.encode(enc, w, xs[i % xs.size()], y, M);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N);
                    }
                    std::printf(" +%.1f", best - prev);
                    prev = best;
                }
                c.core.stop_after = 0;
                std::printf(" us (total %.1f)\n", prev);
            };
            std::vector<id<MTLBuffer>> x1;
            for (int r = 0; r < static_cast<int>(NROW); ++r) x1.push_back(half_rows(c, f32.in, {r}));
            stages("M = 1 decode [router, topk, gate/up, down]", 1, 0, x1, 4);
            c.core.force_path = 2;
            stages("M = 512 tiled [router, topk, sort, gate/up, down, reduce]", 512, 2, {half_rows(c, rnd, iota_rows(512, 512))}, 6);
            stages("M = 37 grouped GEMV [router, topk, sort, gate/up, down, reduce]", 37, 3, {half_rows(c, f32.in, iota_rows(37, NROW))}, 6);
            time_case("M = 1 (decode path)", 1, 0, x1);
            // Fused encode_inject timing (what Qwen4Model actually runs for M = 1..4 decode/verify).
            {
                id<MTLBuffer> h_b = [c.dev newBufferWithLength:8ull * 4u * D * 4 options:MTLResourceStorageModePrivate];
                id<MTLBuffer> inj_b = [c.dev newBufferWithLength:8ull * 4u * 4 options:MTLResourceStorageModePrivate];
                auto time_inj = [&](const char* label, uint32_t M, const std::vector<id<MTLBuffer>>& xs) {
                    c.core.force_path = 0;
                    c.core.stop_after = 0;
                    const int N = 200;
                    double warm = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        id<MTLCommandBuffer> cb = [c.q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                        for (int i = 0; i < N; ++i) c.core.encode_inject(enc, w, xs[i % xs.size()], y, h_b, inj_b, M);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        warm = std::min(warm, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N);
                    }
                    std::vector<double> cold;
                    for (int i = 0; i < 15; ++i) {
                        flush();
                        id<MTLCommandBuffer> cb = [c.q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                        c.core.encode_inject(enc, w, xs[i % xs.size()], y, h_b, inj_b, M);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        cold.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
                    }
                    std::sort(cold.begin(), cold.end());
                    const Out o = run(c, w, xs[0], M, 1);
                    c.core.force_path = 0;
                    const double bytes = active_bytes(o, M), bound = bytes / 400e9 * 1e6;
                    std::printf("  %-34s warm %8.1f us   cold median %8.1f us   active weights %6.1f MB -> bound %7.1f us   (cold / bound %.2f)\n",
                                label, warm, cold[cold.size() / 2], bytes / 1e6, bound, cold[cold.size() / 2] / bound);
                };
                // Also cold-time the 3 individual dispatches of encode_inject (M=1 and M=2).
                auto time_inj_stages = [&](uint32_t M, const std::vector<id<MTLBuffer>>& xs) {
                    const uint32_t rt = M, K_ = dims.K;
                    auto tv = [](id<MTLComputeCommandEncoder> enc, const mi::TensorView& t, NSUInteger i) { [enc setBuffer:(id<MTLBuffer>)t.buffer offset:t.offset atIndex:i]; };
                    auto q4 = [&](id<MTLComputeCommandEncoder> enc, const q4m::Q4W& q, NSUInteger i) { tv(enc, q.w, i); tv(enc, q.s, i + 1); tv(enc, q.b, i + 2); };
                    auto b = [](id<MTLComputeCommandEncoder> enc, id buf, NSUInteger i) { [enc setBuffer:(id<MTLBuffer>)buf offset:0 atIndex:i]; };
                    double prev = 0.0;
                    std::printf("  cold stages, M = %u encode_inject [router+sh_gu, gu, dn]:", M);
                    for (int stg = 1; stg <= 3; ++stg) {
                        std::vector<double> cold;
                        for (int i = 0; i < 11; ++i) {
                            flush();
                            id<MTLCommandBuffer> cb = [c.q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                            id x0 = xs[i % xs.size()];
                            if (M == 1u) {
                                [enc setComputePipelineState:c.core.f_router1];
                                tv(enc, w.router, 0); b(enc, x0, 1); b(enc, c.core.logits, 2); q4(enc, w.sh_router, 3); b(enc, c.core.sg, 6);
                                q4(enc, w.sh_gate, 8); q4(enc, w.sh_up, 11); b(enc, c.core.mid, 14);
                                [enc dispatchThreadgroups:MTLSizeMake(dims.E / 4u + 1u + dims.SI / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                [enc setComputePipelineState:c.core.f_router_m[0]];
                                tv(enc, w.router, 0); b(enc, x0, 1); b(enc, c.core.logits, 2); q4(enc, w.sh_router, 3); b(enc, c.core.sg, 6);
                                [enc setBytes:&rt length:4 atIndex:7]; q4(enc, w.sh_gate, 8); q4(enc, w.sh_up, 11); b(enc, c.core.mid, 14);
                                [enc dispatchThreadgroups:MTLSizeMake(dims.E / 4u + 1u + dims.SI / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            if (stg >= 2) {
                                [enc setComputePipelineState:c.core.f_gu];
                                q4(enc, w.gate, 0); q4(enc, w.up, 3);
                                b(enc, x0, 6); b(enc, c.core.logits, 7); b(enc, c.core.idx, 8); b(enc, c.core.wt, 9); b(enc, c.core.mid, 10);
                                [enc setBytes:&rt length:4 atIndex:11];
                                [enc dispatchThreadgroups:MTLSizeMake(dims.I / (c.core.gu_nsg * c.core.gu_r), M * K_, 1) threadsPerThreadgroup:MTLSizeMake(32 * c.core.gu_nsg, 1, 1)];
                            }
                            if (stg >= 3) {
                                [enc setComputePipelineState:c.core.f_dn];
                                q4(enc, w.down, 0); q4(enc, w.sh_down, 3);
                                b(enc, c.core.mid, 6); b(enc, c.core.idx, 7); b(enc, c.core.wt, 8); b(enc, c.core.sg, 9); b(enc, y, 10);
                                [enc setBytes:&rt length:4 atIndex:11]; b(enc, h_b, 12); b(enc, inj_b, 13);
                                [enc dispatchThreadgroups:MTLSizeMake(dims.D / (c.core.dn_nsg * c.core.dn_r), M, 1) threadsPerThreadgroup:MTLSizeMake(32 * c.core.dn_nsg, 1, 1)];
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            cold.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
                        }
                        std::sort(cold.begin(), cold.end());
                        const double med = cold[cold.size() / 2];
                        std::printf(" +%.1f", med - prev);
                        prev = med;
                    }
                    std::printf(" us (total %.1f)\n", prev);
                };
                time_inj_stages(1, x1);
                {
                    std::vector<id<MTLBuffer>> xs2;
                    for (int s = 0; s < 8; ++s) xs2.push_back(half_rows(c, f32.in, {(s * 2) % int(NROW), (s * 2 + 1) % int(NROW)}));
                    time_inj_stages(2, xs2);
                }
                time_inj("M = 1 (encode_inject)", 1, x1);
                for (uint32_t M : {2u, 3u, 4u}) {
                    std::vector<id<MTLBuffer>> xs;
                    for (int s = 0; s < 8; ++s) {
                        std::vector<int> rr;
                        for (uint32_t m = 0; m < M; ++m) rr.push_back(static_cast<int>((s * M + m) % NROW));
                        xs.push_back(half_rows(c, f32.in, rr));
                    }
                    time_inj(("M = " + std::to_string(M) + " (encode_inject)").c_str(), M, xs);
                }
            }
            for (uint32_t M : {2u, 4u, 8u}) {
                std::vector<id<MTLBuffer>> xs;
                for (int s = 0; s < 8; ++s) {
                    std::vector<int> rr;
                    for (uint32_t m = 0; m < M; ++m) rr.push_back(static_cast<int>((s * M + m) % NROW));
                    xs.push_back(half_rows(c, f32.in, rr));
                }
                time_case(("M = " + std::to_string(M) + " (decode path)").c_str(), M, 1, xs);
                time_case(("M = " + std::to_string(M) + " (tiled path forced)").c_str(), M, 2, xs);
                time_case(("M = " + std::to_string(M) + " (grouped GEMV forced)").c_str(), M, 3, xs);
            }
            time_case("M = 37 (tiled, real rows)", 37, 2, {half_rows(c, f32.in, iota_rows(37, NROW))});
            time_case("M = 37 (grouped GEMV, real rows)", 37, 3, {half_rows(c, f32.in, iota_rows(37, NROW))});
            for (uint32_t M : {16u, 37u, 64u, 128u, 256u, 512u}) {
                std::vector<int> rr = iota_rows(static_cast<int>(M), 512);
                for (int path : {2, 3})
                    time_case(("M = " + std::to_string(M) + (path == 2 ? " (tiled, random rows)" : " (grouped GEMV, random rows)")).c_str(), M, path,
                              {half_rows(c, rnd, rr)});
            }
        }
        std::printf("\n%s (%d failed checks)\n", g_fail ? "FAIL" : "PASS", g_fail);
        return g_fail ? 1 : 0;
    }
}
