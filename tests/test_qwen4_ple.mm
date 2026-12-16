// Qwen4 n-gram per-layer embedding (src/models/qwen4/qwen4_ple.mm, shaders/tfc/tfc_hc_ple.metal) against the mlx-lm reference.
//
//  1. Hash: table sizes, offsets and multipliers against the official checkpoint's stored constants (HTTP range requests
//     to huggingface.co/Qwen/Qwen4-35B-A3B: the index, the shard's safetensors header, then the three tensors), and the
//     rows of every token against a Python run of the reference functions (--hash FILE, written by ref_hash.py).
//  2. Layer 1 on p_chat: h = L1.ple.hidden_in, ids = L1.ple.ids -> L1.ple.out as one prefill call, as single-token
//     calls and in mixed chunks, then dec0 and dec1 through the same instance. Error of h_out - h_in against the float32
//     reference dump, next to the error of mlx-lm's bf16 dump on the same tensor. Then M = 512 random tokens in one call
//     against the same rows in chunks of 1, 2, 3, 4, 5, 63, 64, 65, 128 and the rest. Run for the Q4 weights used in
//     place (unaligned, byte-wise loads) and as the loader's aligned copies.
//  3. Timing of prepare() and encode() at M = 1 and M = 512, with the table pages of the rows read evicted first (cold:
//     msync MS_INVALIDATE on a private mapping of the shard, checked with mincore) and resident (warm), with the table
//     read-ahead off (MOMETAL_PLE_NO_READAHEAD) and on. The machine may be shared: GPU times are medians of few runs.
//
// The --hash file comes from the reference itself (mlx_lm qwen4_exp layers.py, NGramEmbedding.__call__ with tables that
// return their row index): token streams for p_chat (+ dec0, dec1) in one call and token by token, and a synthetic
// stream with EOS runs, in one call, in uneven chunks and token by token. Lines: "sizes ...", "offsets ...",
// "mults ...", then "case NAME n_calls call_sizes... n_tokens tokens... rows[token][head]...".
//
// Loads only layer 1's PLE weights (key/value projections, norms, conv) as Metal buffers; the n-gram tables are read
// through CpuMmapQ4Weight. Build from the repository root:
//   cmake --build build --target test_qwen4_ple
// (MOMETAL_STRICT_MATH=1 compiles the kernels with safe math, as the engine does.)
// Run: build/test_qwen4_ple --model MODEL_DIR --ref REFDUMP_F32 --ref-bf16 REFDUMP_BF16 --hash ref_hash.txt
//      [--no-net] [--no-timing] [--no-gpu]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "json.hpp"
#include "metal_ctx.hpp"
#include "qwen4_ple_hash.hpp"
#include "qwen4_parts.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...)                                                                \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);       \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
            ++fails;                                                                 \
        }                                                                            \
    } while (0)

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T>
static std::vector<T> read_raw(const std::string& path, size_t n) {
    std::vector<T> v(n);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t got = std::fread(v.data(), sizeof(T), n, f);
    std::fclose(f);
    if (got != n) throw std::runtime_error("short read " + path);
    return v;
}

static std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// ------------------------------------------------------------------------------------------------ HTTP range reads
static bool http_get(const std::string& url, int64_t lo, int64_t hi, std::string& out, std::string& err) {
    __block bool ok = false;
    __block std::string body, e;
    @autoreleasepool {
        NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:[NSString stringWithUTF8String:url.c_str()]]];
        req.timeoutInterval = 60;
        if (lo >= 0) [req setValue:[NSString stringWithFormat:@"bytes=%lld-%lld", lo, hi] forHTTPHeaderField:@"Range"];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        NSURLSessionDataTask* task = [[NSURLSession sharedSession]
            dataTaskWithRequest:req
              completionHandler:^(NSData* data, NSURLResponse* resp, NSError* error) {
                  const long code = [(NSHTTPURLResponse*)resp statusCode];
                  if (error) {
                      e = [[error localizedDescription] UTF8String];
                  } else if (code != 200 && code != 206) {
                      e = "HTTP " + std::to_string(code);
                  } else {
                      body.assign(static_cast<const char*>(data.bytes), data.length);
                      ok = true;
                  }
                  dispatch_semaphore_signal(sem);
              }];
        [task resume];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    }
    out = body;
    err = e;
    return ok;
}

// The official checkpoint's stored n-gram constants of layer 1 (I64 tensors).
static bool fetch_hf_constants(std::map<std::string, std::vector<int64_t>>& out, std::string& err) {
    const std::string base = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/";
    const std::string pre = "model.language_model.layers.1.ple.ple_embedding.";
    const char* names[] = {"layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"};
    std::string idx_s;
    if (!http_get(base + "model.safetensors.index.json", -1, -1, idx_s, err)) return false;
    const mi::Json idx = mi::JsonParser(idx_s).parse();
    std::string shard;
    for (const char* n : names) {
        const std::string f = idx["weight_map"][pre + n].as_string();
        if (f.empty()) { err = "index has no " + pre + n; return false; }
        if (!shard.empty() && f != shard) { err = "constants in different shards"; return false; }
        shard = f;
    }
    std::string h8, hdr;
    if (!http_get(base + shard, 0, 7, h8, err) || h8.size() != 8) { err = "header length: " + err; return false; }
    uint64_t hlen = 0;
    std::memcpy(&hlen, h8.data(), 8);
    if (!http_get(base + shard, 8, 8 + static_cast<int64_t>(hlen) - 1, hdr, err) || hdr.size() != hlen) { err = "header: " + err; return false; }
    const mi::Json h = mi::JsonParser(hdr).parse();
    for (const char* n : names) {
        const mi::Json& t = h[pre + n];
        if (t["dtype"].as_string() != "I64") { err = std::string(n) + " is not I64"; return false; }
        const int64_t a = t["data_offsets"][0].as_int(), b = t["data_offsets"][1].as_int();
        std::string raw;
        if (!http_get(base + shard, 8 + static_cast<int64_t>(hlen) + a, 8 + static_cast<int64_t>(hlen) + b - 1, raw, err) ||
            raw.size() != static_cast<size_t>(b - a)) { err = std::string(n) + ": " + err; return false; }
        std::vector<int64_t> v(raw.size() / 8);
        std::memcpy(v.data(), raw.data(), raw.size());
        out[n] = v;
    }
    std::printf("  fetched %s: header %llu bytes, 3 tensors (%s)\n", shard.c_str(), static_cast<unsigned long long>(hlen), base.c_str());
    return true;
}

// ------------------------------------------------------------------------------------------------ 1. hash
static void test_hash(const q4m::PleHash& H, const std::string& hash_file, bool net) {
    std::printf("[hash] sizes %llu..%llu, mults %llu %llu %llu\n", (unsigned long long)H.sizes.front(),
                (unsigned long long)H.sizes.back(), (unsigned long long)H.mults[0], (unsigned long long)H.mults[1],
                (unsigned long long)H.mults[2]);
    if (net) {
        std::map<std::string, std::vector<int64_t>> hf;
        std::string err;
        if (!fetch_hf_constants(hf, err)) {
            CHECK(false, "HF constants: %s", err.c_str());
        } else {
            auto same = [](const std::vector<int64_t>& a, const std::vector<uint64_t>& b) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i) if (static_cast<uint64_t>(a[i]) != b[i]) return false;
                return true;
            };
            const bool s = same(hf["ngram_heads_vocab_sizes"], H.sizes), o = same(hf["ngram_heads_offsets"], H.offsets),
                       m = same(hf["layer_multipliers"], H.mults);
            CHECK(s && o && m, "HF constants differ (sizes %d offsets %d mults %d)", s, o, m);
            std::printf("  official checkpoint constants: sizes %s (%zu), offsets %s (%zu), multipliers %s (%zu)\n",
                        s ? "equal" : "DIFFER", hf["ngram_heads_vocab_sizes"].size(), o ? "equal" : "DIFFER",
                        hf["ngram_heads_offsets"].size(), m ? "equal" : "DIFFER", hf["layer_multipliers"].size());
        }
    } else {
        std::printf("  official checkpoint constants: SKIPPED (--no-net)\n");
    }

    std::istringstream in(read_text(hash_file));
    std::string line;
    size_t cases = 0, toks_total = 0, rows_total = 0, bad_total = 0;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "sizes" || tag == "offsets" || tag == "mults") {
            const std::vector<uint64_t>& mine = tag == "sizes" ? H.sizes : tag == "offsets" ? H.offsets : H.mults;
            std::vector<uint64_t> ref;
            uint64_t v;
            while (ls >> v) ref.push_back(v);
            CHECK(ref == mine, "python %s differ", tag.c_str());
            continue;
        }
        if (tag != "case") continue;
        std::string name;
        size_t nch, nt;
        ls >> name >> nch;
        std::vector<uint32_t> chunks(nch);
        for (auto& c : chunks) ls >> c;
        ls >> nt;
        std::vector<int32_t> toks(nt);
        for (auto& t : toks) ls >> t;
        std::vector<uint32_t> ref(nt * H.heads);   // [token, head]
        for (auto& r : ref) ls >> r;
        std::vector<int64_t> hist(H.cfg.ngram_size - 1, H.cfg.eos);
        size_t p = 0, bad = 0;
        for (uint32_t c : chunks) {
            std::vector<uint32_t> rows(static_cast<size_t>(c) * H.heads);
            H.rows(toks.data() + p, c, hist, rows.data());
            for (uint32_t m = 0; m < c; ++m)
                for (uint32_t h = 0; h < H.heads; ++h)
                    if (rows[static_cast<size_t>(h) * c + m] != ref[(p + m) * H.heads + h]) ++bad;
            p += c;
        }
        CHECK(bad == 0, "case %s: %zu of %zu rows differ", name.c_str(), bad, nt * H.heads);
        size_t eos = 0;
        for (int32_t t : toks) eos += (t == H.cfg.eos);
        std::printf("  python reference, case %-17s %3zu tokens (%2zu EOS) in %3zu calls: %zu/%zu rows equal\n", name.c_str(), nt,
                    eos, nch, nt * H.heads - bad, nt * H.heads);
        ++cases;
        toks_total += nt;
        rows_total += nt * H.heads;
        bad_total += bad;
    }
    CHECK(cases >= 1, "no cases in %s", hash_file.c_str());
    std::printf("  python reference: %zu cases, %zu tokens, %zu rows, %zu differ\n", cases, toks_total, rows_total, bad_total);
    // A token outside the vocabulary is rejected and leaves the history alone.
    std::vector<int64_t> hist(H.cfg.ngram_size - 1, H.cfg.eos);
    std::vector<uint32_t> rows(H.heads * 2);
    const int32_t badtok[2] = {5, static_cast<int32_t>(H.cfg.vocab_size)};
    bool threw = false;
    try { H.rows(badtok, 2, hist, rows.data()); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw && hist[0] == H.cfg.eos && hist[1] == H.cfg.eos, "out-of-vocabulary token not rejected cleanly");
}

// ------------------------------------------------------------------------------------------------ 2. accuracy
struct Err { double max_abs = 0, rel_l2 = 0; };
static Err err_of(const float* a, const float* b, size_t n) {   // a against b
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
        mx = std::max(mx, std::fabs(d));
    }
    return {mx, std::sqrt(num / std::max(den, 1e-300))};
}


static size_t file_elems(const std::string& path, size_t elem) {
    struct stat stt{};
    if (stat(path.c_str(), &stt) != 0) throw std::runtime_error("missing " + path);
    return static_cast<size_t>(stt.st_size) / elem;
}

// p_chat's layer-1 PLE rows: the prefill (P rows), then dec0 and dec1 (one row each).
struct RefData {
    uint32_t P = 0, T = 0;
    std::vector<int32_t> ids;                 // [T]
    std::vector<float> h_in, out, out_bf16;   // [T, C]; h_in and out from the float32 dump
};

static RefData load_ref(const std::string& f32, const std::string& bf16, uint32_t C) {
    RefData r;
    const std::string pf = f32 + "/p_chat/", pb = bf16 + "/p_chat/";
    r.P = static_cast<uint32_t>(file_elems(pf + "L1.ple.ids.i32", 4));
    r.T = r.P + 2;
    const char* pre[3] = {"", "dec0.", "dec1."};
    const uint32_t rows[3] = {r.P, 1, 1};
    for (int i = 0; i < 3; ++i) {
        const std::string k = std::string(pre[i]) + "L1.ple.";
        auto ids = read_raw<int32_t>(pf + k + "ids.i32", rows[i]);
        auto ids_b = read_raw<int32_t>(pb + k + "ids.i32", rows[i]);
        CHECK(ids == ids_b, "%sids differ between the float32 and bf16 dumps", pre[i]);
        auto hi = read_raw<float>(pf + k + "hidden_in.f32", static_cast<size_t>(rows[i]) * C);
        auto o = read_raw<float>(pf + k + "out.f32", static_cast<size_t>(rows[i]) * C);
        auto ob = read_raw<float>(pb + k + "out.f32", static_cast<size_t>(rows[i]) * C);
        r.ids.insert(r.ids.end(), ids.begin(), ids.end());
        r.h_in.insert(r.h_in.end(), hi.begin(), hi.end());
        r.out.insert(r.out.end(), o.begin(), o.end());
        r.out_bf16.insert(r.out_bf16.end(), ob.begin(), ob.end());
    }
    return r;
}

struct Gpu {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLBuffer> h;   // float [max_rows, C], shared
};

// One prepare + encode in its own command buffer (concurrent dispatch, as the engine records); returns GPU ms.
static double run_chunk(q4m::Ple& ple, Gpu& g, const int32_t* ids, uint32_t M, double* prep_ms = nullptr, double* enc_ms = nullptr) {
    const double t0 = now_ms();
    ple.prepare(ids, M);
    const double t1 = now_ms();
    double t2 = 0, t3 = 0;
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        t2 = now_ms();
        ple.encode(enc, g.h, M);
        t3 = now_ms();
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(std::string("command buffer failed: ") + (cb.error ? [[cb.error localizedDescription] UTF8String] : "?"));
    if (prep_ms) *prep_ms = t1 - t0;
    if (enc_ms) *enc_ms = t3 - t2;
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}

// Runs the T rows through a fresh sequence in the given chunks; returns h_out - h_in, [T, C].
static std::vector<float> run_sequence(q4m::Ple& ple, Gpu& g, const RefData& r, uint32_t C, const std::vector<uint32_t>& chunks) {
    ple.reset();
    std::vector<float> delta(static_cast<size_t>(r.T) * C);
    uint32_t p = 0;
    for (uint32_t c : chunks) {
        float* hb = static_cast<float*>([g.h contents]);
        std::memcpy(hb, r.h_in.data() + static_cast<size_t>(p) * C, static_cast<size_t>(c) * C * sizeof(float));
        run_chunk(ple, g, r.ids.data() + p, c);
        for (size_t i = 0; i < static_cast<size_t>(c) * C; ++i)
            delta[static_cast<size_t>(p) * C + i] = static_cast<float>(static_cast<double>(hb[i]) - r.h_in[static_cast<size_t>(p) * C + i]);
        p += c;
    }
    if (p != r.T) throw std::logic_error("chunks do not cover the rows");
    return delta;
}

static void test_accuracy(Gpu& g, const std::string& model, const RefData& r, const q4m::PleConfig& pc, const q4m::Dims& d,
                          bool unaligned) {
    const uint32_t C = d.HC * d.D;
    const std::string pre = "model.layers." + std::to_string(pc.layer) + ".ple.";
    mi::SafetensorsStore st;
    st.load_dir_only(g.dev, model, {pre + "key_proj.", pre + "value_proj.", pre + "norm_key.", pre + "norm_query.", pre + "norm_conv.",
                                    pre + "conv1d."},
                     /*prefetch_now=*/false, /*allow_unaligned_q4=*/unaligned);
    CHECK(st.tensor_count() == 10, "expected 10 layer tensors, loaded %zu", st.tensor_count());
    const q4m::Q4W kq = q4m::load_q4w(st, pre + "key_proj");
    q4m::Ple ple;
    const double t0 = now_ms();
    ple.init(g.dev, model, st, pc, d);
    std::printf("\n[accuracy, %s Q4 weights: key_proj.weight offset %% 8 = %zu] init %.0f ms, %zu Metal tensors (%.1f MB)\n",
                unaligned ? "unaligned in-place" : "aligned-copy", kq.w.offset % 8, now_ms() - t0, st.tensor_count(),
                st.total_mapped_bytes() / 1e6);

    // Misuse: encode without prepare, and prepare twice.
    {
        bool threw = false;
        id<MTLCommandBuffer> cb = [g.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        try { ple.encode(enc, g.h, 1); } catch (const std::logic_error&) { threw = true; }
        [enc endEncoding];
        CHECK(threw, "encode without prepare did not throw");
        ple.reset();
        threw = false;
        ple.prepare(r.ids.data(), 1);
        try { ple.prepare(r.ids.data(), 1); } catch (const std::logic_error&) { threw = true; }
        CHECK(threw, "a second prepare before encode did not throw");
    }

    std::vector<uint32_t> by_token(r.T, 1u), mixed;
    for (uint32_t c : {4u, 1u, 13u, 2u}) if (mixed.size() < 4) mixed.push_back(c);
    mixed.push_back(r.P - 20);
    mixed.push_back(1);
    mixed.push_back(1);
    const std::vector<std::pair<std::string, std::vector<uint32_t>>> modes = {
        {"prefill " + std::to_string(r.P) + " + dec0 + dec1", {r.P, 1u, 1u}},
        {"single-token calls x " + std::to_string(r.T), by_token},
        {"chunks 4,1,13,2," + std::to_string(r.P - 20) + ",1,1", mixed},
    };
    std::vector<std::vector<float>> outs;
    std::printf("  %-34s %-7s %5s | %-24s | %-24s | %s\n", "mode", "rows", "M", "engine vs f32: max abs, rel L2",
                "mlx bf16 vs f32", "engine <= bf16");
    for (const auto& [name, chunks] : modes) {
        outs.push_back(run_sequence(ple, g, r, C, chunks));
        const std::vector<float>& e = outs.back();
        const struct { const char* what; uint32_t p0, n; } seg[3] = {{"prefill", 0, r.P}, {"dec0", r.P, 1}, {"dec1", r.P + 1, 1}};
        for (const auto& sgm : seg) {
            const size_t o = static_cast<size_t>(sgm.p0) * C, n = static_cast<size_t>(sgm.n) * C;
            const Err ee = err_of(e.data() + o, r.out.data() + o, n);
            const Err eb = err_of(r.out_bf16.data() + o, r.out.data() + o, n);
            const bool ok = ee.max_abs <= eb.max_abs && ee.rel_l2 <= eb.rel_l2;
            CHECK(ok, "%s %s: engine error above bf16", name.c_str(), sgm.what);
            std::printf("  %-34s %-7s %5u | %10.3e %12.3e | %10.3e %12.3e | %s (%.0fx, %.0fx)\n", name.c_str(), sgm.what, sgm.n,
                        ee.max_abs, ee.rel_l2, eb.max_abs, eb.rel_l2, ok ? "yes" : "NO", eb.max_abs / std::max(ee.max_abs, 1e-30),
                        eb.rel_l2 / std::max(ee.rel_l2, 1e-30));
        }
    }
    for (size_t i = 1; i < outs.size(); ++i) {
        const Err x = err_of(outs[i].data(), outs[0].data(), outs[0].size());
        std::printf("  %s vs %s: max abs %.3e, rel L2 %.3e\n", modes[i].first.c_str(), modes[0].first.c_str(), x.max_abs, x.rel_l2);
        CHECK(x.rel_l2 < 1e-4, "chunking changes the result (rel L2 %.3e)", x.rel_l2);
    }

    // A full prefill chunk (M = max_rows: several 64-row tiles in both grid dimensions) against the same rows in chunks
    // that take every projection path (1, 2, 3, 4 rows and the tiles) and cross the conv state at every size. There is
    // no reference dump past p_chat's rows; this checks the paths against each other. Random tokens with EOS mixed in;
    // h cycles through p_chat's hidden rows.
    {
        const uint32_t M = d.max_rows;
        std::mt19937 rng(99);
        std::uniform_int_distribution<int32_t> tok(0, static_cast<int32_t>(pc.vocab_size) - 1);
        RefData big;
        big.P = M - 2;
        big.T = M;
        big.ids.resize(M);
        for (uint32_t i = 0; i < M; ++i) big.ids[i] = (i % 37 == 5) ? pc.eos_token_id : tok(rng);
        big.h_in.resize(static_cast<size_t>(M) * C);
        for (uint32_t m = 0; m < M; ++m)
            std::memcpy(big.h_in.data() + static_cast<size_t>(m) * C, r.h_in.data() + static_cast<size_t>(m % r.T) * C, C * sizeof(float));
        std::vector<uint32_t> chunks = {1, 2, 3, 4, 5, 63, 64, 65, 128};
        uint32_t used = 0;
        for (uint32_t c : chunks) used += c;
        if (used < M) chunks.push_back(M - used);
        const std::vector<float> one = run_sequence(ple, g, big, C, {M});
        const std::vector<float> many = run_sequence(ple, g, big, C, chunks);
        const Err x = err_of(many.data(), one.data(), one.size());
        double rms = 0;
        for (float v : one) rms += static_cast<double>(v) * v;
        rms = std::sqrt(rms / one.size());
        std::printf("  M=%u one call vs chunks 1,2,3,4,5,63,64,65,128,%u: max abs %.3e, rel L2 %.3e (output rms %.3e)\n", M,
                    M - used, x.max_abs, x.rel_l2, rms);
        CHECK(x.rel_l2 < 1e-4 && rms > 1e-4, "M=%u one call and chunks disagree (rel L2 %.3e)", M, x.rel_l2);
    }
}

// ------------------------------------------------------------------------------------------------ 3. timing
// The table bytes each row reads, located through the index and the shard headers, on a private read-only mapping
// used only for mincore (residency) and msync(MS_INVALIDATE) (eviction from the page cache).
struct TablePages {
    struct Part { const uint8_t* base = nullptr; size_t row_bytes = 0; };   // base = mapping + tensor data offset
    std::vector<std::array<Part, 3>> heads;   // weight, scales, biases
    std::vector<std::pair<void*, size_t>> maps;
    size_t page = 0;

    void open(const std::string& model, uint32_t layer, uint32_t nheads, uint32_t row_dim) {
        page = static_cast<size_t>(getpagesize());
        const mi::Json idx = mi::JsonParser(read_text(model + "/model.safetensors.index.json")).parse();
        std::map<std::string, std::pair<const uint8_t*, mi::Json>> files;
        for (uint32_t h = 0; h < nheads; ++h) {
            std::array<Part, 3> parts;
            const char* sfx[3] = {".weight", ".scales", ".biases"};
            for (int k = 0; k < 3; ++k) {
                const std::string key = "model.layers." + std::to_string(layer) + ".ple.ple_embedding.ngram_embedding." + std::to_string(h) + sfx[k];
                const std::string f = model + "/" + idx["weight_map"][key].as_string();
                if (!files.count(f)) {
                    const int fd = ::open(f.c_str(), O_RDONLY);
                    struct stat stt{};
                    fstat(fd, &stt);
                    void* p = mmap(nullptr, static_cast<size_t>(stt.st_size), PROT_READ, MAP_SHARED, fd, 0);
                    ::close(fd);
                    if (p == MAP_FAILED) throw std::runtime_error("mmap " + f);
                    maps.emplace_back(p, static_cast<size_t>(stt.st_size));
                    uint64_t hlen = 0;
                    std::memcpy(&hlen, p, 8);
                    files[f] = {static_cast<const uint8_t*>(p) + 8 + hlen,
                                mi::JsonParser(std::string_view(static_cast<const char*>(p) + 8, hlen)).parse()};
                }
                const auto& [data, hdr] = files[f];
                parts[k].base = data + hdr[key]["data_offsets"][0].as_int();
                parts[k].row_bytes = (k == 0) ? row_dim / 2 : (row_dim / 64) * 2;
            }
            heads.push_back(parts);
        }
    }
    ~TablePages() { for (auto& [p, n] : maps) munmap(p, n); }

    // The pages the rows ([head][m], M per head) read.
    std::set<uintptr_t> pages_of(const std::vector<uint32_t>& rows, uint32_t M) const {
        std::set<uintptr_t> s;
        for (size_t h = 0; h < heads.size(); ++h)
            for (uint32_t m = 0; m < M; ++m)
                for (const Part& p : heads[h]) {
                    const uintptr_t a = reinterpret_cast<uintptr_t>(p.base + static_cast<size_t>(rows[h * M + m]) * p.row_bytes);
                    for (uintptr_t q = a & ~(page - 1); q < a + p.row_bytes; q += page) s.insert(q);
                }
        return s;
    }
    double resident(const std::set<uintptr_t>& pages) const {
        size_t r = 0;
        for (uintptr_t q : pages) {
            char v = 0;
            if (mincore(reinterpret_cast<void*>(q), page, &v) == 0 && (v & 1)) ++r;
        }
        return pages.empty() ? 0.0 : static_cast<double>(r) / pages.size();
    }
    void evict(const std::set<uintptr_t>& pages) const {
        for (uintptr_t q : pages) msync(reinterpret_cast<void*>(q), page, MS_INVALIDATE);
    }
};

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : (v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]));
}

static void test_timing(Gpu& g, const std::string& model, const RefData& r, const q4m::PleConfig& pc, const q4m::Dims& d,
                        bool readahead, uint32_t seed) {
    const uint32_t C = d.HC * d.D;
    if (readahead) unsetenv("MOMETAL_PLE_NO_READAHEAD");
    else setenv("MOMETAL_PLE_NO_READAHEAD", "1", 1);
    const std::string pre = "model.layers." + std::to_string(pc.layer) + ".ple.";
    mi::SafetensorsStore st;
    st.load_dir_only(g.dev, model, {pre + "key_proj.", pre + "value_proj.", pre + "norm_key.", pre + "norm_query.", pre + "norm_conv.",
                                    pre + "conv1d."},
                     false, true);
    q4m::Ple ple;
    ple.init(g.dev, model, st, pc, d);
    q4m::PleHashConfig hc;
    hc.vocab_size = pc.vocab_size;
    hc.eos = pc.eos_token_id;
    const q4m::PleHash H(hc);
    TablePages tp;
    tp.open(model, pc.layer, H.heads, pc.ple_embed_dim / H.heads);

    float* hb = static_cast<float*>([g.h contents]);
    for (uint32_t m = 0; m < d.max_rows; ++m)
        std::memcpy(hb + static_cast<size_t>(m) * C, r.h_in.data() + static_cast<size_t>(m % r.T) * C, C * sizeof(float));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> tok(0, static_cast<int32_t>(pc.vocab_size) - 1);

    std::printf("\n[timing, table read-ahead %s] page %zu bytes; prepare = CPU (hash + gather + dequant to FP16), encode GPU = command buffer "
                "GPU time of the PLE alone, encode CPU = recording\n", readahead ? "on" : "off (MOMETAL_PLE_NO_READAHEAD)", tp.page);
    // M = 512: one fresh prompt chunk.
    {
        const uint32_t M = d.max_rows;
        std::vector<int32_t> toks(M);
        for (auto& t : toks) t = tok(rng);
        std::vector<int64_t> hist(2, pc.eos_token_id);
        std::vector<uint32_t> rows(static_cast<size_t>(H.heads) * M);
        H.rows(toks.data(), M, hist, rows.data());
        const auto pages = tp.pages_of(rows, M);
        const double res0 = tp.resident(pages);
        tp.evict(pages);
        const double res1 = tp.resident(pages);
        ple.reset();
        double prep = 0, enc = 0;
        const double gpu = run_chunk(ple, g, toks.data(), M, &prep, &enc);
        const double res2 = tp.resident(pages);
        std::printf("  M=%u cold: %zu table pages, resident %.3f -> evicted %.3f -> after %.3f | prepare %.2f ms | encode GPU %.3f ms, CPU %.3f ms\n",
                    M, pages.size(), res0, res1, res2, prep, gpu, enc);
        std::vector<double> preps, gpus, encs;
        for (int i = 0; i < 30; ++i) {
            ple.reset();
            gpus.push_back(run_chunk(ple, g, toks.data(), M, &prep, &enc));
            preps.push_back(prep);
            encs.push_back(enc);
        }
        std::printf("  M=%u warm (30 runs, resident %.3f): prepare median %.3f ms (min %.3f) | encode GPU median %.3f ms (min %.3f), CPU %.3f ms\n",
                    M, tp.resident(pages), median(preps), *std::min_element(preps.begin(), preps.end()), median(gpus),
                    *std::min_element(gpus.begin(), gpus.end()), median(encs));
    }
    // M = 1: decode steps of a fresh sequence, 64 tokens.
    {
        const uint32_t N = 64;
        std::vector<int32_t> toks(N);
        for (auto& t : toks) t = tok(rng);
        std::vector<int64_t> hist(2, pc.eos_token_id);
        std::vector<uint32_t> rows(static_cast<size_t>(H.heads) * N);
        H.rows(toks.data(), N, hist, rows.data());   // the same rows as N single-token steps
        const auto pages = tp.pages_of(rows, N);
        const double res0 = tp.resident(pages);
        tp.evict(pages);
        const double res1 = tp.resident(pages);
        for (int pass = 0; pass < 2; ++pass) {
            ple.reset();
            std::vector<double> preps, gpus, encs;
            for (uint32_t i = 0; i < N; ++i) {
                double prep = 0, enc = 0;
                gpus.push_back(run_chunk(ple, g, toks.data() + i, 1, &prep, &enc));
                preps.push_back(prep);
                encs.push_back(enc);
            }
            double pmean = 0;
            for (double v : preps) pmean += v / N;
            if (pass == 0)
                std::printf("  M=1 cold (%u steps, %zu pages, resident %.3f -> evicted %.3f): prepare median %.3f ms, mean %.3f, max %.3f | encode GPU median %.3f ms\n",
                            N, pages.size(), res0, res1, median(preps), pmean, *std::max_element(preps.begin(), preps.end()), median(gpus));
            else
                std::printf("  M=1 warm (%u steps, resident %.3f): prepare median %.3f ms, mean %.3f, max %.3f | encode GPU median %.3f ms (min %.3f), CPU %.3f ms\n",
                            N, tp.resident(pages), median(preps), pmean, *std::max_element(preps.begin(), preps.end()), median(gpus),
                            *std::min_element(gpus.begin(), gpus.end()), median(encs));
        }
    }
}

int main(int argc, char** argv) {
    std::string model, ref, ref_bf16, hash_file;
    bool net = true, timing = true, gpu = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value"); return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--ref") ref = next();
        else if (a == "--ref-bf16") ref_bf16 = next();
        else if (a == "--hash") hash_file = next();
        else if (a == "--no-net") net = false;
        else if (a == "--no-timing") timing = false;
        else if (a == "--no-gpu") gpu = false;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (hash_file.empty() || (gpu && (model.empty() || ref.empty() || ref_bf16.empty()))) {
        std::fprintf(stderr, "usage: %s --hash FILE --model DIR --ref REFDUMP_F32 --ref-bf16 REFDUMP_BF16 [--no-net] [--no-timing] [--no-gpu]\n", argv[0]);
        return 2;
    }
    try {
        q4m::PleConfig pc;   // layer 1, ple_index 0, the config.json / config.py values
        q4m::Dims d;
        q4m::PleHashConfig hc;
        hc.vocab_size = pc.vocab_size;
        hc.ngram_vocab_size_base = pc.ngram_vocab_size_base;
        hc.seed = pc.seed;
        hc.ngram_size = pc.ngram_size;
        hc.heads_per_ngram = pc.heads_per_ngram;
        hc.ple_index = pc.ple_index;
        hc.eos = pc.eos_token_id;
        test_hash(q4m::PleHash(hc), hash_file, net);
        if (gpu) {
            mi::MetalContext ctx;
            Gpu g;
            g.dev = (id<MTLDevice>)ctx.device();
            g.q = (id<MTLCommandQueue>)ctx.queue();
            g.h = [g.dev newBufferWithLength:static_cast<size_t>(d.max_rows) * d.HC * d.D * sizeof(float) options:MTLResourceStorageModeShared];
            const RefData r = load_ref(ref, ref_bf16, d.HC * d.D);
            std::printf("\n[data] p_chat: %u prefill rows + dec0 + dec1, ids %d .. %d\n", r.P, r.ids.front(), r.ids.back());
            test_accuracy(g, model, r, pc, d, /*unaligned=*/true);
            test_accuracy(g, model, r, pc, d, /*unaligned=*/false);
            if (timing) {
                test_timing(g, model, r, pc, d, /*readahead=*/false, 20261204u);
                test_timing(g, model, r, pc, d, /*readahead=*/true, 20261205u);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 1;
    }
    std::printf("\ntest_qwen4_ple: %s (%d failures)\n", fails == 0 ? "ok" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
