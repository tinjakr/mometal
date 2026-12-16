// Qwen4-35B-A3B whole-model checks of the default setup (ANE prefill and DFlash 2) against the GPU-only model without
// the drafter. One mode per run:
//   synthetic self-contained small-dimensions synthetic parity + QTIP-MoE test (no external weights required).
//   turns    a short DFlash-decoded turn (p_chat) whose last draft round was rejected, or fully accepted, then a turn of
//            1001 or 1024 tokens (one ANE pair), 24 more tokens of speculative decode and 16 teacher-forced steps; the
//            whole sequence must repeat bit for bit after reset(). The ANE model without the drafter (the same prefill
//            path) and the GPU-only model are fed the same tokens: the long turn's logits and the teacher-forced logits
//            must agree (median KL, positions above 0.3 nats, top-1), and so must the speculative tokens with their
//            argmax; against the GPU-only model, as closely as the ANE model without DFlash does.
//   pairs    ANE prefill of 1001, 1024, 1025 and 1537 tokens (odd and even chunk pairs): the logits of every position
//            (MOMETAL_QWEN4_DUMP) repeat bit for bit, and their KL against the GPU-only prefill stays small at every
//            position (the rows on both sides of the pair's split are reported).
//   abort    MOMETAL_QWEN4_TEST_THROW=<layer> makes a call fail part-way (an ANE pair with a DFlash verify pending, at
//            its first layer and at layer 20; a 300-row GPU chunk; a speculative round; a one-token step): the
//            exception reaches the caller, no encoder is left open (Metal would abort the process), the model is at
//            position 0, and the same sequence run afterwards matches one that never failed bit for bit.
//   cache    state save/load round-trip parity (disk + RAM prefix cache) across turns and resets.
// Loads the whole model, one instance at a time. The DFlash 2 drafter comes from MOMETAL_QWEN4_DFLASH or
// Qwen4Model::find_dflash, the ANE packs from MOMETAL_QWEN4_ANE or the default cache directory (checked with
// verify_ane_linear_packs); a mode that needs a missing one fails. Dumps go to a temporary directory (up to about 8 GB
// at once for `pairs`) and are removed.
//
// Run: build/test_qwen4_model [synthetic] | turns|pairs|abort|cache MODEL_DIR REFDUMP_F32_DIR [QSA_REF_DIR]
// tests/qwen4_ref_test.sh passes them from MOMETAL_QWEN4_REF and MOMETAL_QWEN4_QSA_REF (n4096_tokens.i32 and
// n8192_tokens.i32 from there; without it the long prompts repeat p_1900).
#import <Foundation/Foundation.h>

#include "ane_builder.hpp"
#include "metal_ctx.hpp"
#include "qwen4.hpp"
#include "qwen4_ple_hash.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct ScopedTestCacheDirs {
    std::string root;
    struct SavedEnv {
        const char* name = nullptr;
        bool had = false;
        std::string prev;
    };
    std::vector<SavedEnv> saved;

    explicit ScopedTestCacheDirs(const char* prefix) {
        std::string tmpl = (fs::temp_directory_path() / (std::string(prefix) + "_XXXXXX")).string();
        char* p = ::mkdtemp(tmpl.data());
        if (!p) throw std::runtime_error("mkdtemp failed for cache isolation");
        root = p;
        const std::string tile_dir = root + "/tile";
        const std::string ane_dir  = root + "/ane";
        const std::string pso_dir  = root + "/pso";
        const std::string df_dir   = root + "/dflash";
        std::error_code ec;
        fs::create_directories(tile_dir, ec);
        fs::create_directories(ane_dir, ec);
        fs::create_directories(pso_dir, ec);
        fs::create_directories(df_dir, ec);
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
            fs::remove_all(root, ec);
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

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

std::vector<int> read_i32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize n = f.tellg();
    std::vector<int> v(static_cast<size_t>(n / 4));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

// A read-only mapping of a whole file.
struct Mapped {
    const uint8_t* p = nullptr;
    size_t n = 0;
    explicit Mapped(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        ::fstat(fd, &st);
        n = static_cast<size_t>(st.st_size);
        if (n > 0) {
            void* m = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error("cannot map " + path);
            }
            p = static_cast<const uint8_t*>(m);
        }
        ::close(fd);
    }
    ~Mapped() {
        if (p) ::munmap(const_cast<uint8_t*>(p), n);
    }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    const float* f32() const { return reinterpret_cast<const float*>(p); }
};

int argmax(const float* l, int V) { return static_cast<int>(std::max_element(l, l + V) - l); }

// KL(P || Q) in nats for the softmaxes of logits p (reference) and q.
double kl(const float* p, const float* q, int V) {
    double mp = -INFINITY, mq = -INFINITY;
    for (int i = 0; i < V; ++i) {
        mp = std::max(mp, double(p[i]));
        mq = std::max(mq, double(q[i]));
    }
    double sp = 0, sq = 0;
    for (int i = 0; i < V; ++i) {
        sp += std::exp(double(p[i]) - mp);
        sq += std::exp(double(q[i]) - mq);
    }
    const double lp = mp + std::log(sp), lq = mq + std::log(sq);
    double k = 0;
    for (int i = 0; i < V; ++i) {
        const double a = double(p[i]) - lp;
        k += std::exp(a) * (a - (double(q[i]) - lq));
    }
    return std::max(k, 0.0);
}

struct Env {
    std::string model, ref, qsa, ane, mtp, tmp;
    std::vector<int> p_chat, p_long;   // p_1900
    std::vector<int> n4096, n8192;
};

std::unique_ptr<mi::Qwen4Model> load(mi::MetalContext& ctx, const Env& E, bool ane, bool spec) {
    mi::Qwen4AneConfig a;
    if (ane) a.dir = E.ane;
    auto m = std::make_unique<mi::Qwen4Model>(ctx, E.model, mi::Qwen4Model::kDefaultMaxContext, a, "", 0,
                                              /*enable_pld=*/true, /*kv_bits=*/8, spec ? E.mtp : "off");
    if (ane && !m->ane_prefill()) throw std::runtime_error("the ANE packs did not load from " + E.ane);
    if (spec && !m->has_mtp()) throw std::runtime_error("the DFlash 2 drafter did not load from " + E.mtp);
    std::printf("[model] ANE %s, DFlash %s\n", m->ane_prefill() ? "on" : "off", m->has_mtp() ? "on" : "off");
    return m;
}

// One forward call that writes the debug dump (logits of the last `keep` positions, argmax of every position) into dir.
const float* dumped_forward(mi::Qwen4Model& m, const std::string& dir, const int* t, int n, uint32_t keep) {
    fs::create_directories(dir);
    ::setenv("MOMETAL_QWEN4_DUMP", dir.c_str(), 1);
    ::setenv("MOMETAL_QWEN4_DUMP_LAST", std::to_string(keep).c_str(), 1);
    const float* l = nullptr;
    try {
        @autoreleasepool {
            l = m.forward(t, n);
        }
    } catch (...) {
        ::unsetenv("MOMETAL_QWEN4_DUMP");
        ::unsetenv("MOMETAL_QWEN4_DUMP_LAST");
        throw;
    }
    ::unsetenv("MOMETAL_QWEN4_DUMP");
    ::unsetenv("MOMETAL_QWEN4_DUMP_LAST");
    return l;
}

const float* fwd(mi::Qwen4Model& m, const int* t, int n, int* am = nullptr) {
    @autoreleasepool {
        return m.forward(t, n, am);
    }
}

std::vector<int> mtp_round(mi::Qwen4Model& m, int anchor, mi::StepStats* st = nullptr) {
    std::vector<int> b;
    @autoreleasepool {
        m.forward_mtp_greedy(anchor, b, st);
    }
    return b;
}

// ------------------------------------------------------------------------------------------------ turns
struct Turn {
    std::vector<int> ids1;    // p_chat's argmax, then the MTP rounds' tokens (the last one not yet fed)
    std::vector<float> l2;    // logits after the long turn ([ids1.back()] + p2[0, N2))
    std::vector<int> g;       // its argmax, then 24 MTP tokens
    std::vector<float> l4;    // 16 teacher-forced steps with p2[N2, N2 + 16) after g[0, 24)
};

Turn run_turn(mi::Qwen4Model& m, const Env& E, int N2, bool reject) {
    const int V = m.info().vocab_size;
    Turn o;
    m.reset();
    int t = -1;
    fwd(m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
    o.ids1 = {t};
    bool found = false;
    for (int r = 0; r < 400 && !found; ++r) {
        mi::StepStats st{};
        for (int x : mtp_round(m, o.ids1.back(), &st)) o.ids1.push_back(x);
        found = o.ids1.size() >= 24 && st.mtp_drafted > 0 && (reject ? st.mtp_accepted < st.mtp_drafted : st.mtp_accepted == st.mtp_drafted);
    }
    if (!found) throw std::runtime_error(std::string("no ") + (reject ? "rejected" : "fully accepted") + " draft round in 400 rounds");
    std::vector<int> in{o.ids1.back()};
    in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + N2);
    int a2 = -1;
    const float* l = fwd(m, in.data(), static_cast<int>(in.size()), &a2);
    o.l2.assign(l, l + V);
    o.g = {a2};
    while (o.g.size() < 25) {
        m.set_max_spec_tokens(25 - static_cast<int>(o.g.size()));
        for (int x : mtp_round(m, o.g.back())) o.g.push_back(x);
    }
    m.set_max_spec_tokens(0);
    for (int j = 0; j < 16; ++j) {
        const int x = E.p_long[static_cast<size_t>(N2 + j)];
        l = fwd(m, &x, 1);
        o.l4.insert(o.l4.end(), l, l + V);
    }
    return o;
}

// The same tokens through a model without MTP rounds: one-token steps where the turn decoded.
struct TurnRef {
    std::vector<float> l2, l4;
    std::vector<int> g_argmax;   // argmax after feeding g[j], j < 24
};

TurnRef run_turn_ref(mi::Qwen4Model& m, const Env& E, int N2, const Turn& t) {
    const int V = m.info().vocab_size;
    TurnRef r;
    m.reset();
    fwd(m, E.p_chat.data(), static_cast<int>(E.p_chat.size()));
    for (size_t j = 0; j + 1 < t.ids1.size(); ++j) fwd(m, &t.ids1[j], 1);
    std::vector<int> in{t.ids1.back()};
    in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + N2);
    const float* l = fwd(m, in.data(), static_cast<int>(in.size()));
    r.l2.assign(l, l + V);
    for (size_t j = 0; j + 1 < t.g.size(); ++j) {
        int a = -1;
        fwd(m, &t.g[j], 1, &a);
        r.g_argmax.push_back(a);
    }
    for (int j = 0; j < 16; ++j) {
        const int x = E.p_long[static_cast<size_t>(N2 + j)];
        l = fwd(m, &x, 1);
        r.l4.insert(r.l4.end(), l, l + V);
    }
    return r;
}

void mode_turns(mi::MetalContext& ctx, const Env& E) {
    struct Case { int N2; bool reject; };
    const Case cases[] = {{1000, false}, {1023, false}, {1000, true}, {1023, true}};
    std::vector<Turn> runs;
    std::vector<bool> ran;
    {
        auto m = load(ctx, E, true, true);
        for (const Case& c : cases) {
            const std::string name = fmt("turn %d tokens after a %s round", c.N2 + 1, c.reject ? "rejected" : "fully accepted");
            try {
                Turn a = run_turn(*m, E, c.N2, c.reject);
                Turn b = run_turn(*m, E, c.N2, c.reject);
                check(a.ids1 == b.ids1 && a.l2 == b.l2 && a.g == b.g && a.l4 == b.l4,
                      name + fmt(": ANE+MTP repeats bit for bit after reset() (%zu tokens before the turn)", a.ids1.size()));
                runs.push_back(std::move(a));
                ran.push_back(true);
            } catch (const std::exception& e) {
                check(false, name + ": ANE+MTP run throws: " + e.what());
                runs.emplace_back();
                ran.push_back(false);
                m->reset();
            }
        }
    }
    // The same tokens through the ANE model without the MTP head (the same prefill path, one-token steps where the turn
    // decoded) and through the GPU-only model.
    std::vector<TurnRef> ane_ref, gpu_ref;
    for (int k = 0; k < 2; ++k) {
        auto r = load(ctx, E, k == 0, false);
        for (size_t i = 0; i < runs.size(); ++i)
            (k == 0 ? ane_ref : gpu_ref).push_back(ran[i] ? run_turn_ref(*r, E, cases[i].N2, runs[i]) : TurnRef{});
    }
    int V = 0;
    for (size_t i = 0; i < runs.size(); ++i)
        if (ran[i]) V = static_cast<int>(runs[i].l2.size());
    // Over the long turn's last logits and the 16 teacher-forced steps (17 positions): the median KL and the positions
    // above 0.3 nats rather than the mean and the maximum, since a near tie (two tokens within rounding of each other)
    // can flip on any change of rounding and show 1-2 nats at its position alone.
    struct Cmp { double kmed, kmax; int big, top1, agree; std::string per; };
    auto cmp = [&](const TurnRef& r, const Turn& t) {
        Cmp c{0, 0, 0, 0, 0, ""};
        std::vector<double> ks;
        for (int j = -1; j < 16; ++j) {
            const float* a = j < 0 ? r.l2.data() : r.l4.data() + size_t(j) * V;
            const float* b = j < 0 ? t.l2.data() : t.l4.data() + size_t(j) * V;
            const double k = kl(a, b, V);
            ks.push_back(k);
            c.kmax = std::max(c.kmax, k);
            c.big += k > 0.3;
            c.top1 += argmax(a, V) == argmax(b, V);
            c.per += fmt("%s%.1e%s", j < 0 ? "" : " ", k, argmax(a, V) == argmax(b, V) ? "" : "*");
        }
        std::sort(ks.begin(), ks.end());
        c.kmed = ks[ks.size() / 2];
        for (size_t j = 0; j < r.g_argmax.size() && j + 1 < t.g.size(); ++j) c.agree += r.g_argmax[j] == t.g[j + 1];
        return c;
    };
    for (size_t i = 0; i < runs.size(); ++i) {
        if (!ran[i]) continue;
        const Case& c = cases[i];
        const std::string name = fmt("turn %d tokens after a %s round", c.N2 + 1, c.reject ? "rejected" : "fully accepted");
        // ANE+MTP against ANE without MTP: only the verify rows' rounding and the commit differ.
        const Cmp a = cmp(ane_ref[i], runs[i]);
        check(a.kmed < 0.05 && a.big <= 1 && a.top1 >= 14 && a.agree >= 21,
              name + fmt(": ANE+MTP vs ANE without MTP over the turn's last logits and 16 teacher-forced steps: KL median %.3e "
                         "(bar 0.05), above 0.3 at %d (bar 1), max %.3e; top-1 %d/17 (bar 14); MTP tokens equal to its argmax "
                         "%d/24 (bar 21)",
                         a.kmed, a.big, a.kmax, a.top1, a.agree));
        std::printf("       KL per position (* top-1 differs): vs ANE without MTP %s\n", a.per.c_str());
        // Against the GPU-only model: as close as the ANE model without MTP is (its FP16 projections set the floor).
        const Cmp g = cmp(gpu_ref[i], runs[i]);
        const Cmp f = cmp(gpu_ref[i], Turn{{}, ane_ref[i].l2, {}, ane_ref[i].l4});
        check(g.kmed <= 2 * f.kmed + 0.01 && g.big <= f.big + 1 && g.top1 >= f.top1 - 2 && g.agree >= 20,
              name + fmt(": ANE+MTP vs GPU-only: KL median %.3e, above 0.3 at %d, max %.3e, top-1 %d/17, MTP tokens equal to "
                         "its argmax %d/24; ANE without MTP vs GPU-only: KL median %.3e, above 0.3 at %d, max %.3e, top-1 %d/17 "
                         "(bars: median <= 2x + 0.01, above 0.3 <= its + 1, top-1 >= its - 2, tokens 20)",
                         g.kmed, g.big, g.kmax, g.top1, g.agree, f.kmed, f.big, f.kmax, f.top1));
        std::printf("       KL per position: ANE+MTP vs GPU-only %s\n       ANE without MTP vs GPU-only %s\n", g.per.c_str(), f.per.c_str());
    }
}

// ------------------------------------------------------------------------------------------------ pairs
void mode_pairs(mi::MetalContext& ctx, const Env& E) {
    const int Ns[] = {1001, 1024, 1025, 1537};
    const std::string dir = E.tmp + "/pairs";
    {
        auto g = load(ctx, E, false, false);
        for (int N : Ns) {
            g->reset();
            dumped_forward(*g, dir + "/gpu_" + std::to_string(N), E.p_long.data(), N, static_cast<uint32_t>(N));
        }
    }
    auto m = load(ctx, E, true, true);
    const int V = m->info().vocab_size;
    for (int N : Ns) {
        const int MA = (N + 1) / 2;
        const std::string a0 = dir + "/ane0_" + std::to_string(N), a1 = dir + "/ane1_" + std::to_string(N),
                          gd = dir + "/gpu_" + std::to_string(N);
        m->reset();
        dumped_forward(*m, a0, E.p_long.data(), N, static_cast<uint32_t>(N));
        m->reset();
        dumped_forward(*m, a1, E.p_long.data(), N, static_cast<uint32_t>(N));
        {
            Mapped l0(a0 + "/f0_logits.f32"), l1(a1 + "/f0_logits.f32"), r0(a0 + "/f0_argmax.i32"), r1(a1 + "/f0_argmax.i32");
            const bool same = l0.n == size_t(N) * V * 4 && l0.n == l1.n && std::memcmp(l0.p, l1.p, l0.n) == 0 && r0.n == r1.n &&
                              std::memcmp(r0.p, r1.p, r0.n) == 0;
            size_t first = 0;
            if (!same && l0.n == l1.n)
                while (first < size_t(N) * V && l0.f32()[first] == l1.f32()[first]) ++first;
            check(same, fmt("ANE prefill of %d tokens (%d + %d): logits of every position repeat bit for bit%s", N, MA, N - MA,
                            same ? "" : fmt(" (first difference at position %zu)", first / size_t(V)).c_str()));
            Mapped lg(gd + "/f0_logits.f32");
            if (lg.n != l0.n) throw std::runtime_error("dump sizes differ");
            double sum[2] = {0, 0}, kmax = 0;
            int at = 0, top1 = 0, over1 = 0;
            std::vector<double> k(static_cast<size_t>(N));
            for (int i = 0; i < N; ++i) {
                const float* p = lg.f32() + size_t(i) * V;
                const float* q = l0.f32() + size_t(i) * V;
                k[size_t(i)] = kl(p, q, V);
                sum[i < MA ? 0 : 1] += k[size_t(i)];
                if (k[size_t(i)] > kmax) {
                    kmax = k[size_t(i)];
                    at = i;
                }
                top1 += argmax(p, V) == argmax(q, V);
                over1 += k[size_t(i)] > 1.0;
            }
            // The FP16 projections alone give chunk means of 1-3e-2 and a few positions near or above 1 nat (1024
            // tokens, whose pair halves are equal: max 0.67).
            const double mA = sum[0] / MA, mB = sum[1] / (N - MA);
            check(mA < 0.04 && mB < 0.04 && over1 * 200 <= N && k[size_t(MA - 1)] < 0.3 && k[size_t(MA)] < 0.3,
                  fmt("ANE prefill of %d tokens vs GPU-only, KL at every position: mean chunk A %.3e, chunk B %.3e (bar 0.04); "
                      "at the split %.3e | %.3e (bar 0.3); above 1 nat at %d positions (bar 0.5%%), max %.3e at %d; top-1 %.2f%%",
                      N, mA, mB, k[size_t(MA - 1)], k[size_t(MA)], over1, kmax, at, 100.0 * top1 / N));
        }
        std::error_code ec;
        fs::remove_all(a0, ec);
        fs::remove_all(a1, ec);
        fs::remove_all(gd, ec);
        // Without the dump: the state after the prefill, through 8 decode steps.
        std::vector<float> s[2];
        for (int rep = 0; rep < 2; ++rep) {
            m->reset();
            int t = -1;
            fwd(*m, E.p_long.data(), N, &t);
            for (int j = 0; j < 8; ++j) {
                const float* l = fwd(*m, &t, 1, &t);
                s[rep].insert(s[rep].end(), l, l + V);
            }
        }
        check(s[0] == s[1], fmt("ANE prefill of %d tokens: 8 decode steps after it repeat bit for bit", N));
    }
}

// ------------------------------------------------------------------------------------------------ abort
struct Seq {
    std::vector<int> ids;
    std::vector<float> l2, l3;
    bool operator==(const Seq& o) const { return ids == o.ids && l2 == o.l2 && l3 == o.l3; }
};

// From position 0 (no reset() here): p_chat, MTP rounds to 24 tokens, a 1001-token turn (ANE pair, with the last round's
// commit pending), 8 one-token steps.
Seq run_seq(mi::Qwen4Model& m, const Env& E) {
    const int V = m.info().vocab_size;
    Seq s;
    int t = -1;
    fwd(m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
    s.ids = {t};
    while (s.ids.size() < 24)
        for (int x : mtp_round(m, s.ids.back())) s.ids.push_back(x);
    std::vector<int> in{s.ids.back()};
    in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + 1000);
    const float* l = fwd(m, in.data(), static_cast<int>(in.size()), &t);
    s.l2.assign(l, l + V);
    for (int j = 0; j < 8; ++j) {
        l = fwd(m, &t, 1, &t);
        s.l3.insert(s.l3.end(), l, l + V);
    }
    return s;
}

void mode_abort(mi::MetalContext& ctx, const Env& E) {
    auto m = load(ctx, E, true, true);
    m->reset();
    const Seq ref = run_seq(*m, E);
    auto expect_throw = [&](const std::string& what, int layer, const std::function<void()>& f) {
        ::setenv("MOMETAL_QWEN4_TEST_THROW", std::to_string(layer).c_str(), 1);
        std::string err;
        @autoreleasepool {   // drained here: an encoder left open would now abort the process (Metal's assertion)
            try {
                f();
            } catch (const std::exception& e) {
                err = e.what();
            }
        }
        ::unsetenv("MOMETAL_QWEN4_TEST_THROW");
        check(!err.empty() && m->position() == 0, what + ": the call throws (" + (err.empty() ? std::string("nothing") : err) +
                                                       fmt(") and leaves the model at position %d", m->position()));
        Seq s;
        try {
            s = run_seq(*m, E);
        } catch (const std::exception& e) {
            check(false, what + ": the sequence after it throws: " + e.what());
            m->reset();
            return;
        }
        check(s == ref, what + ": the sequence run after it matches a run that never failed bit for bit");
    };
    // An ANE pair with a verify commit pending, failing at its first layer (nothing committed yet, the ANE packs of
    // both chunks queued) and at layer 20 (command buffers committed, ANE work in flight).
    for (int layer : {0, 20}) {
        m->reset();
        int t = -1;
        fwd(*m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
        std::vector<int> ids{t};
        while (ids.size() < 24)
            for (int x : mtp_round(*m, ids.back())) ids.push_back(x);
        std::vector<int> in{ids.back()};
        in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + 1000);
        expect_throw(fmt("ANE pair failing at layer %d", layer), layer, [&]() { fwd(*m, in.data(), static_cast<int>(in.size())); });
    }
    m->reset();
    expect_throw("300-row GPU chunk failing at layer 20", 20, [&]() { fwd(*m, E.p_long.data(), 300); });
    {
        m->reset();
        int t = -1;
        fwd(*m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
        std::vector<int> ids{t};
        while (ids.size() < 8)
            for (int x : mtp_round(*m, ids.back())) ids.push_back(x);
        expect_throw("MTP round failing at layer 5", 5, [&]() { mtp_round(*m, ids.back()); });
    }
    {
        m->reset();
        int t = -1;
        fwd(*m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
        expect_throw("one-token step failing at layer 5", 5, [&]() { fwd(*m, &t, 1); });
    }
}

void mode_cache(mi::MetalContext& ctx, const Env& E) {
    auto m = load(ctx, E, true, true);
    const int V = m->info().vocab_size;

    auto run_branch = [&](const std::vector<int>& suffix, int mtp_steps, int tf_steps, std::vector<int>& out_ids,
                          std::vector<float>& out_logits) {
        out_ids.clear();
        out_logits.clear();
        int t = -1;
        const float* l = fwd(*m, suffix.data(), static_cast<int>(suffix.size()), &t);
        out_logits.insert(out_logits.end(), l, l + V);
        out_ids.push_back(t);
        for (int s = 0; s < mtp_steps; ++s) {
            for (int x : mtp_round(*m, out_ids.back())) out_ids.push_back(x);
        }
        int cur = out_ids.back();
        for (int s = 0; s < tf_steps; ++s) {
            l = fwd(*m, &cur, 1, &cur);
            out_logits.insert(out_logits.end(), l, l + V);
            out_ids.push_back(cur);
        }
    };

    // Case 1: Non-page-aligned snapshot past QSA sparse threshold (pos = 2101, pos % 32 = 21, pos % 4 = 1).
    const std::vector<int> prefix1(E.n4096.begin(), E.n4096.begin() + 2101);
    const std::vector<int> branch_a(E.n4096.begin() + 2200, E.n4096.begin() + 2237);
    const std::vector<int> branch_b(E.n4096.begin() + 2400, E.n4096.begin() + 2441);

    std::vector<int> ref_b_ids;
    std::vector<float> ref_b_logits;
    m->reset();
    m->clear_ram_snapshots();
    fwd(*m, prefix1.data(), static_cast<int>(prefix1.size()));
    run_branch(branch_b, 6, 4, ref_b_ids, ref_b_logits);

    // Prefill prefix1, save RAM snapshot and MICACHE3 disk checkpoint, diverge on branch_a, then restore RAM snapshot and run branch_b.
    const std::string cache_path = E.tmp + "/qwen4_p2101.micache";
    m->reset();
    m->clear_ram_snapshots();
    fwd(*m, prefix1.data(), static_cast<int>(prefix1.size()));
    check(m->position() == 2101, fmt("cache case 1: prefill pos=%d == 2101", m->position()));
    check(m->save_ram_snapshot(prefix1), "cache case 1: save_ram_snapshot at pos 2101");
    check(m->save_state_to_file(cache_path, prefix1), "cache case 1: save_state_to_file at pos 2101");
    m->wait_pending_save();
    check(!m->has_pending_save() && fs::exists(cache_path) && fs::file_size(cache_path) > 0,
          "cache case 1: MICACHE3 file written and flushed");

    // Diverge along branch_a (mutates partial page 65 via COW + allocates new pages + mutates GDN/PLE/MTP/ring).
    std::vector<int> a_ids;
    std::vector<float> a_logits;
    run_branch(branch_a, 6, 2, a_ids, a_logits);

    // Restore RAM snapshot for prefix1 + branch_b and verify bit-exact match vs fresh run.
    std::vector<int> target_b = prefix1;
    target_b.insert(target_b.end(), branch_b.begin(), branch_b.end());
    std::vector<int> restored_toks;
    const int matched_ram = m->restore_best_ram_snapshot(target_b, restored_toks);
    check(matched_ram == 2101 && m->position() == 2101 && restored_toks == prefix1,
          fmt("cache case 1: restore_best_ram_snapshot matched=%d pos=%d", matched_ram, m->position()));
    std::vector<int> got_b_ram_ids;
    std::vector<float> got_b_ram_logits;
    run_branch(branch_b, 6, 4, got_b_ram_ids, got_b_ram_logits);
    check(got_b_ram_ids == ref_b_ids && got_b_ram_logits == ref_b_logits,
          "cache case 1: RAM COW restore at pos 2101 (QSA sparse + partial page) matches fresh run bit for bit");

    // Cold MICACHE3 restore after full reset + clear_ram_snapshots.
    m->reset();
    m->clear_ram_snapshots();
    std::vector<int> disk_toks;
    check(m->load_state_from_file(cache_path, disk_toks) && m->position() == 2101 && disk_toks == prefix1,
          fmt("cache case 1: load_state_from_file restored pos=%d", m->position()));
    std::vector<int> got_b_disk_ids;
    std::vector<float> got_b_disk_logits;
    run_branch(branch_b, 6, 4, got_b_disk_ids, got_b_disk_logits);
    check(got_b_disk_ids == ref_b_ids && got_b_disk_logits == ref_b_logits,
          "cache case 1: MICACHE3 disk restore at pos 2101 matches fresh run bit for bit");

    // Corrupt 1 byte inside MICACHE3 payload and verify checksum rejects it cleanly.
    {
        std::fstream f(cache_path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(0, std::ios::end);
        const std::streamoff sz = f.tellg();
        const std::streamoff flip_pos = sz / 2;
        char c = 0;
        f.seekg(flip_pos);
        f.read(&c, 1);
        c ^= 0x5A;
        f.seekp(flip_pos);
        f.write(&c, 1);
        f.flush();
    }
    m->reset();
    disk_toks.clear();
    check(!m->load_state_from_file(cache_path, disk_toks) && m->position() == 0,
          "cache case 1: corrupted MICACHE3 file rejected cleanly");

    // Case 2: Page-aligned AND CR-aligned snapshot (pos = 2080, pos % 32 == 0, pos % 4 == 0) with active MTP pend == 2,
    // forcing MTP pending-row rewrite of row 2079 (sealed page 64 in mtp_pool) across two diverging branches + restoring Branch A!
    m->reset();
    m->clear_ram_snapshots();
    int tok = -1;
    std::vector<int> hist_2080(E.n4096.begin(), E.n4096.begin() + 2068);
    fwd(*m, hist_2080.data(), static_cast<int>(hist_2080.size()), &tok);
    while (m->position() < 2080) {
        if (2080 - m->position() >= 2) {
            const std::vector<int> emitted = mtp_round(*m, tok);
            hist_2080.push_back(tok);
            for (size_t i = 0; i + 1 < emitted.size(); ++i) hist_2080.push_back(emitted[i]);
            tok = emitted.back();
        } else {
            hist_2080.push_back(tok);
            fwd(*m, &tok, 1, &tok);
        }
    }
    // Trim if an accepted 2-token MTP round landed at 2081? No: the loop condition `2080 - pos >= 2` guarantees <= 2080.
    check(m->position() == 2080 && static_cast<int>(hist_2080.size()) == 2080,
          fmt("cache case 2: reached exact boundary pos=%d hist=%zu", m->position(), hist_2080.size()));
    check(m->save_ram_snapshot(hist_2080), "cache case 2: save_ram_snapshot at pos 2080 (mod 32 == 0, MTP active)");

    // Choose two branches whose first token differs from `tok` (the MTP guess), forcing MTP pend_row rewrite of row 2079!
    std::vector<int> fork_a(E.n4096.begin() + 2600, E.n4096.begin() + 2620);
    std::vector<int> fork_b(E.n4096.begin() + 2800, E.n4096.begin() + 2835);
    if (fork_a[0] == tok) fork_a[0] = (tok + 7) % V;
    if (fork_b[0] == tok || fork_b[0] == fork_a[0]) fork_b[0] = (tok + 13) % V;

    // Run Branch A, then save Snapshot A at pos 2100.
    int ta = -1;
    fwd(*m, fork_a.data(), static_cast<int>(fork_a.size()), &ta);
    std::vector<int> hist_a = hist_2080;
    hist_a.insert(hist_a.end(), fork_a.begin(), fork_a.end());
    check(m->position() == 2100 && m->save_ram_snapshot(hist_a), "cache case 2: save Snapshot A at pos 2100");
    std::vector<int> ref_a_cont_ids;
    std::vector<float> ref_a_cont_logits;
    run_branch(std::vector<int>{ta, fork_b[1], fork_b[2]}, 4, 4, ref_a_cont_ids, ref_a_cont_logits);

    // Restore 2080 snapshot and run Branch B (rewrites mtp_pool row 2079 AGAIN!).
    std::vector<int> target_fb = hist_2080;
    target_fb.insert(target_fb.end(), fork_b.begin(), fork_b.end());
    restored_toks.clear();
    const int matched_2080 = m->restore_best_ram_snapshot(target_fb, restored_toks);
    check(matched_2080 == 2080 && m->position() == 2080,
          fmt("cache case 2: restored pos 2080 (matched=%d)", matched_2080));
    std::vector<int> got_fb_ids;
    std::vector<float> got_fb_logits;
    run_branch(fork_b, 4, 4, got_fb_ids, got_fb_logits);

    // Now restore Snapshot A (pos 2100) and confirm Branch B did NOT clobber Snapshot A's pages or MTP pool!
    std::vector<int> target_fa_cont = hist_a;
    target_fa_cont.push_back(ta);
    restored_toks.clear();
    const int matched_a = m->restore_best_ram_snapshot(target_fa_cont, restored_toks);
    check(matched_a == 2100 && m->position() == 2100,
          fmt("cache case 2: restored Snapshot A at pos 2100 (matched=%d)", matched_a));
    std::vector<int> got_a_cont_ids;
    std::vector<float> got_a_cont_logits;
    run_branch(std::vector<int>{ta, fork_b[1], fork_b[2]}, 4, 4, got_a_cont_ids, got_a_cont_logits);
    check(got_a_cont_ids == ref_a_cont_ids && got_a_cont_logits == ref_a_cont_logits,
          "cache case 2: Snapshot A untouched after page-boundary MTP COW fork");

    // Reference fresh run for Branch B from 0 -> hist_2080 -> fork_b (replaying exact same steps to 2080).
    m->reset();
    m->clear_ram_snapshots();
    fwd(*m, E.n4096.data(), 2068, &tok);
    while (m->position() < 2080) {
        if (2080 - m->position() >= 2) {
            const std::vector<int> emitted = mtp_round(*m, tok);
            tok = emitted.back();
        } else {
            fwd(*m, &tok, 1, &tok);
        }
    }
    std::vector<int> ref_fb_ids;
    std::vector<float> ref_fb_logits;
    run_branch(fork_b, 4, 4, ref_fb_ids, ref_fb_logits);
    check(got_fb_ids == ref_fb_ids && got_fb_logits == ref_fb_logits,
          "cache case 2: page-boundary MTP COW fork at pos 2080 matches fresh run bit for bit");

    // Case 3: ANE prefill ending at pos = 2048 (pend == 1) MICACHE3 disk save/load + prefill cancellation salvage.
    const std::vector<int> p2048(E.n4096.begin(), E.n4096.begin() + 2048);
    const std::string cache2048 = E.tmp + "/qwen4_p2048_ane.micache";
    m->reset();
    m->clear_ram_snapshots();
    const float* l2048_ref = fwd(*m, p2048.data(), 2048);
    std::vector<float> ref_2048_logits(l2048_ref, l2048_ref + V);
    check(m->save_state_to_file(cache2048, p2048), "cache case 3: save_state_to_file after 2048 ANE prefill (pend=1)");
    m->wait_pending_save();
    std::vector<int> ref_2048_cont_ids;
    std::vector<float> ref_2048_cont_logits;
    run_branch(branch_b, 4, 4, ref_2048_cont_ids, ref_2048_cont_logits);

    m->reset();
    m->clear_ram_snapshots();
    disk_toks.clear();
    check(m->load_state_from_file(cache2048, disk_toks) && m->position() == 2048 && disk_toks == p2048,
          fmt("cache case 3: load_state_from_file (pend=1) pos=%d", m->position()));
    std::vector<int> got_2048_cont_ids;
    std::vector<float> got_2048_cont_logits;
    run_branch(branch_b, 4, 4, got_2048_cont_ids, got_2048_cont_logits);
    check(got_2048_cont_ids == ref_2048_cont_ids && got_2048_cont_logits == ref_2048_cont_logits,
          "cache case 3: MICACHE3 restore after ANE prefill (pend=1, pos=2048) matches fresh run bit for bit");

    // Prefill cancellation salvage on 8192 tokens (exceeds one 6144-token ANE triple): cancel after the first triple,
    // then resume the remaining tokens and compare against an uninterrupted 8192-token prefill.
    const std::vector<int>& p8192 = E.n8192;
    m->reset();
    const float* l8192_ref = fwd(*m, p8192.data(), 8192);
    std::vector<float> ref_8192_logits(l8192_ref, l8192_ref + V);

    m->reset();
    m->set_prefill_cancel_check([]() { return true; });
    const float* cancelled = fwd(*m, p8192.data(), 8192);
    m->set_prefill_cancel_check({});
    const int saved_pos = m->position();
    check(cancelled == nullptr && m->was_prefill_cancelled() && saved_pos > 0 && saved_pos < 8192,
          fmt("cache case 3: prefill cancel salvaged pos=%d (was_cancelled=%d)", saved_pos, int(m->was_prefill_cancelled())));
    const float* l8192_resumed = fwd(*m, p8192.data() + saved_pos, 8192 - saved_pos);
    std::vector<float> got_8192_logits(l8192_resumed, l8192_resumed + V);
    check(!m->was_prefill_cancelled() && m->position() == 8192 && got_8192_logits == ref_8192_logits,
          "cache case 3: resuming after prefill cancel matches uninterrupted ANE prefill bit for bit");
}

// ------------------------------------------------------------------------------------------------ synthetic mode
// Self-contained GPU end-to-end test for Qwen4 Tile272 auto-upgrade + M=8 Adaptive BTV Tree (greedy & sampled)
// with GDN Tree-WY, FullAttn+QSA, PLE conv tree, and MoE. Runs with no external 35B weights.
namespace syn {

static inline uint64_t sm64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct StWriter {
    struct Entry {
        std::string name, dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> items;

    void add_raw(const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
                 const void* ptr, size_t nbytes) {
        Entry e{name, dtype, std::move(shape), std::vector<uint8_t>(nbytes)};
        std::memcpy(e.bytes.data(), ptr, nbytes);
        items.push_back(std::move(e));
    }

    void add_bf16(const std::string& name, std::vector<int64_t> shape, const std::vector<uint16_t>& v) {
        add_raw(name, "BF16", std::move(shape), v.data(), v.size() * 2u);
    }

    // Tile272-eligible affine Q4_g64 (exponent span <= 7, exact integer B = -k * S for k in 7..10).
    void add_q4_linear(const std::string& pfx, int N, int K, uint64_t& rng, uint32_t exp_base = 117u,
                       bool zipf_rows = false, bool make_ineligible = false) {
        const size_t nw = static_cast<size_t>(N) * static_cast<size_t>(K / 8);
        const size_t ng = static_cast<size_t>(N) * static_cast<size_t>(K / 64);
        const size_t gpr = static_cast<size_t>(K / 64);
        std::vector<uint32_t> w(nw);
        for (size_t i = 0; i < nw; ++i) w[i] = static_cast<uint32_t>(sm64(rng));
        std::vector<uint16_t> s(ng), b(ng);
        for (size_t i = 0; i < ng; ++i) {
            const size_t row = i / gpr;
            uint32_t eo = static_cast<uint32_t>(sm64(rng) & 3u);
            if (zipf_rows) {
                const bool hot = (row == 5u || row == 11u || row == 17u || row == 23u);
                eo = hot ? 4u : static_cast<uint32_t>(sm64(rng) & 1u);
            }
            if (make_ineligible && i == ng - 1u) eo = 8u; // force span=8 -> T288 fallback test!
            const uint32_t mant = static_cast<uint32_t>(sm64(rng) & 127u);
            const uint16_t su = static_cast<uint16_t>(((exp_base + eo) << 7u) | mant);
            s[i] = su;
            const float k = static_cast<float>(7u + (sm64(rng) % 4u));
            b[i] = f32_to_bf16(-k * bf16_to_f32(su));
        }
        add_raw(pfx + ".weight", "U32", {N, K / 8}, w.data(), nw * 4u);
        add_raw(pfx + ".scales", "BF16", {N, K / 64}, s.data(), ng * 2u);
        add_raw(pfx + ".biases", "BF16", {N, K / 64}, b.data(), ng * 2u);
    }

    void add_q4_switch(const std::string& pfx, int E, int N, int K, uint64_t& rng, uint32_t exp_base = 115u) {
        const size_t nw = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K / 8);
        const size_t ng = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K / 64);
        std::vector<uint32_t> w(nw);
        for (size_t i = 0; i < nw; ++i) w[i] = static_cast<uint32_t>(sm64(rng));
        std::vector<uint16_t> s(ng), b(ng);
        for (size_t i = 0; i < ng; ++i) {
            const uint16_t su = static_cast<uint16_t>(((exp_base + (sm64(rng) & 3u)) << 7u) | (sm64(rng) & 127u));
            s[i] = su;
            b[i] = f32_to_bf16(-7.5f * bf16_to_f32(su));
        }
        add_raw(pfx + ".weight", "U32", {E, N, K / 8}, w.data(), nw * 4u);
        add_raw(pfx + ".scales", "BF16", {E, N, K / 64}, s.data(), ng * 2u);
        add_raw(pfx + ".biases", "BF16", {E, N, K / 64}, b.data(), ng * 2u);
    }

    void write_to(const std::string& path) const {
        std::string hdr = "{";
        size_t off = 0u;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            if (i > 0u) hdr += ",";
            hdr += "\"" + it.name + "\":{\"dtype\":\"" + it.dtype + "\",\"shape\":[";
            for (size_t d = 0; d < it.shape.size(); ++d) {
                if (d > 0u) hdr += ",";
                hdr += std::to_string(it.shape[d]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + it.bytes.size()) + "]}";
            off += it.bytes.size();
        }
        hdr += "}";
        const uint64_t hlen = hdr.size();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& it : items) {
            f.write(reinterpret_cast<const char*>(it.bytes.data()), static_cast<std::streamsize>(it.bytes.size()));
        }
    }
};

struct Cfg {
    static constexpr int D = 2048, HC = 4, R = 256, E = 64, K = 4, INTER = 128, SI = 128;
    static constexpr int LAYERS = 4; // L0..L2 GDN (L1 has PLE!), L3 FullAttn+QSA
    static constexpr int HK = 4, HV = 8, DK = 128, DV = 128, CONV_C = 2 * HK * DK + HV * DV;
    static constexpr int HQ = 8, HKV = 2, DH = 256, IH = 4, ID = 128;
    static constexpr int VOCAB = 2048, EOS = 2047;
    static constexpr int PLE_BASE = 256, PLE_DIM = 1024, PLE_NGRAM = 3, PLE_HPN = 4, PLE_CONV_K = 4;
    static constexpr int DF_LAYERS = 2, DF_BLOCK = 8, DF_WIN = 256, DF_HQ = 16, DF_HKV = 2, DF_DH = 128;
    static constexpr int DF_GS = 64, DF_RANK = 64, DF_TOPK = 16, DF_MASK = 2045;
};

static void build_model(const std::string& q4_dir, const std::string& df_dir, int inter_override = Cfg::INTER, int si_override = Cfg::SI) {
    fs::create_directories(q4_dir);
    fs::create_directories(df_dir);
    const int inter = inter_override;
    const int si = si_override;
    uint64_t rng = 0xA37EEB77CAFEBABEull;
    auto rand_bf16 = [&](size_t n, float mag) {
        std::vector<uint16_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            const float u = static_cast<float>(sm64(rng) & 0xFFFFu) / 32767.5f - 1.0f;
            out[i] = f32_to_bf16(u * mag);
        }
        return out;
    };
    auto ones_bf16 = [&](size_t n, float val = 1.0f) { return std::vector<uint16_t>(n, f32_to_bf16(val)); };

    {
        std::ofstream cf(q4_dir + "/config.json", std::ios::trunc);
        cf << "{\n"
           << "  \"model_type\": \"qwen4\",\n"
           << "  \"hidden_size\": " << Cfg::D << ",\n"
           << "  \"hc_count\": " << Cfg::HC << ",\n"
           << "  \"hc_lowrank\": " << Cfg::R << ",\n"
           << "  \"num_experts\": " << Cfg::E << ",\n"
           << "  \"num_experts_per_tok\": " << Cfg::K << ",\n"
           << "  \"moe_intermediate_size\": " << inter << ",\n"
           << "  \"shared_expert_intermediate_size\": " << si << ",\n"
           << "  \"num_hidden_layers\": " << Cfg::LAYERS << ",\n"
           << "  \"full_attention_interval\": 4,\n"
           << "  \"linear_num_key_heads\": " << Cfg::HK << ",\n"
           << "  \"linear_num_value_heads\": " << Cfg::HV << ",\n"
           << "  \"linear_key_head_dim\": " << Cfg::DK << ",\n"
           << "  \"linear_value_head_dim\": " << Cfg::DV << ",\n"
           << "  \"linear_conv_kernel_dim\": 4,\n"
           << "  \"num_attention_heads\": " << Cfg::HQ << ",\n"
           << "  \"num_key_value_heads\": " << Cfg::HKV << ",\n"
           << "  \"head_dim\": " << Cfg::DH << ",\n"
           << "  \"partial_rotary_factor\": 0.25,\n"
           << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"output_gate_type\": \"sigmoid\",\n"
           << "  \"indexer_n_heads\": " << Cfg::IH << ",\n"
           << "  \"indexer_kv_heads\": 1,\n"
           << "  \"indexer_head_dim\": " << Cfg::ID << ",\n"
           << "  \"indexer_compress_ratio\": 4,\n"
           << "  \"indexer_budget\": 2048,\n"
           << "  \"ple_layer_ids\": [2],\n"
           << "  \"ngram_size\": " << Cfg::PLE_NGRAM << ",\n"
           << "  \"heads_per_ngram\": " << Cfg::PLE_HPN << ",\n"
           << "  \"ngram_vocab_size_base\": " << Cfg::PLE_BASE << ",\n"
           << "  \"ple_embed_dim\": " << Cfg::PLE_DIM << ",\n"
           << "  \"ple_conv_kernel_size\": " << Cfg::PLE_CONV_K << ",\n"
           << "  \"vocab_size\": " << Cfg::VOCAB << ",\n"
           << "  \"max_position_embeddings\": 4096,\n"
           << "  \"eos_token_id\": [" << Cfg::EOS << "],\n"
           << "  \"tie_word_embeddings\": false,\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }
    {
        StWriter w;
        const int K_HC = Cfg::HC * Cfg::D;
        w.add_q4_linear("model.embed_tokens", Cfg::VOCAB, Cfg::D, rng, 119u);
        w.add_q4_linear("lm_head", Cfg::VOCAB, Cfg::D, rng, 118u, /*zipf_rows=*/true);
        w.add_bf16("model.hyper_connection_mixer.hc_norm.weight", {K_HC}, ones_bf16(K_HC));
        w.add_q4_linear("model.hyper_connection_mixer.input_mix_weight_down", Cfg::R, K_HC, rng, 117u);
        w.add_q4_linear("model.hyper_connection_mixer.input_mix_weight_up", K_HC, Cfg::R, rng, 117u);

        for (int i = 0; i < Cfg::LAYERS; ++i) {
            const std::string p = "model.layers." + std::to_string(i);
            for (const char* sub : {".attn_hyper_connection", ".mlp_hyper_connection"}) {
                const std::string hp = p + sub;
                w.add_bf16(hp + ".hc_norm.weight", {K_HC}, ones_bf16(K_HC));
                w.add_q4_linear(hp + ".input_mix_weight_down", Cfg::R + Cfg::HC, K_HC, rng, 117u);
                // Mix one T288 fallback on L0 attn_hc.up to verify mixed T272+T288 dispatch inside real model!
                const bool force_t288 = (i == 0 && std::strcmp(sub, ".attn_hyper_connection") == 0);
                w.add_q4_linear(hp + ".input_mix_weight_up", K_HC, Cfg::R, rng, 117u, false, force_t288);
            }
            const std::string mp = p + ".mlp";
            w.add_bf16(mp + ".gate.weight", {Cfg::E, Cfg::D}, rand_bf16(Cfg::E * Cfg::D, 0.05f));
            w.add_q4_switch(mp + ".switch_mlp.gate_proj", Cfg::E, inter, Cfg::D, rng, 115u);
            w.add_q4_switch(mp + ".switch_mlp.up_proj",   Cfg::E, inter, Cfg::D, rng, 115u);
            w.add_q4_switch(mp + ".switch_mlp.down_proj", Cfg::E, Cfg::D, inter, rng, 115u);
            w.add_q4_linear(mp + ".shared_expert.gate_proj", si, Cfg::D, rng, 117u);
            w.add_q4_linear(mp + ".shared_expert.up_proj",   si, Cfg::D, rng, 117u);
            w.add_q4_linear(mp + ".shared_expert.down_proj", Cfg::D, si, rng, 117u);
            w.add_q4_linear(mp + ".shared_expert_gate", 1, Cfg::D, rng, 118u);

            if (i == 1) {
                q4m::PleHashConfig phc{};
                phc.vocab_size = Cfg::VOCAB;
                phc.ngram_vocab_size_base = Cfg::PLE_BASE;
                phc.seed = 1234;
                phc.ngram_size = Cfg::PLE_NGRAM;
                phc.heads_per_ngram = Cfg::PLE_HPN;
                phc.ple_index = 0;
                phc.eos = Cfg::EOS;
                q4m::PleHash ph(phc);
                const int row_dim = Cfg::PLE_DIM / static_cast<int>(ph.heads);
                const std::string pp = p + ".ple";
                for (uint32_t h = 0; h < ph.heads; ++h) {
                    w.add_q4_linear(pp + ".ple_embedding.ngram_embedding." + std::to_string(h),
                                    static_cast<int>(ph.sizes[h]), row_dim, rng, 118u);
                }
                w.add_q4_linear(pp + ".key_proj",   K_HC, Cfg::PLE_DIM, rng, 117u);
                w.add_q4_linear(pp + ".value_proj", Cfg::D, Cfg::PLE_DIM, rng, 117u);
                w.add_bf16(pp + ".norm_key.weight",   {K_HC}, ones_bf16(K_HC));
                w.add_bf16(pp + ".norm_query.weight", {K_HC}, ones_bf16(K_HC));
                w.add_bf16(pp + ".norm_conv.weight",  {K_HC}, ones_bf16(K_HC));
                w.add_bf16(pp + ".conv1d.weight",     {K_HC, Cfg::PLE_CONV_K, 1}, rand_bf16(K_HC * Cfg::PLE_CONV_K, 0.1f));
            }

            if (i < Cfg::LAYERS - 1) {
                const std::string gp = p + ".linear_attn";
                w.add_q4_linear(gp + ".in_proj_qkv", Cfg::CONV_C, Cfg::D, rng, 117u);
                w.add_q4_linear(gp + ".in_proj_z",   Cfg::HV * Cfg::DV, Cfg::D, rng, 117u, false, /*mixed T272+T288 on L0*/ i == 0);
                w.add_q4_linear(gp + ".in_proj_a",   Cfg::HV, Cfg::D, rng, 117u);
                w.add_q4_linear(gp + ".in_proj_b",   Cfg::HV, Cfg::D, rng, 117u);
                w.add_q4_linear(gp + ".out_proj",    Cfg::D, Cfg::HV * Cfg::DV, rng, 117u);
                w.add_bf16(gp + ".conv1d.weight", {Cfg::CONV_C, 4, 1}, rand_bf16(Cfg::CONV_C * 4, 0.1f));
                w.add_bf16(gp + ".A_log",         {Cfg::HV}, ones_bf16(Cfg::HV, -1.0f));
                w.add_bf16(gp + ".dt_bias",       {Cfg::HV}, ones_bf16(Cfg::HV, -1.0f));
                w.add_bf16(gp + ".norm.weight",   {Cfg::DV}, ones_bf16(Cfg::DV));
            } else {
                const std::string ap = p + ".self_attn";
                w.add_q4_linear(ap + ".q_proj", 2 * Cfg::HQ * Cfg::DH, Cfg::D, rng, 117u);
                w.add_q4_linear(ap + ".k_proj", Cfg::HKV * Cfg::DH, Cfg::D, rng, 117u);
                w.add_q4_linear(ap + ".v_proj", Cfg::HKV * Cfg::DH, Cfg::D, rng, 117u);
                w.add_q4_linear(ap + ".o_proj", Cfg::D, Cfg::HQ * Cfg::DH, rng, 117u);
                w.add_bf16(ap + ".q_norm.weight", {Cfg::DH}, ones_bf16(Cfg::DH));
                w.add_bf16(ap + ".k_norm.weight", {Cfg::DH}, ones_bf16(Cfg::DH));
                w.add_q4_linear(ap + ".indexer.index_qk_proj", (Cfg::IH + 1) * Cfg::ID, Cfg::D, rng, 117u);
                w.add_bf16(ap + ".indexer.q_layernorm.weight", {Cfg::ID}, ones_bf16(Cfg::ID));
                w.add_bf16(ap + ".indexer.k_layernorm.weight", {Cfg::ID}, ones_bf16(Cfg::ID));
            }
        }
        w.write_to(q4_dir + "/model.safetensors");
    }
    {
        std::ofstream cf(df_dir + "/config.json", std::ios::trunc);
        cf << "{\n"
           << "  \"num_hidden_layers\": " << Cfg::DF_LAYERS << ",\n"
           << "  \"hidden_size\": " << Cfg::D << ",\n"
           << "  \"intermediate_size\": " << Cfg::D << ",\n"
           << "  \"num_attention_heads\": " << Cfg::DF_HQ << ",\n"
           << "  \"num_key_value_heads\": " << Cfg::DF_HKV << ",\n"
           << "  \"head_dim\": " << Cfg::DF_DH << ",\n"
           << "  \"vocab_size\": " << Cfg::VOCAB << ",\n"
           << "  \"sliding_window\": " << Cfg::DF_WIN << ",\n"
           << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"block_size\": " << Cfg::DF_BLOCK << ",\n"
           << "  \"dflash_config\": {\n"
           << "    \"target_layer_ids\": [1, 2],\n"
           << "    \"mask_token_id\": " << Cfg::DF_MASK << ",\n"
           << "    \"is_causal\": true,\n"
           << "    \"conv_kernel_size\": 2,\n"
           << "    \"conv_group_size\": " << Cfg::DF_GS << ",\n"
           << "    \"selector_rank\": " << Cfg::DF_RANK << ",\n"
           << "    \"selector_top_k\": " << Cfg::DF_TOPK << "\n"
           << "  },\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }
    {
        StWriter w;
        const int g_dyn = 2 * 2 * (Cfg::D / Cfg::DF_GS);
        auto pred_cb = rand_bf16(Cfg::VOCAB * Cfg::DF_RANK, 0.05f);
        auto succ_cb = rand_bf16(Cfg::VOCAB * Cfg::DF_RANK, 0.05f);
        // Ensure candidate_selector top-K reliably surfaces the hot target tokens {5, 11, 17, 23} so
        // SubmodularTreeDP builds real multi-branch BTV trees and triggers both contiguous & non-contiguous commits!
        for (int v = 0; v < Cfg::VOCAB; ++v) pred_cb[static_cast<size_t>(v) * Cfg::DF_RANK + 0] = f32_to_bf16(1.0f);
        for (int hot : {5, 11, 17, 23}) succ_cb[static_cast<size_t>(hot) * Cfg::DF_RANK + 0] = f32_to_bf16(4.0f);
        w.add_bf16("candidate_selector.predecessor_codebook", {Cfg::VOCAB, Cfg::DF_RANK}, pred_cb);
        w.add_bf16("candidate_selector.successor_codebook", {Cfg::VOCAB, Cfg::DF_RANK}, succ_cb);
        w.add_bf16("candidate_selector.hidden_projection.weight", {Cfg::DF_RANK, Cfg::D}, rand_bf16(Cfg::DF_RANK * Cfg::D, 0.05f));
        w.add_bf16("hidden_norm.weight", {Cfg::D}, ones_bf16(Cfg::D));
        // Skew df norm slightly so drafter's rank-1 vs rank-2 over hot tokens {5,11,17,23} diverges from target
        // on some steps, forcing SubmodularTreeDP branches (non-contiguous winning paths nc=1) to be verified!
        auto df_norm = ones_bf16(Cfg::D, 1.0f);
        for (int i = 0; i < (5 * Cfg::D) / 32; ++i) df_norm[static_cast<size_t>(i)] = f32_to_bf16(-1.0f);
        w.add_bf16("norm.weight",        {Cfg::D}, df_norm);
        w.add_q4_linear("fc", Cfg::D, 2 * Cfg::D, rng, 117u);
        for (int l = 0; l < Cfg::DF_LAYERS; ++l) {
            const std::string lp = "layers." + std::to_string(l) + ".";
            w.add_bf16(lp + "input_layernorm.weight",          {Cfg::D}, ones_bf16(Cfg::D));
            w.add_bf16(lp + "post_attention_layernorm.weight", {Cfg::D}, ones_bf16(Cfg::D));
            w.add_bf16(lp + "self_attn.q_norm.weight",         {Cfg::DF_DH}, ones_bf16(Cfg::DF_DH));
            w.add_bf16(lp + "self_attn.k_norm.weight",         {Cfg::DF_DH}, ones_bf16(Cfg::DF_DH));
            w.add_bf16(lp + "attention_conv.base_kernel",      {2, 2, Cfg::D}, ones_bf16(4 * Cfg::D, 0.25f));
            w.add_bf16(lp + "mlp_conv.base_kernel",            {2, 2, Cfg::D}, ones_bf16(4 * Cfg::D, 0.25f));
            w.add_q4_linear(lp + "attention_conv.kernel_projection", g_dyn, Cfg::D, rng, 117u);
            w.add_q4_linear(lp + "mlp_conv.kernel_projection",       g_dyn, Cfg::D, rng, 117u);
            w.add_q4_linear(lp + "self_attn.q_proj", Cfg::DF_HQ * Cfg::DF_DH, Cfg::D, rng, 117u);
            w.add_q4_linear(lp + "self_attn.k_proj", Cfg::DF_HKV * Cfg::DF_DH, Cfg::D, rng, 117u);
            w.add_q4_linear(lp + "self_attn.v_proj", Cfg::DF_HKV * Cfg::DF_DH, Cfg::D, rng, 117u);
            w.add_q4_linear(lp + "self_attn.o_proj", Cfg::D, Cfg::DF_HQ * Cfg::DF_DH, rng, 117u);
            w.add_q4_linear(lp + "mlp.gate_proj",    Cfg::D, Cfg::D, rng, 117u);
            w.add_q4_linear(lp + "mlp.up_proj",      Cfg::D, Cfg::D, rng, 117u);
            w.add_q4_linear(lp + "mlp.down_proj",    Cfg::D, Cfg::D, rng, 117u);
        }
        w.write_to(df_dir + "/model.safetensors");
    }
}

static void run_synthetic(mi::MetalContext& ctx) {
    const std::string tmp = fs::temp_directory_path().string() + "/mometal_q4_tree_syn_" + std::to_string(::getpid());
    const std::string q4_dir = tmp + "/q4";
    const std::string df_dir = tmp + "/df";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    build_model(q4_dir, df_dir);

    const std::vector<int> prompt = {17, 42, 105, 311, 509, 777, 888, 999, 123, 456, 789, 1011, 202, 303, 404, 505};
    constexpr int N_GEN = 32;

    // 1. M=1 greedy reference (Tile272 dense weights + PLE + QSA + GDN + MoE)
    std::vector<int> ref_toks;
    std::vector<float> ref_post_logits;
    {
        mi::Qwen4Model m_ref(ctx, q4_dir, 512, mi::Qwen4AneConfig{}, "off", 0, /*enable_pld=*/false, 8, "off");
        int next = -1;
        m_ref.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
        ref_toks.push_back(next);
        for (int i = 1; i < N_GEN; ++i) {
            next = m_ref.forward_greedy(next);
            ref_toks.push_back(next);
        }
        const float* lg = m_ref.forward(&next, 1);
        ref_post_logits.assign(lg, lg + Cfg::VOCAB);
    }

    // 2. M=8 Adaptive BTV Tree greedy (default enabled) vs M=8 Linear (kill-switch disabled) vs M=1 reference
    {
        mi::Qwen4Model m(ctx, q4_dir, 512, mi::Qwen4AneConfig{}, "off", 0, /*enable_pld=*/false, 8, df_dir);
        check(m.dflash_tree_enabled(), "dflash_tree_enabled default should be true");

        auto run_greedy_mtp = [&](bool tree_on, std::vector<int>& out_toks, std::vector<float>& post_lg, int& multi_acc_rounds) {
            m.reset();
            m.set_dflash_tree_enabled(tree_on);
            check(m.dflash_tree_enabled() == tree_on, fmt("set_dflash_tree_enabled(%d)", tree_on ? 1 : 0));
            out_toks.clear();
            multi_acc_rounds = 0;
            int next = -1;
            m.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
            out_toks.push_back(next);
            while (static_cast<int>(out_toks.size()) < N_GEN) {
                std::vector<int> step_out;
                m.forward_mtp_greedy(next, step_out);
                if (step_out.size() >= 2u) ++multi_acc_rounds;
                for (int t : step_out) {
                    if (static_cast<int>(out_toks.size()) < N_GEN) out_toks.push_back(t);
                    else break;
                }
                next = step_out.back();
                if (static_cast<int>(out_toks.size()) >= N_GEN) break;
            }
            // Rewind/rerun to exact N_GEN position for post-decode logits check when step_out overshot N_GEN.
            m.reset();
            m.set_dflash_tree_enabled(tree_on);
            next = -1;
            m.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
            int emitted = 1;
            while (emitted < N_GEN) {
                const int rem = N_GEN - emitted;
                m.set_max_spec_tokens(std::min(8, rem));
                std::vector<int> step_out;
                m.forward_mtp_greedy(next, step_out);
                for (int t : step_out) {
                    if (emitted < N_GEN) {
                        if (t != ref_toks[static_cast<size_t>(emitted)]) {
                            check(false, fmt("tree=%d token mismatch at idx=%d: got=%d ref=%d",
                                             tree_on ? 1 : 0, emitted, t, ref_toks[static_cast<size_t>(emitted)]));
                            return;
                        }
                        ++emitted;
                    }
                }
                next = step_out.back();
            }
            m.set_max_spec_tokens(0);
            const float* lg = m.forward(&next, 1);
            post_lg.assign(lg, lg + Cfg::VOCAB);
        };

        std::vector<int> tree_toks, lin_toks, env_notree_toks;
        std::vector<float> tree_lg, lin_lg, env_notree_lg;
        int tree_multi_acc = 0, lin_multi_acc = 0, env_notree_multi_acc = 0;
        run_greedy_mtp(true, tree_toks, tree_lg, tree_multi_acc);
        run_greedy_mtp(false, lin_toks, lin_lg, lin_multi_acc);
        ::setenv("MOMETAL_QWEN4_NO_TREE", "1", 1);
        run_greedy_mtp(true, env_notree_toks, env_notree_lg, env_notree_multi_acc);
        ::unsetenv("MOMETAL_QWEN4_NO_TREE");

        check(tree_toks == ref_toks, fmt("Qwen4 M=8 Adaptive BTV Tree greedy 100%% bit-exact token parity (%zu/%zu, multi_acc_rounds=%d)",
                                         tree_toks.size(), ref_toks.size(), tree_multi_acc));
        check(tree_multi_acc > 0, fmt("Qwen4 M=8 Adaptive BTV Tree exercised multi-token draft acceptance (%d rounds)", tree_multi_acc));
        check(lin_toks == ref_toks, fmt("Qwen4 M=8 Linear kill-switch greedy 100%% bit-exact token parity (%zu/%zu, multi_acc_rounds=%d)",
                                        lin_toks.size(), ref_toks.size(), lin_multi_acc));
        check(env_notree_toks == ref_toks && env_notree_toks == lin_toks,
              fmt("Qwen4 MOMETAL_QWEN4_NO_TREE=1 env toggle greedy exact parity (%zu/%zu, multi_acc_rounds=%d)",
                  env_notree_toks.size(), ref_toks.size(), env_notree_multi_acc));
        check(tree_toks == lin_toks, "Qwen4 M=8 Tree vs Linear chain greedy exact parity");
        double tree_max_d = 0.0, lin_max_d = 0.0, tree_vs_lin_d = 0.0, env_vs_lin_d = 0.0;
        for (int i = 0; i < Cfg::VOCAB; ++i) {
            tree_max_d = std::max(tree_max_d, std::fabs(double(tree_lg[i]) - double(ref_post_logits[i])));
            lin_max_d  = std::max(lin_max_d,  std::fabs(double(lin_lg[i])  - double(ref_post_logits[i])));
            tree_vs_lin_d = std::max(tree_vs_lin_d, std::fabs(double(tree_lg[i]) - double(lin_lg[i])));
            env_vs_lin_d  = std::max(env_vs_lin_d,  std::fabs(double(env_notree_lg[i]) - double(lin_lg[i])));
        }
        const double tree_kl = kl(ref_post_logits.data(), tree_lg.data(), Cfg::VOCAB);
        const double lin_kl  = kl(ref_post_logits.data(), lin_lg.data(),  Cfg::VOCAB);
        const int ref_am = argmax(ref_post_logits.data(), Cfg::VOCAB);
        const int tree_am = argmax(tree_lg.data(), Cfg::VOCAB);
        const int lin_am = argmax(lin_lg.data(), Cfg::VOCAB);
        check(tree_am == ref_am && tree_kl < 1e-4 && tree_max_d < 5e-2,
              fmt("Qwen4 M=8 Tree post-decode logits parity: argmax=%d (ref=%d) kl=%.3e max_diff=%.3e", tree_am, ref_am, tree_kl, tree_max_d));
        check(lin_am == ref_am && lin_kl < 1e-4 && lin_max_d < 5e-2,
              fmt("Qwen4 M=8 Linear post-decode logits parity: argmax=%d (ref=%d) kl=%.3e max_diff=%.3e", lin_am, ref_am, lin_kl, lin_max_d));
        check(tree_vs_lin_d < 5e-2,
              fmt("Qwen4 M=8 Tree vs Linear post-decode logits parity: max_diff=%.3e", tree_vs_lin_d));
        check(env_vs_lin_d < 1e-4,
              fmt("Qwen4 MOMETAL_QWEN4_NO_TREE=1 vs Linear kill-switch exact logits parity: max_diff=%.3e", env_vs_lin_d));

        // 3. Interleaved mode switches: Tree -> M=1 -> Linear -> Tree (verifies WY<->linear & QSA/PLE transitions!)
        {
            m.reset();
            int next = -1;
            m.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
            std::vector<int> mix_toks = {next};
            int step = 0;
            while (static_cast<int>(mix_toks.size()) < N_GEN) {
                const int rem = N_GEN - static_cast<int>(mix_toks.size());
                if (step % 3 == 1) {
                    next = m.forward_greedy(next);
                    mix_toks.push_back(next);
                } else {
                    m.set_dflash_tree_enabled(step % 3 == 0);
                    m.set_max_spec_tokens(std::min(8, rem));
                    std::vector<int> out;
                    m.forward_mtp_greedy(next, out);
                    for (int t : out) mix_toks.push_back(t);
                    next = out.back();
                }
                ++step;
            }
            m.set_max_spec_tokens(0);
            check(mix_toks == ref_toks, "Qwen4 Tree -> M=1 -> Linear -> Tree transition exact token parity");
        }

        // 4. Sampled T=0.7 M=8 Adaptive BTV Tree (verify_wide_dag_btv): Gumbel-clock + penalties + reset determinism!
        for (bool with_pen : {false, true}) {
            mi::SamplerConfig sc{};
            sc.temperature = 0.7f;
            sc.top_p = 0.95f;
            sc.top_k = 40;
            sc.repeat_penalty = with_pen ? 1.15f : 1.0f;
            sc.presence_penalty = with_pen ? 0.4f : 0.0f;
            sc.seed = 20261214ull + (with_pen ? 1u : 0u);
            std::vector<int> run0, run1;
            for (int pass = 0; pass < 2; ++pass) {
                m.reset();
                m.set_dflash_tree_enabled(true);
                mi::Sampler samp(sc);
                for (int t : prompt) samp.observe(t);
                const float* lg = m.forward(prompt.data(), static_cast<int>(prompt.size()));
                int cur = samp.sample(lg, Cfg::VOCAB);
                samp.observe(cur);
                auto& dst = (pass == 0) ? run0 : run1;
                dst.push_back(cur);
                for (int r = 0; r < 10; ++r) {
                    std::vector<int> out;
                    m.forward_mtp_sampled(cur, samp, out);
                    check(!out.empty(), fmt("sampled tree round=%d pen=%d produced >=1 token", r, with_pen ? 1 : 0));
                    for (int t : out) {
                        check(t >= 0 && t < Cfg::VOCAB, fmt("sampled tree token %d in vocab", t));
                        dst.push_back(t);
                    }
                    cur = out.back();
                }
            }
            check(run0 == run1 && run0.size() >= 11u,
                  fmt("Qwen4 M=8 Sampled BTV Tree (pen=%d) deterministic replay (%zu toks)",
                      with_pen ? 1 : 0, run0.size()));
        }
    }

    // 5. FastLmHead (slc_q2) end-to-end inside Qwen4Model: M=1 greedy, M=2..8 DFlash2 verify, batched decode, native logits
    {
        const std::string cache_dir = tmp + "/cache";
        fs::create_directories(cache_dir);
        struct EnvRestore {
            const char* name;
            bool had = false;
            std::string prev;
            EnvRestore(const char* n, const char* val) : name(n) {
                if (const char* p = std::getenv(n)) { had = true; prev = p; }
                if (val) ::setenv(n, val, 1);
                else     ::unsetenv(n);
            }
            ~EnvRestore() {
                if (had) ::setenv(name, prev.c_str(), 1);
                else     ::unsetenv(name);
            }
        };
        EnvRestore g_cdir("MOMETAL_TILE_CACHE_DIR", cache_dir.c_str());
        EnvRestore g_fl("MOMETAL_FAST_LMHEAD", "slc_q2");

        mi::Qwen4Model m_fl(ctx, q4_dir, 512, mi::Qwen4AneConfig{}, "off", 0, /*enable_pld=*/false, 8, df_dir);
        check(m_fl.info().quant_desc.find("FastLmHead(slc_q2)") != std::string::npos,
              fmt("FastLmHead(slc_q2) reported in quant_desc: %s", m_fl.info().quant_desc.c_str()));

        // M=1 greedy decode parity vs native ref_toks + native want_logits=true parity
        std::vector<int> fl_m1_toks;
        int next = -1;
        m_fl.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
        fl_m1_toks.push_back(next);
        for (int i = 1; i < N_GEN; ++i) {
            next = m_fl.forward_greedy(next);
            fl_m1_toks.push_back(next);
        }
        const float* lg = m_fl.forward(&next, 1);
        check(fl_m1_toks == ref_toks,
              fmt("FastLmHead(slc_q2) M=1 forward_greedy 100%% token parity (%zu/%zu)", fl_m1_toks.size(), ref_toks.size()));
        check(std::memcmp(lg, ref_post_logits.data(), size_t(Cfg::VOCAB) * sizeof(float)) == 0,
              "FastLmHead(slc_q2) preserves bit-exact native lm_head when want_logits=true");

        // M=2..8 DFlash2 greedy BTV Tree verify parity with FastLmHead
        m_fl.reset();
        m_fl.set_dflash_tree_enabled(true);
        next = -1;
        m_fl.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
        std::vector<int> fl_tree_toks = {next};
        while (static_cast<int>(fl_tree_toks.size()) < N_GEN) {
            const int rem = N_GEN - static_cast<int>(fl_tree_toks.size());
            m_fl.set_max_spec_tokens(std::min(8, rem));
            std::vector<int> step_out;
            m_fl.forward_mtp_greedy(next, step_out);
            for (int t : step_out) fl_tree_toks.push_back(t);
            next = step_out.back();
        }
        m_fl.set_max_spec_tokens(0);
        check(fl_tree_toks == ref_toks,
              fmt("FastLmHead(slc_q2) M=2..8 DFlash2 greedy verify 100%% token parity (%zu/%zu)",
                  fl_tree_toks.size(), ref_toks.size()));

        // Batched decode (B=2) greedy (FastLmHead) vs want_logits=true (native) argmax parity
        m_fl.reset();
        m_fl.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
        const mi::Model::SeqId s1 = m_fl.fork_seq(mi::Model::kDefaultSeq);
        const mi::Model::SeqId seqs[2] = {mi::Model::kDefaultSeq, s1};
        const int btoks[2] = {next, prompt.back()};
        int am_fast[2] = {-1, -1};
        const float* blg_none = m_fl.forward_batch_decode(seqs, btoks, 2, /*want_logits=*/false, am_fast);
        check(blg_none == nullptr && am_fast[0] >= 0 && am_fast[0] < Cfg::VOCAB &&
              am_fast[1] >= 0 && am_fast[1] < Cfg::VOCAB,
              fmt("FastLmHead(slc_q2) batch decode (B=2, greedy) argmax=(%d,%d)", am_fast[0], am_fast[1]));
        m_fl.free_seq(s1);
        m_fl.reset();
        m_fl.forward(prompt.data(), static_cast<int>(prompt.size()), &next);
        const mi::Model::SeqId s2 = m_fl.fork_seq(mi::Model::kDefaultSeq);
        const mi::Model::SeqId seqs2[2] = {mi::Model::kDefaultSeq, s2};
        int am_nat[2] = {-1, -1};
        const float* blg = m_fl.forward_batch_decode(seqs2, btoks, 2, /*want_logits=*/true, am_nat);
        check(blg != nullptr && am_fast[0] == am_nat[0] && am_fast[1] == am_nat[1],
              fmt("FastLmHead(slc_q2) batch decode greedy vs native argmax match: (%d,%d) vs (%d,%d)",
                  am_fast[0], am_fast[1], am_nat[0], am_nat[1]));
        m_fl.free_seq(s2);
    }

    // 6. QTIP-256st MoE (fisher_c + fisher_e) end-to-end inside Qwen4Model (I=256):
    //    verifies raw switch_mlp skip RAM reduction, M>16 prefill chunking, M=1 decode,
    //    M=2..8 DFlash2 verify, B=2 batch decode, and bit-exact deterministic replay.
    {
        const std::string qtip_dir = tmp + "/q4_qtip";
        const std::string qtip_df_dir = tmp + "/df_qtip";
        const std::string cache_dir = tmp + "/cache_qtip";
        fs::create_directories(cache_dir);
        build_model(qtip_dir, qtip_df_dir, /*inter_override=*/256, /*si_override=*/256);

        struct EnvRestore {
            const char* name;
            bool had = false;
            std::string prev;
            EnvRestore(const char* n, const char* val) : name(n) {
                if (const char* p = std::getenv(n)) { had = true; prev = p; }
                if (val) ::setenv(n, val, 1);
                else     ::unsetenv(n);
            }
            ~EnvRestore() {
                if (had) ::setenv(name, prev.c_str(), 1);
                else     ::unsetenv(name);
            }
        };
        EnvRestore g_cdir("MOMETAL_TILE_CACHE_DIR", cache_dir.c_str());

        size_t base_mapped_bytes = 0u;
        {
            EnvRestore g_qt("MOMETAL_QTIP_MOE", "off");
            EnvRestore g_fl("MOMETAL_FAST_LMHEAD", "off");
            mi::Qwen4Model m_base(ctx, qtip_dir, 512, mi::Qwen4AneConfig{}, "off", 0, false, 8, "off");
            base_mapped_bytes = m_base.info().mapped_weight_bytes;
        }

        const std::vector<int> long_prompt = {
            17, 42, 105, 311, 509, 777, 888, 999, 123, 456,
            789, 1011, 202, 303, 404, 505, 606, 707, 808, 909
        }; // M = 20 > 16 -> exercises QTIP prefill chunking!

        for (const char* qmode : {"fisher_c", "fisher_e"}) {
            EnvRestore g_qt("MOMETAL_QTIP_MOE", qmode);
            EnvRestore g_fl("MOMETAL_FAST_LMHEAD", "slc_q2");

            mi::Qwen4Model m_qt(ctx, qtip_dir, 512, mi::Qwen4AneConfig{}, "off", 0, /*enable_pld=*/false, 8, qtip_df_dir);
            const std::string want_tag = std::string("QTIP-MoE(") + qmode + ",";
            check(m_qt.info().quant_desc.find(want_tag) != std::string::npos,
                  fmt("QTIP-MoE(%s) reported in quant_desc: %s", qmode, m_qt.info().quant_desc.c_str()));
            check(m_qt.info().mapped_weight_bytes < base_mapped_bytes,
                  fmt("QTIP-MoE(%s) reduces mapped_weight_bytes by skipping raw switch_mlp: %.2f MiB < %.2f MiB",
                      qmode, double(m_qt.info().mapped_weight_bytes) / (1024.0 * 1024.0),
                      double(base_mapped_bytes) / (1024.0 * 1024.0)));

            auto run_once = [&](std::vector<float>& out_lg, std::vector<int>& out_m1, std::vector<int>& out_mtp) {
                m_qt.reset();
                int next = -1;
                const float* lg = m_qt.forward(long_prompt.data(), static_cast<int>(long_prompt.size()), &next);
                out_lg.assign(lg, lg + Cfg::VOCAB);
                out_m1 = {next};
                for (int i = 0; i < 4; ++i) {
                    next = m_qt.forward_greedy(next);
                    out_m1.push_back(next);
                }
                out_mtp.clear();
                for (int r = 0; r < 3; ++r) {
                    std::vector<int> step_out;
                    m_qt.forward_mtp_greedy(next, step_out);
                    for (int t : step_out) out_mtp.push_back(t);
                    next = step_out.back();
                }
            };

            std::vector<float> lg0, lg1;
            std::vector<int> m1_0, m1_1, mtp_0, mtp_1;
            run_once(lg0, m1_0, mtp_0);
            run_once(lg1, m1_1, mtp_1);

            bool all_finite = true;
            for (float v : lg0) {
                if (!std::isfinite(v)) { all_finite = false; break; }
            }
            check(all_finite, fmt("QTIP-MoE(%s) M=20 prefill logits all finite", qmode));
            check(lg0 == lg1 && m1_0 == m1_1 && mtp_0 == mtp_1 && !mtp_0.empty(),
                  fmt("QTIP-MoE(%s) M=20 prefill + M=1 decode + M=2..8 DFlash2 verify 100%% deterministic replay", qmode));

            // Batched decode (B=2) with QTIP-MoE
            m_qt.reset();
            int next = -1;
            m_qt.forward(long_prompt.data(), static_cast<int>(long_prompt.size()), &next);
            const mi::Model::SeqId s1 = m_qt.fork_seq(mi::Model::kDefaultSeq);
            const mi::Model::SeqId seqs[2] = {mi::Model::kDefaultSeq, s1};
            const int btoks[2] = {next, long_prompt.back()};
            int am_b[2] = {-1, -1};
            const float* blg = m_qt.forward_batch_decode(seqs, btoks, 2, /*want_logits=*/true, am_b);
            bool b_finite = (blg != nullptr);
            if (b_finite) {
                for (int i = 0; i < 2 * Cfg::VOCAB; ++i) {
                    if (!std::isfinite(blg[i])) { b_finite = false; break; }
                }
            }
            check(b_finite && am_b[0] >= 0 && am_b[0] < Cfg::VOCAB && am_b[1] >= 0 && am_b[1] < Cfg::VOCAB,
                  fmt("QTIP-MoE(%s) B=2 forward_batch_decode finite logits & valid argmax=(%d,%d)", qmode, am_b[0], am_b[1]));
            m_qt.free_seq(s1);
        }
    }

    fs::remove_all(tmp, ec);
}

}  // namespace syn

}  // namespace

int main(int argc, char** argv) {
    ScopedTestCacheDirs cache_guard("mometal_qwen4_model_cache");
    if (argc == 1 || (argc == 2 && (std::strcmp(argv[1], "synthetic") == 0 || std::strcmp(argv[1], "--synthetic") == 0))) {
        @autoreleasepool {
            try {
                mi::MetalContext ctx;
                syn::run_synthetic(ctx);
            } catch (const std::exception& e) {
                std::printf("FAIL: %s\n", e.what());
                ++g_fail;
            }
        }
        std::printf("test_qwen4_model synthetic: %s\n", g_fail ? "FAILED" : "passed");
        return g_fail ? 1 : 0;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s [synthetic] | turns|pairs|abort|cache MODEL_DIR REFDUMP_F32_DIR [QSA_REF_DIR]\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    Env E;
    E.model = argv[2];
    E.ref = argv[3];
    E.qsa = argc > 4 ? argv[4] : "";
    try {
        E.p_chat = read_i32(E.ref + "/p_chat/prefill_tokens.i32");
        E.p_long = read_i32(E.ref + "/p_1900/prefill_tokens.i32");
        if (E.p_long.size() < 1537) throw std::runtime_error("p_1900 holds fewer than 1537 tokens");
        if (!E.qsa.empty() && fs::exists(E.qsa + "/n8192_tokens.i32")) {
            E.n4096 = read_i32(E.qsa + "/n4096_tokens.i32");
            E.n8192 = read_i32(E.qsa + "/n8192_tokens.i32");
        } else {
            for (std::vector<int>* v : {&E.n4096, &E.n8192}) {
                const size_t n = v == &E.n4096 ? 4096u : 8192u;
                while (v->size() < n) v->insert(v->end(), E.p_long.begin(), E.p_long.end());
                v->resize(n);
            }
        }
        const char* df = std::getenv("MOMETAL_QWEN4_DFLASH");
        E.mtp = df != nullptr ? df : mi::Qwen4Model::find_dflash(E.model);
        const char* ane = std::getenv("MOMETAL_QWEN4_ANE");
        mi::AneLinearBuildOptions lo;
        lo.model_dir = E.model;
        lo.format = "f16";
        lo.packs = mi::qwen4_ane_linear_packs(E.model);
        std::string why;
        if (ane != nullptr) {
            E.ane = ane;
            lo.rows = 256;
            if (!mi::verify_ane_linear_packs(lo, E.ane, &why)) {
                lo.rows = 512;
                if (!mi::verify_ane_linear_packs(lo, E.ane, &why))
                    throw std::runtime_error("ANE packs in " + E.ane + " not usable: " + why);
            }
        } else {
            E.ane = mi::default_ane_linear_dir(E.model, "f16", 256);
            lo.rows = 256;
            if (!mi::verify_ane_linear_packs(lo, E.ane, &why)) {
                const std::string dir512 = mi::default_ane_linear_dir(E.model, "f16", 512);
                lo.rows = 512;
                std::string why512;
                if (mi::verify_ane_linear_packs(lo, dir512, &why512)) {
                    E.ane = dir512;
                } else {
                    throw std::runtime_error("ANE packs in " + E.ane + " not usable: " + why);
                }
            }
        }
        if (E.mtp.empty()) throw std::runtime_error("no DFlash 2 drafter (set MOMETAL_QWEN4_DFLASH)");
        E.tmp = fs::temp_directory_path().string() + "/mometal_test_qwen4_model." + std::to_string(::getpid());
        fs::create_directories(E.tmp);
        mi::MetalContext ctx;
        if (mode == "turns") mode_turns(ctx, E);
        else if (mode == "pairs") mode_pairs(ctx, E);
        else if (mode == "abort") mode_abort(ctx, E);
        else if (mode == "cache") mode_cache(ctx, E);
        else throw std::runtime_error("unknown mode " + mode);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_fail;
    }
    if (!E.tmp.empty()) {
        std::error_code ec;
        fs::remove_all(E.tmp, ec);
    }
    std::printf("test_qwen4_model %s: %s\n", mode.c_str(), g_fail ? "FAILED" : "passed");
    return g_fail ? 1 : 0;
}
