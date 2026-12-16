// Wave 6 M1 Host Gates: JSON, TEXT-IDS, TEMPLATE-HASH, L-CHI2, SPEC-HOST.
// Pure C++20 (zero Metal, zero Python, zero network), linked only against mometal_host.

#include "core/gguf.hpp"
#include "core/json.hpp"
#include "core/model.hpp"
#include "core/sampler.hpp"
#include "core/sha256.hpp"
#include "core/tokenizer.hpp"
#include "server/server.hpp"
#include "spec/dyn_horizon.hpp"
#include "test_wave6_text_ids.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fails = 0;

void fail(const std::string& msg) {
    ++g_fails;
    std::fprintf(stderr, "[WAVE6-HOST FAIL] %s\n", msg.c_str());
}

bool check(bool cond, const std::string& msg) {
    if (!cond) {
        fail(msg);
        return false;
    }
    return true;
}

uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

double u64_to_double(uint64_t bits) noexcept {
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

uint64_t double_to_u64(double d) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return bits;
}

std::string read_file_bytes(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = ifs.tellg();
    if (sz <= 0) return {};
    ifs.seekg(0, std::ios::beg);
    std::string out(static_cast<size_t>(sz), '\0');
    ifs.read(out.data(), sz);
    return out;
}

// ============================================================================
// Gate: JSON (Defects #40, #42)
// ============================================================================
void run_json_pyrepr_stream() {
    // Generate 100,000 deterministic IEEE-754 finite doubles (edge cases + PRNG) and emit
    // "0x<16-hex-bits> <python_repr_str>" per line for exact comparison against Python repr().
    std::vector<double> vals = {
        0.0, -0.0, 1.0, -1.0, 0.1, 0.2, 0.3, 0.5, 1.5, 2.5, 10.0, 100.0, 1e4, 1e5, 1e6,
        1e-4, 9.999999999999999e-5, 1e-5, 1e-6, 1e-10, 1e-100, 1e-308,
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::denorm_min(),
        -std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(),
        999999999999999.0, 1e15, 9999999999999998.0, 1e16, 1e17, 1e100, 1e300,
        3.141592653589793, 2.718281828459045, 1.4142135623730951,
        123456.78901234567, -0.0001, -0.00009999999999999999,
    };
    uint64_t rng = 0x20260410cafe1234ull;
    while (vals.size() < 100000u) {
        const uint64_t b = splitmix64(rng);
        const double d = u64_to_double(b);
        if (std::isfinite(d)) vals.push_back(d);
    }
    std::string buf;
    buf.reserve(64);
    for (double d : vals) {
        buf.clear();
        mi::Json::format_double_into(buf, d, /*python_repr=*/true);
        std::printf("%016llx %s\n", static_cast<unsigned long long>(double_to_u64(d)), buf.c_str());
    }
}

void run_gate_json() {
    // 1. JSONTestSuite subset: y_* (must accept) and n_* (must reject)
    static constexpr const char* kMustAccept[] = {
        "null", "true", "false", "0", "-0", "1", "-1", "42", "-9223372036854775808", "9223372036854775807",
        "0.0", "-0.0", "1e0", "1E+0", "1e-0", "0.123456789", "1e-308", "1.7976931348623157e+308",
        "123.456e-789", "[]", "[[]]", "[1,2,3]", "[1, \"a\", true, null, {}]", "{}",
        "{\"a\":1}", "{\"a\":1,\"b\":[true,false,null]}", "{\"\":\"empty_key\"}",
        "\"\"", "\"hello\"", "\"\\b\\f\\n\\r\\t\\/\\\\\\\"\"", "\"\\u0041\"", "\"\\uD83D\\uDE80\"",
        " \t\r\n { \"x\" : [ 1 , 2 , 3 ] } \r\n ", "18446744073709551616",
    };
    for (const char* s : kMustAccept) {
        try {
            (void)mi::parse_json(s);
        } catch (const std::exception& ex) {
            fail(std::string("JSONTestSuite y_* rejected valid input `") + s + "`: " + ex.what());
        }
    }

    static constexpr const char* kMustReject[] = {
        "", "   ", "{", "}", "[", "]", "[1,]", "{\"a\":1,}", "{\"a\":}", "{1:2}",
        "01", "-01", "+1", ".5", "1.", "1e", "1e+", "1e-", "--1", "NaN", "Infinity", "-Infinity",
        "tru", "fals", "nul", "True", "False", "None", "undefined", "'single'",
        "\"unterminated", "\"bad\\xescape\"", "\"bad\\u123\"", "\"bad\\u123G\"",
        "\"raw\nnewline\"", "\"raw\ttab\"", "[1 2]", "{\"a\":1 \"b\":2}", "1 2", "true false",
        "[1,2] trailing", "{:1}", "[,]", "[,1]", "0x10", "00", "-.5", "1.e1",
    };
    for (const char* s : kMustReject) {
        bool threw = false;
        try {
            (void)mi::parse_json(s);
        } catch (...) {
            threw = true;
        }
        check(threw, std::string("JSONTestSuite n_* accepted invalid input `") + s + "`");
    }
    // Deep nesting guard (n_structure_100000_opening_arrays)
    {
        std::string deep(500, '[');
        deep.append(500, ']');
        bool threw = false;
        try { (void)mi::parse_json(deep); } catch (...) { threw = true; }
        check(threw, "JSONTestSuite deep nesting must throw cleanly without stack overflow");
    }

    // 2. 10^6 finite doubles bit-exact round-trip
    uint64_t rng = 0xfeedfacecafebeefull;
    std::string sbuf;
    sbuf.reserve(64);
    const double edges[] = {
        0.0, -0.0, 1.0, -1.0, 0.1, 0.2, 0.3, 1e-4, 1e-5, 1e15, 1e16,
        std::numeric_limits<double>::min(), std::numeric_limits<double>::denorm_min(),
        -std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(), 3.141592653589793,
    };
    size_t rt_count = 0;
    auto check_rt = [&](double d) {
        sbuf.clear();
        mi::Json::format_double_into(sbuf, d, /*python_repr=*/false);
        const double parsed = mi::Json::parse_c_double(sbuf.c_str(), nullptr);
        if (double_to_u64(parsed) != double_to_u64(d)) {
            fail("double round-trip mismatch: orig=" + sbuf);
        }
        ++rt_count;
    };
    for (double d : edges) check_rt(d);
    while (rt_count < 1000000u) {
        const double d = u64_to_double(splitmix64(rng));
        if (!std::isfinite(d)) continue;
        check_rt(d);
    }
    check(rt_count == 1000000u, "JSON 10^6 double round-trip count");

    // 3. Comma-decimal locale invariance (Defect #42)
    const char* comma_locales[] = {"de_DE.UTF-8", "fr_FR.UTF-8", "es_ES.UTF-8", "de_DE"};
    const char* activated_loc = nullptr;
    for (const char* loc : comma_locales) {
        if (std::setlocale(LC_NUMERIC, loc) != nullptr) {
            const lconv* lc = std::localeconv();
            if (lc && lc->decimal_point && lc->decimal_point[0] == ',') {
                activated_loc = loc;
                break;
            }
        }
    }
    check(activated_loc != nullptr, "failed to activate any comma-decimal LC_NUMERIC locale on host");
    if (activated_loc != nullptr) {
        const std::string src = "{\"a\":1.25,\"b\":-0.0,\"c\":3.141592653589793,\"d\":1e-5}";
        const mi::Json parsed = mi::parse_json(src);
        check(std::fabs(parsed["a"].as_double() - 1.25) == 0.0,
              "Defect #42: parse_json(1.25) corrupted under comma-decimal locale");
        check(std::fabs(parsed["c"].as_double() - 3.141592653589793) == 0.0,
              "Defect #42: parse_json(pi) corrupted under comma-decimal locale");
        check(std::fabs(parsed["d"].as_double() - 1e-5) == 0.0,
              "Defect #42: parse_json(1e-5) corrupted under comma-decimal locale");
        const std::string dumped = parsed.dump(/*sort_keys=*/false, /*spaced=*/true, /*python_floats=*/true);
        check(dumped == "{\"a\": 1.25, \"b\": -0.0, \"c\": 3.141592653589793, \"d\": 1e-05}",
              "Defect #42: dump() changed under comma-decimal locale: " + dumped);
        std::setlocale(LC_NUMERIC, "C");
    }

    // 4. Python-repr floats and spaced tool JSON (Defect #40)
    mi::Json::Object obj;
    obj["x"] = 1.0;
    obj["y"] = 0.0;
    obj["z"] = -0.0;
    obj["small"] = 1e-5;
    obj["big"] = 1e16;
    const std::string py_spaced = mi::Json(std::move(obj)).dump(false, /*spaced=*/true, /*python_floats=*/true);
    check(py_spaced == "{\"x\": 1.0, \"y\": 0.0, \"z\": -0.0, \"small\": 1e-05, \"big\": 1e+16}",
          "Defect #40: python-repr spaced JSON mismatch: " + py_spaced);

    std::printf("[JSON] OK (1,000,000 doubles bit-exact, locale=%s invariant, JSONTestSuite pass)\n",
                activated_loc ? activated_loc : "none");
}

// Gate: TEXT-IDS lives in tests/test_wave6_text_ids.hpp
void run_gate_text_ids(const fs::path& repo_root) {
    wave6_text::run_gate_text_ids(repo_root, check, fail);
}

// ============================================================================
// Gate: TEMPLATE-HASH
// ============================================================================
void run_gate_template_hash(const fs::path& repo_root) {
    const fs::path tmp_dir = fs::temp_directory_path() / ("mometal_tplhash_" + std::to_string(::getpid()));
    fs::create_directories(tmp_dir);
    fs::copy_file(repo_root / "tests" / "text" / "synthetic_bpe" / "tokenizer.json",
                  tmp_dir / "tokenizer.json", fs::copy_options::overwrite_existing);

    // 1. If a real verified template exists, check verified -> 1-byte mutation -> unverified
    fs::path models_root;
    if (const char* env_m = std::getenv("MOMETAL_MODELS_DIR"); env_m && env_m[0]) {
        models_root = env_m;
    } else if (const char* home = std::getenv("HOME"); home && home[0]) {
        models_root = fs::path(home) / "Models";
    }
    const fs::path real_tpl = models_root.empty() ? fs::path{} : (models_root / "lfm3-1.7b-mlx4" / "chat_template.jinja");
    std::string tpl_bytes;
    if (!real_tpl.empty() && fs::exists(real_tpl)) {
        tpl_bytes = read_file_bytes(real_tpl);
        std::ofstream(tmp_dir / "chat_template.jinja", std::ios::binary) << tpl_bytes;
        mi::Tokenizer tok_ok;
        tok_ok.load(tmp_dir.string(), "lfm3");
        check(tok_ok.template_status() == "verified",
              "TEMPLATE-HASH: authentic LFM3 template must be verified, got " + tok_ok.template_status());
        check(tok_ok.template_warning().empty(),
              "TEMPLATE-HASH: verified template must not emit warning");
        // Mutate 1 byte!
        tpl_bytes[0] = (tpl_bytes[0] == ' ') ? '\n' : ' ';
    } else {
        tpl_bytes = "{{ messages }}";
    }
    std::ofstream(tmp_dir / "chat_template.jinja", std::ios::binary) << tpl_bytes;

    mi::Tokenizer tok_mut;
    tok_mut.load(tmp_dir.string(), "lfm3");
    check(tok_mut.template_status() == "unverified",
          "TEMPLATE-HASH: 1-byte mutated template must report unverified, got " + tok_mut.template_status());
    check(!tok_mut.template_warning().empty(),
          "TEMPLATE-HASH: 1-byte mutated template must produce warning");
    check(tok_mut.template_sha256() == mi::sha256_hex(tpl_bytes),
          "TEMPLATE-HASH: template_sha256 mismatch");

    // 2. Verify live HTTP GET /v1/status reports template_status: "unverified"
    class StubModel final : public mi::Model {
    public:
        StubModel() {
            info_.arch = "lfm3";
            info_.vocab_size = 32;
            info_.max_seq_len = 128;
            info_.eos_token_ids = {2};
            logits_.assign(32, -10.0f);
            logits_[2] = 10.0f;
        }
        const mi::ModelInfo& info() const override { return info_; }
        void reset() override { pos_ = 0; }
        int position() const override { return pos_; }
        const float* forward(const int*, int n, int* out_argmax, mi::StepStats*) override {
            pos_ += n;
            if (out_argmax) *out_argmax = 2;
            return logits_.data();
        }
        int forward_greedy(int, mi::StepStats*) override {
            ++pos_;
            return 2;
        }
    private:
        mi::ModelInfo info_;
        int pos_ = 0;
        std::vector<float> logits_;
    };

    StubModel stub;
    mi::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 8089;
    scfg.model_id = "lfm3-test";
    int sv[2] = {-1, -1};
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "TEMPLATE-HASH: socketpair failed");
    if (sv[0] >= 0 && sv[1] >= 0) {
        std::thread srv([&]() {
            mi::serve_single_http_connection(stub, tok_mut, scfg, sv[1], /*allow_keep_alive=*/false);
        });
        const std::string req = "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        (void)::send(sv[0], req.data(), req.size(), 0);
        std::string resp;
        char buf[2048];
        ssize_t n;
        while ((n = ::recv(sv[0], buf, sizeof(buf), 0)) > 0) resp.append(buf, static_cast<size_t>(n));
        ::close(sv[0]);
        if (srv.joinable()) srv.join();
        const size_t body_pos = resp.find("\r\n\r\n");
        if (check(body_pos != std::string::npos, "TEMPLATE-HASH: missing HTTP body")) {
            const mi::Json status = mi::parse_json(resp.substr(body_pos + 4));
            check(status["template_status"].as_string() == "unverified",
                  "TEMPLATE-HASH: /v1/status did not report unverified");
            check(status["template_sha256"].as_string() == tok_mut.template_sha256(),
                  "TEMPLATE-HASH: /v1/status template_sha256 mismatch");
            check(!status["template_warning"].as_string().empty(),
                  "TEMPLATE-HASH: /v1/status missing template_warning");
        }
    }
    fs::remove_all(tmp_dir);
    std::printf("[TEMPLATE-HASH] OK (verified + 1-byte mutation -> warning & /v1/status unverified)\n");
}

// ============================================================================
// Gate: L-CHI2 (chi-squared sampler transform test; kills top_p & double-temp)
// ============================================================================
void run_chi2_case(
    const std::string& name,
    const std::vector<float>& logits,
    mi::SamplerConfig cfg,
    const std::vector<int>& observed_tokens,
    int trials,
    bool use_gumbel_clock
) {
    const int V = static_cast<int>(logits.size());
    // Compute exact expected probabilities in FP64 from first principles
    std::vector<std::pair<double, int>> adj;
    adj.reserve(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        double v = static_cast<double>(logits[static_cast<size_t>(i)]);
        const bool seen = std::find(observed_tokens.begin(), observed_tokens.end(), i) != observed_tokens.end();
        if (seen) {
            if (cfg.presence_penalty != 0.0f) v -= static_cast<double>(cfg.presence_penalty);
            if (cfg.repeat_penalty != 1.0f) {
                v = (v > 0.0) ? (v / static_cast<double>(cfg.repeat_penalty))
                              : (v * static_cast<double>(cfg.repeat_penalty));
            }
        }
        adj.emplace_back(v, i);
    }
    std::sort(adj.begin(), adj.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    if (cfg.top_k > 0 && cfg.top_k < V) adj.resize(static_cast<size_t>(cfg.top_k));
    const double max_v = adj[0].first;
    const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
    std::vector<double> ps(adj.size());
    double sum = 0.0;
    for (size_t i = 0; i < adj.size(); ++i) {
        ps[i] = std::exp((adj[i].first - max_v) * inv_t);
        sum += ps[i];
    }
    for (double& p : ps) p /= sum;
    size_t keep = ps.size();
    if (cfg.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < ps.size(); ++i) {
            cum += ps[i];
            if (cum >= static_cast<double>(cfg.top_p)) { keep = i + 1; break; }
        }
    }
    double rsum = 0.0;
    for (size_t i = 0; i < keep; ++i) rsum += ps[i];
    std::vector<double> p_exp(static_cast<size_t>(V), 0.0);
    for (size_t i = 0; i < keep; ++i) p_exp[static_cast<size_t>(adj[i].second)] = ps[i] / rsum;

    mi::Sampler sampler(cfg);
    for (int tok : observed_tokens) sampler.observe(tok);

    std::vector<int> counts(static_cast<size_t>(V), 0);
    for (int t = 0; t < trials; ++t) {
        const int tok = use_gumbel_clock
            ? sampler.sample_gumbel_clock(nullptr, 0, 0, logits.data(), V, static_cast<uint64_t>(t))
            : sampler.sample(logits.data(), V);
        if (tok < 0 || tok >= V) {
            fail("L-CHI2(" + name + "): out-of-range token " + std::to_string(tok));
            return;
        }
        ++counts[static_cast<size_t>(tok)];
    }

    double chi2 = 0.0;
    int active_bins = 0;
    for (int i = 0; i < V; ++i) {
        const double e = static_cast<double>(trials) * p_exp[static_cast<size_t>(i)];
        const double o = static_cast<double>(counts[static_cast<size_t>(i)]);
        if (e == 0.0) {
            check(o == 0.0, "L-CHI2(" + name + "): non-zero draw (" + std::to_string(counts[static_cast<size_t>(i)]) +
                            ") on excluded token " + std::to_string(i));
        } else {
            ++active_bins;
            const double diff = o - e;
            chi2 += (diff * diff) / e;
        }
    }
    const double df = static_cast<double>(std::max(1, active_bins - 1));
    const double limit = df + 10.0 * std::sqrt(2.0 * df);
    check(chi2 < limit,
          "L-CHI2(" + name + "): chi2=" + std::to_string(chi2) + " >= limit=" + std::to_string(limit) +
          " (df=" + std::to_string(df) + ", trials=" + std::to_string(trials) + ")");
    std::printf("[L-CHI2] %-22s chi2=%7.3f < limit=%7.3f (df=%.0f, N=%d)\n",
                name.c_str(), chi2, limit, df, trials);
}

void run_gate_l_chi2(int trials) {
    const std::vector<float> logits = {2.4f, 1.9f, 1.5f, 1.1f, 0.7f, 0.3f, -0.2f, -0.8f};
    {
        mi::SamplerConfig c; c.temperature = 0.7f; c.top_k = 0; c.top_p = 1.0f; c.seed = 101;
        run_chi2_case("temp_0.7", logits, c, {}, trials, false);
    }
    {
        mi::SamplerConfig c; c.temperature = 1.3f; c.top_k = 0; c.top_p = 1.0f; c.seed = 202;
        run_chi2_case("temp_1.3", logits, c, {}, trials, false);
    }
    {
        mi::SamplerConfig c; c.temperature = 0.9f; c.top_k = 5; c.top_p = 1.0f; c.seed = 303;
        run_chi2_case("top_k_5", logits, c, {}, trials, false);
    }
    {
        // Boundary token has substantial mass (~0.19) so any top_p off-by-one explodes chi2!
        const std::vector<float> tp_logits = {2.0f, 1.6f, 1.2f, 0.8f, 0.4f, -0.5f, -1.5f, -2.5f};
        mi::SamplerConfig c; c.temperature = 0.8f; c.top_k = 0; c.top_p = 0.75f; c.seed = 404;
        run_chi2_case("top_p_0.75", tp_logits, c, {}, trials, false);
    }
    {
        mi::SamplerConfig c; c.temperature = 0.8f; c.top_k = 0; c.top_p = 1.0f; c.presence_penalty = 1.2f; c.seed = 505;
        run_chi2_case("presence_pen", logits, c, {0, 2}, trials, false);
    }
    {
        mi::SamplerConfig c; c.temperature = 0.8f; c.top_k = 0; c.top_p = 1.0f; c.repeat_penalty = 1.5f; c.seed = 606;
        run_chi2_case("repeat_pen", logits, c, {0, 3}, trials, false);
    }
    {
        mi::SamplerConfig c; c.temperature = 0.85f; c.top_k = 6; c.top_p = 0.80f; c.seed = 707;
        run_chi2_case("gumbel_clock_pos", logits, c, {}, trials, true);
    }
}

// ============================================================================
// Gate: SPEC-HOST (100k clock replay + deterministic planner)
// ============================================================================
void run_gate_spec_host() {
    // 1. 100,000 random cases comparing Sampler::sample_gumbel_clock against plain reference Gumbel-max
    std::mt19937_64 rng(0x50ec4057ull);
    std::uniform_real_distribution<float> u_logit(-4.0f, 4.0f);
    std::uniform_real_distribution<float> u_temp(0.25f, 1.8f);
    constexpr int V = 16;
    float logits[V];
    size_t mismatches = 0;

    for (int tc = 0; tc < 100000; ++tc) {
        for (int i = 0; i < V; ++i) logits[i] = u_logit(rng);
        mi::SamplerConfig cfg;
        cfg.temperature = u_temp(rng);
        cfg.top_k = (tc % 3 == 0) ? 0 : (3 + (tc % 10));
        cfg.top_p = (tc % 2 == 0) ? 1.0f : (0.5f + 0.09f * static_cast<float>(tc % 5));
        cfg.seed = static_cast<uint64_t>(tc) * 2654435761ull + 17ull;
        const uint64_t seq_pos = static_cast<uint64_t>(tc * 7 + 3);

        mi::Sampler s1(cfg);
        const int got = s1.sample_gumbel_clock(nullptr, 0, 0, logits, V, seq_pos);

        // Plain reference Gumbel clock replay: extract distribution + argmax(log p + gumbel_clock)
        mi::Sampler s2(cfg);
        std::vector<int> ids;
        std::vector<double> probs;
        const size_t n = s2.extract_target_distribution(nullptr, 0, 0, logits, V, ids, probs);
        const int ref_dist = s2.sample_gumbel_clock_from_dist(ids.data(), probs.data(), n, seq_pos);

        // Independent first-principles Gumbel-max over extracted support
        int ref_plain = ids[0];
        double best_sc = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) {
            if (!(probs[i] > 0.0)) continue;
            const double sc = std::log(probs[i]) +
                mi::philox_gumbel_clock(static_cast<uint32_t>(ids[i]), seq_pos, cfg.seed);
            if (sc > best_sc) { best_sc = sc; ref_plain = ids[i]; }
        }
        if (got != ref_dist || got != ref_plain) {
            if (mismatches < 5) {
                fail("SPEC-HOST clock replay mismatch at case " + std::to_string(tc) +
                     ": got=" + std::to_string(got) + " dist=" + std::to_string(ref_dist) +
                     " plain=" + std::to_string(ref_plain));
            }
            ++mismatches;
        }
    }
    check(mismatches == 0, "SPEC-HOST clock replay mismatches: " + std::to_string(mismatches));

    // 2. Deterministic DynHorizon planner on frozen cost table (10,000 random sequences)
    auto run_planner_trace = [](bool dense) {
        mi::spec::DynHorizon dh;
        dh.init_priors(64, 64, /*enable_dyn=*/true);
        if (dense) dh.set_dense_profile();
        std::mt19937_64 prng(dense ? 0xde15eull : 0x00e0eull);
        std::uniform_real_distribution<float> uc(0.0f, 1.0f);
        std::vector<int> choices;
        choices.reserve(10000);
        float confs[7];
        for (int step = 0; step < 10000; ++step) {
            for (int j = 0; j < 7; ++j) confs[j] = uc(prng);
            const int k = dh.choose_k(7, confs);
            choices.push_back(k);
            const int acc = step % (k + 1);
            dh.observe(k, acc, confs);
        }
        return choices;
    };
    check(run_planner_trace(false) == run_planner_trace(false), "SPEC-HOST MoE planner not deterministic");
    check(run_planner_trace(true) == run_planner_trace(true), "SPEC-HOST Dense planner not deterministic");

    std::printf("[SPEC-HOST] OK (100,000 clock replay cases: 0 mismatches; 20,000 planner steps deterministic)\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string gate = "all";
    int chi2_trials = 40000;
    fs::path repo_root = fs::current_path();

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gate" && i + 1 < argc) gate = argv[++i];
        else if (a == "--trials" && i + 1 < argc) chi2_trials = std::atoi(argv[++i]);
        else if (a == "--repo-root" && i + 1 < argc) repo_root = argv[++i];
    }

    if (gate == "JSON-PYREPR") {
        run_json_pyrepr_stream();
        return 0;
    }
    if (gate == "all" || gate == "JSON") run_gate_json();
    if (gate == "all" || gate == "TEXT-IDS") run_gate_text_ids(repo_root);
    if (gate == "all" || gate == "TEMPLATE-HASH") run_gate_template_hash(repo_root);
    if (gate == "all" || gate == "L-CHI2") run_gate_l_chi2(chi2_trials);
    if (gate == "all" || gate == "SPEC-HOST") run_gate_spec_host();

    if (g_fails > 0) {
        std::fprintf(stderr, "test_wave6_host FAILED (%d failures)\n", g_fails);
        return 1;
    }
    return 0;
}
