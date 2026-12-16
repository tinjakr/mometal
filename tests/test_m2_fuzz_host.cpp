// M2 Gate FUZZ: pure-C++20 structured fuzzing harness over all untrusted-input parsers
// (JSON, HTTP headers & Host/API validators, OutputFsm UTF-8/tool/stop parser, MICACHE3 header).
// Zero GPU / zero Metal / zero Apple-only headers so it runs identically on macOS and Linux.

#include "api_schemas.hpp"
#include "http_codec.hpp"
#include "json.hpp"
#include "output_fsm.hpp"
#include "prefix_cache.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", name,
                     detail.empty() ? "" : ": ", detail.c_str());
    }
}

std::string mutate_bytes(const std::string& seed, std::mt19937_64& rng) {
    std::string out = seed;
    const size_t n_ops = 1u + static_cast<size_t>(rng() % 5u);
    for (size_t op = 0; op < n_ops; ++op) {
        const uint64_t kind = rng() % 4u;
        if (kind == 0 && !out.empty()) {
            out[static_cast<size_t>(rng() % out.size())] = static_cast<char>(rng() & 0xFFu);
        } else if (kind == 1 && out.size() < 4096u) {
            out.insert(out.begin() + static_cast<std::ptrdiff_t>(rng() % (out.size() + 1u)),
                       static_cast<char>(rng() & 0xFFu));
        } else if (kind == 2 && !out.empty()) {
            out.erase(out.begin() + static_cast<std::ptrdiff_t>(rng() % out.size()));
        } else if (kind == 3 && !out.empty()) {
            out.resize(static_cast<size_t>(rng() % out.size()));
        }
    }
    return out;
}

void fuzz_json(size_t iters) {
    std::vector<std::string> seeds = {
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"tools":[]})",
        R"({"a":[1,2,-3.14e+99,true,false,null],"u":"\uD83D\uDE00\u0000\uFFFF"})",
        R"("\uD800\uD800\uDC00\uZZZZ\n\r\t\\\/")",
        std::string(2048, '[') + std::string(2048, ']'),
        std::string(2048, '{'),
        R"([1e99999999999, -0, 00001, .5, 1.])",
        "",
        "{}",
        "[]",
    };

    // Deep nesting MUST fail cleanly with exception (never stack overflow).
    bool deep_rejected = false;
    try {
        std::string deep(1024, '[');
        deep.append(1024, ']');
        (void)mi::parse_json(deep);
    } catch (...) {
        deep_rejected = true;
    }
    check(deep_rejected, "FUZZ.json_deep_nesting_rejected_cleanly");

    std::mt19937_64 rng(0x5A17F00Dull);
    size_t parsed_ok = 0;
    for (size_t i = 0; i < iters; ++i) {
        const std::string& base = seeds[i % seeds.size()];
        const std::string inp = (i < seeds.size()) ? base : mutate_bytes(base, rng);
        try {
            auto j = mi::parse_json(inp);
            (void)j.dump();
            ++parsed_ok;
        } catch (...) {
            // Expected on malformed inputs; must never crash or UB.
        }
    }
    check(parsed_ok > 0, "FUZZ.json_structured_corpus_zero_crashes",
          "iters=" + std::to_string(iters) + " ok=" + std::to_string(parsed_ok));
}

void fuzz_output_fsm(size_t iters) {
    std::vector<std::string> seeds = {
        "<think>reasoning\xF0\x9F\x98\x80</think>hello <tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>",
        "<tool_call><function=bash><parameter=cmd>ls -la</parameter></function></tool_call>",
        "\xFF\xFE\xC0\xAF\xED\xA0\x80\xF4\x90\x80\x80\xE0\x80\xAF",
        "partial <thin",
        "stop STOP_HERE trailing",
    };

    std::mt19937_64 rng(0xBADC0FFEEull);
    bool utf8_all_valid = true;
    for (size_t i = 0; i < iters; ++i) {
        const std::string& base = seeds[i % seeds.size()];
        const std::string inp = (i < seeds.size()) ? base : mutate_bytes(base, rng);
        mi::text::OutputFsmConfig cfg{};
        cfg.stop_sequences = {"STOP_HERE", "\r\n\r\n"};
        mi::text::OutputFsm fsm(cfg);
        std::vector<mi::text::OutputEvent> evs;
        const size_t step = 1u + static_cast<size_t>(rng() % 7u);
        for (size_t pos = 0; pos < inp.size(); pos += step) {
            fsm.feed(inp.substr(pos, std::min(step, inp.size() - pos)), evs);
        }
        fsm.flush(evs);
        for (const auto& ev : evs) {
            // Re-sanitizing emitted text must be a no-op (proves valid UTF-8 invariant).
            if (ev.kind == mi::text::OutputEventKind::TEXT_DELTA ||
                ev.kind == mi::text::OutputEventKind::REASONING_DELTA) {
                if (mi::text::sanitize_utf8(ev.text) != ev.text) {
                    utf8_all_valid = false;
                    break;
                }
            }
        }
        if (!utf8_all_valid) break;
    }
    check(utf8_all_valid, "FUZZ.output_fsm_utf8_and_tags_zero_crashes");
}

void fuzz_http_and_cache(size_t iters) {
    mi::ServerConfig cfg{};
    cfg.host = "127.0.0.1";
    cfg.port = 8089;

    std::vector<std::string> host_seeds = {
        "127.0.0.1:8089", "localhost:8089", "[::1]:8089",
        "evil.com", "127.0.0.1.evil.com", "localhost@evil.com",
        "", "::::", "127.0.0.1:99999999", "foo\r\nbar",
    };
    std::mt19937_64 rng(0x1337C0DEull);
    for (size_t i = 0; i < iters; ++i) {
        const std::string h = (i < host_seeds.size())
            ? host_seeds[i]
            : mutate_bytes(host_seeds[i % host_seeds.size()], rng);
        (void)mi::server_detail::is_allowed_host_header(cfg, h);
    }
    check(!mi::server_detail::is_allowed_host_header(cfg, "evil.com") &&
              mi::server_detail::is_allowed_host_header(cfg, "127.0.0.1:8089"),
          "FUZZ.http_host_validator_zero_crashes");

    // Fuzz PrefixCacheHeader parsing against arbitrary binary headers.
    size_t valid_hdrs = 0;
    for (size_t i = 0; i < iters; ++i) {
        mi::PrefixCacheHeader hdr{};
        uint8_t* p = reinterpret_cast<uint8_t*>(&hdr);
        for (size_t b = 0; b < sizeof(hdr); ++b) p[b] = static_cast<uint8_t>(rng() & 0xFFu);
        if ((i & 31u) == 0u) std::memcpy(hdr.magic, "MICACHE3", 8);
        bool v2 = false, a16 = false;
        if (mi::parse_micache_header(hdr, v2, a16)) ++valid_hdrs;
    }
    check(valid_hdrs > 0, "FUZZ.micache_header_parser_zero_crashes");
}

} // namespace

int main(int argc, char** argv) {
    size_t iters = 2000;
    double seconds = 0.0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = std::strtod(argv[++i], nullptr);
        }
    }
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(static_cast<int64_t>(seconds * 1000.0));
    do {
        fuzz_json(iters);
        fuzz_output_fsm(iters);
        fuzz_http_and_cache(iters);
    } while (seconds > 0.0 && std::chrono::steady_clock::now() < deadline && g_fail == 0);

    std::printf("SUMMARY pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0 && g_pass > 0) ? 0 : 1;
}
