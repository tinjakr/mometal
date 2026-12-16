// Host verification suite for multi-model router (real loopback TCP sockets, SSE proxy, LRU eviction)
// and CLI argument parser hardening (--parent-pid watchdog flag, dead-flag/subcommand rejection).
#include "cli/cli_args.hpp"
#include "server/model_router.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [%s]%s%s\n", name, detail.empty() ? "" : ": ", detail.c_str());
    }
}

std::string recv_http_headers_sync(int cfd) {
    std::string req;
    char buf[2048];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (req.find("\r\n\r\n") == std::string::npos && req.size() < 16384u) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        pollfd pfd{cfd, POLLIN, 0};
        if (::poll(&pfd, 1, 50) <= 0) continue;
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));
    }
    return req;
}

bool find_http_header_value(const std::string& raw_req, std::string_view key_lower, std::string& out_val) {
    out_val.clear();
    const size_t hdr_end = raw_req.find("\r\n\r\n");
    const std::string_view hdrs(raw_req.data(), hdr_end == std::string::npos ? raw_req.size() : hdr_end);
    size_t pos = hdrs.find("\r\n");
    if (pos == std::string_view::npos) return false;
    pos += 2u;
    while (pos < hdrs.size()) {
        const size_t nl = hdrs.find("\r\n", pos);
        const std::string_view line = (nl == std::string_view::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string name(line.substr(0, colon));
            for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (name == key_lower) {
                std::string_view v = line.substr(colon + 1u);
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1u);
                while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1u);
                out_val.assign(v.data(), v.size());
                return true;
            }
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 2u;
    }
    return false;
}

std::string http_request_loopback(int port, const std::string& raw_req) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return {};
    }
    size_t off = 0;
    while (off < raw_req.size()) {
        const ssize_t n = ::send(fd, raw_req.data() + off, raw_req.size() - off, 0);
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

bool parse_cli(std::vector<std::string> args, mi::CliOptions& out) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& s : args) argv.push_back(s.data());
    out = mi::CliOptions{};
    out.cmd = (args.size() > 1) ? args[1] : "";
    return out.parse_args(static_cast<int>(argv.size()), argv.data());
}

// 1. CLI argument hardening: --parent-pid, retired commands/flags rejected, live flags validated
void test_cli_args_hardening() {
    const auto tmp_model = std::filesystem::temp_directory_path() /
                           ("mometal_cli_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_model, ec);
    std::filesystem::create_directories(tmp_model, ec);
    {
        std::ofstream ofs(tmp_model / "config.json");
        ofs << R"({"model_type":"llama","hidden_size":128,"num_hidden_layers":1})";
    }
    const std::string mdir = tmp_model.string();

    mi::CliOptions opt;
    check(parse_cli({"mometal", "serve", mdir, "--parent-pid", "12345", "--effort", "max", "--invariant"}, opt) &&
          opt.parent_pid == 12345 && opt.effort == "max" && opt.invariant_mode &&
          opt.resolved_fast_lmhead_env() == std::optional<std::string>("off"),
          "cli_accepts_parent_pid_effort_max_invariant");

    check(!parse_cli({"mometal", "serve", mdir, "--parent-pid", "-5"}, opt),
          "cli_rejects_negative_parent_pid");

    check(parse_cli({"mometal", "pull", "org/repo"}, opt) && opt.cmd == "pull" && opt.model_dir == "org/repo",
          "cli_accepts_native_pull_command");

    check(!parse_cli({"mometal", "serve", mdir, "--kv-codec", "nvfp4"}, opt),
          "cli_rejects_removed_kv_codec_flag");

    check(!parse_cli({"mometal", "bench", mdir, "--dyn-prec", "full"}, opt),
          "cli_rejects_removed_dyn_prec_full");

    check(parse_cli({"mometal", "bench", mdir, "--dyn-prec", "fast", "--ane-split", "auto"}, opt) &&
          opt.dyn_prec_mode == "fast" && opt.ane_split_inter == -1,
          "cli_accepts_live_dyn_prec_and_ane_split");

    check(!parse_cli({"mometal", "cache", "rm", "/tmp/foo"}, opt),
          "cli_cache_rm_rejects_unexpected_positional_path");

    std::filesystem::remove_all(tmp_model, ec);
}

// 2. Multi-Model Router over real loopback TCP sockets (routing, SSE streaming, LRU child eviction)
void test_model_router() {
    using namespace mi::server;
    // Start 2 lightweight loopback mock child HTTP servers representing two models.
    struct MockChild {
        int lfd = -1;
        int port = 0;
        std::atomic<bool> stop{false};
        std::thread th;
        std::string tag;
        std::mutex req_mu;
        std::string last_req;

        std::string get_last_req() {
            std::lock_guard<std::mutex> lk(req_mu);
            return last_req;
        }

        void start(std::string t) {
            tag = std::move(t);
            lfd = ::socket(AF_INET, SOCK_STREAM, 0);
            int yes = 1;
            ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = 0;
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            ::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
            ::listen(lfd, 16);
            socklen_t len = sizeof(addr);
            ::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &len);
            port = static_cast<int>(ntohs(addr.sin_port));
            th = std::thread([this]() {
                while (!stop.load()) {
                    pollfd pfd{lfd, POLLIN, 0};
                    if (::poll(&pfd, 1, 20) <= 0) continue;
                    int cfd = ::accept(lfd, nullptr, nullptr);
                    if (cfd < 0) continue;
                    std::string req = recv_http_headers_sync(cfd);
                    {
                        std::lock_guard<std::mutex> lk(req_mu);
                        last_req = std::move(req);
                    }
                    std::string body = "data: {\"served_by\":\"" + tag + "\"}\n\ndata: [DONE]\n\n";
                    std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
                                       std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                    (void)::send(cfd, resp.data(), resp.size(), 0);
                    ::close(cfd);
                }
            });
        }
        void shutdown() {
            stop.store(true);
            if (th.joinable()) th.join();
            if (lfd >= 0) { ::close(lfd); lfd = -1; }
        }
    };

    MockChild child_a, child_b;
    child_a.start("model-a");
    child_b.start("model-b");

    RouterConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_resident = 1; // Enforce 1 resident child at a time -> forces LRU eviction on switch!
    cfg.routes = {{"model-a", "/fake/a"}, {"model-b", "/fake/b"}};

    std::atomic<int> stop_calls{0};
    ModelRouter router(
        cfg,
        [&](const RouteEntry& e) -> ChildHandle {
            return (e.model_id == "model-a") ? ChildHandle{1001, child_a.port} : ChildHandle{1002, child_b.port};
        },
        [&](const ChildHandle&) { ++stop_calls; }
    );
    const int rport = router.bind_and_listen();
    std::atomic<bool> rstop{false};
    std::thread rthread([&]() { router.serve_until(rstop); });

    // GET /v1/models lists both configured routes.
    const std::string models_resp = http_request_loopback(rport, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    check(models_resp.find("200 OK") != std::string::npos &&
          models_resp.find("model-a") != std::string::npos &&
          models_resp.find("model-b") != std::string::npos,
          "router_lists_all_models");

    // POST to model-a streams SSE response from child_a.
    const std::string body_a = R"({"model":"model-a","messages":[{"role":"user","content":"hi"}]})";
    const std::string resp_a = http_request_loopback(
        rport, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
               std::to_string(body_a.size()) + "\r\n\r\n" + body_a);
    check(resp_a.find("text/event-stream") != std::string::npos &&
          resp_a.find("\"served_by\":\"model-a\"") != std::string::npos,
          "router_proxies_sse_to_model_a");
    {
        std::string hdr_key;
        check(!find_http_header_value(child_a.get_last_req(), "x-api-key", hdr_key),
              "router_omits_x_api_key_when_unconfigured", hdr_key);
    }

    // POST to model-b evicts model-a (max_resident==1) and streams SSE from child_b!
    const std::string body_b = R"({"model":"model-b","messages":[{"role":"user","content":"hi"}]})";
    const std::string resp_b = http_request_loopback(
        rport, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
               std::to_string(body_b.size()) + "\r\n\r\n" + body_b);
    check(resp_b.find("\"served_by\":\"model-b\"") != std::string::npos, "router_proxies_sse_to_model_b");
    check(router.stats().spawns == 2u && router.stats().evictions == 1u && stop_calls.load() == 1,
          "router_lru_evicts_child_process");

    // Unknown model returns clean 404.
    const std::string body_u = R"({"model":"unknown-model"})";
    const std::string resp_u = http_request_loopback(
        rport, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
               std::to_string(body_u.size()) + "\r\n\r\n" + body_u);
    check(resp_u.find("404 Not Found") != std::string::npos, "router_unknown_model_404");

    // GET /v1/status reports accurate router metrics.
    const std::string st_resp = http_request_loopback(rport, "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    check(st_resp.find("\"mode\":\"router\"") != std::string::npos &&
          st_resp.find("\"evictions\":1") != std::string::npos,
          "router_status_endpoint");

    // GET /health reports ok.
    const std::string hl_resp = http_request_loopback(rport, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    check(hl_resp.find("200 OK") != std::string::npos &&
          hl_resp.find("\"status\":\"ok\"") != std::string::npos,
          "router_health_endpoint");

    rstop.store(true);
    rthread.join();
    router.shutdown_all();
    child_a.shutdown();
    child_b.shutdown();
    check(stop_calls.load() == 2, "router_shutdown_reaps_remaining_child");
}

// 3. ModelRouter security (keyless non-loopback refusal, exact API key auth) and pinned concurrent LRU eviction
void test_model_router_security_and_concurrency() {
    using namespace mi::server;
    // Keyless non-loopback bind MUST throw.
    {
        RouterConfig nlb;
        nlb.host = "0.0.0.0";
        nlb.port = 0;
        nlb.api_key.clear();
        nlb.routes = {{"model-a", "/fake/a"}};
        ModelRouter r(nlb,
                      [](const RouteEntry&) { return ChildHandle{1, 1}; },
                      [](const ChildHandle&) {});
        bool threw = false;
        try {
            (void)r.bind_and_listen();
        } catch (const std::exception& ex) {
            threw = (std::string(ex.what()).find("non-loopback") != std::string::npos);
        }
        check(threw, "router_refuses_keyless_non_loopback");
    }

    // Mock child with configurable response delay to test pinned LRU eviction under concurrency.
    struct SlowMockChild {
        int lfd = -1;
        int port = 0;
        std::atomic<bool> stop{false};
        std::atomic<bool> in_flight{false};
        std::atomic<bool> started_req{false};
        std::thread th;
        std::string tag;
        int delay_ms = 0;
        std::mutex req_mu;
        std::string last_req;

        std::string get_last_req() {
            std::lock_guard<std::mutex> lk(req_mu);
            return last_req;
        }

        void start(std::string t, int dms) {
            tag = std::move(t);
            delay_ms = dms;
            lfd = ::socket(AF_INET, SOCK_STREAM, 0);
            int yes = 1;
            ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = 0;
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            ::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
            ::listen(lfd, 16);
            socklen_t len = sizeof(addr);
            ::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &len);
            port = static_cast<int>(ntohs(addr.sin_port));
            th = std::thread([this]() {
                while (!stop.load()) {
                    pollfd pfd{lfd, POLLIN, 0};
                    if (::poll(&pfd, 1, 10) <= 0) continue;
                    int cfd = ::accept(lfd, nullptr, nullptr);
                    if (cfd < 0) continue;
                    in_flight.store(true, std::memory_order_release);
                    started_req.store(true, std::memory_order_release);
                    std::string req = recv_http_headers_sync(cfd);
                    {
                        std::lock_guard<std::mutex> lk(req_mu);
                        last_req = std::move(req);
                    }
                    if (delay_ms > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                    }
                    std::string body = "{\"served_by\":\"" + tag + "\"}";
                    std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                       std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                    (void)::send(cfd, resp.data(), resp.size(), 0);
                    ::close(cfd);
                    in_flight.store(false, std::memory_order_release);
                }
            });
        }
        void shutdown() {
            stop.store(true);
            if (th.joinable()) th.join();
            if (lfd >= 0) { ::close(lfd); lfd = -1; }
        }
    };

    SlowMockChild child_a, child_b;
    child_a.start("slow-a", 180);
    child_b.start("fast-b", 0);

    RouterConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_resident = 1;
    cfg.api_key = "top-secret-key";
    cfg.routes = {{"model-a", "/fake/a"}, {"model-b", "/fake/b"}};

    std::atomic<bool> evicted_while_in_flight{false};
    ModelRouter router(
        cfg,
        [&](const RouteEntry& e) -> ChildHandle {
            return (e.model_id == "model-a") ? ChildHandle{2001, child_a.port} : ChildHandle{2002, child_b.port};
        },
        [&](const ChildHandle& ch) {
            if (ch.pid == 2001 && child_a.in_flight.load(std::memory_order_acquire)) {
                evicted_while_in_flight.store(true, std::memory_order_release);
            }
        }
    );
    const int rport = router.bind_and_listen();
    std::atomic<bool> rstop{false};
    std::thread rthread([&]() { router.serve_until(rstop); });

    // API key enforcement: missing, wrong, and substring tokens must return 401.
    const std::string r_no_key = http_request_loopback(rport, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    check(r_no_key.find("401 Unauthorized") != std::string::npos, "router_auth_rejects_missing_key");

    const std::string r_sub_key = http_request_loopback(
        rport, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer top-secret\r\n\r\n");
    check(r_sub_key.find("401 Unauthorized") != std::string::npos, "router_auth_rejects_prefix_key");

    const std::string r_bearer_ok = http_request_loopback(
        rport, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer top-secret-key\r\n\r\n");
    check(r_bearer_ok.find("200 OK") != std::string::npos, "router_auth_accepts_bearer");

    const std::string r_xkey_ok = http_request_loopback(
        rport, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: top-secret-key\r\n\r\n");
    check(r_xkey_ok.find("200 OK") != std::string::npos, "router_auth_accepts_x_api_key");

    // Concurrency under max_resident=1: child_a must remain pinned while its request is in flight!
    std::string resp_a, resp_b;
    const std::string body_a = R"({"model":"model-a","messages":[{"role":"user","content":"hi"}]})";
    const std::string body_b = R"({"model":"model-b","messages":[{"role":"user","content":"hi"}]})";
    std::thread ta([&]() {
        resp_a = http_request_loopback(
            rport, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer top-secret-key\r\nContent-Length: " +
                   std::to_string(body_a.size()) + "\r\n\r\n" + body_a);
    });
    for (int i = 0; i < 100 && !child_a.started_req.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::thread tb([&]() {
        resp_b = http_request_loopback(
            rport, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer top-secret-key\r\nContent-Length: " +
                   std::to_string(body_b.size()) + "\r\n\r\n" + body_b);
    });
    ta.join();
    tb.join();
    check(resp_a.find("200 OK") != std::string::npos && resp_a.find("\"served_by\":\"slow-a\"") != std::string::npos,
          "router_concurrent_slow_a_ok");
    check(resp_b.find("200 OK") != std::string::npos && resp_b.find("\"served_by\":\"fast-b\"") != std::string::npos,
          "router_concurrent_fast_b_ok");
    check(!evicted_while_in_flight.load(std::memory_order_acquire),
          "router_pinned_lru_never_evicts_inflight_child");

    // P0-7 regression: ModelRouter must forward x-api-key to child servers whenever api_key is configured
    // (including when the external client authenticated via Authorization: Bearer or X-API-Key).
    {
        std::string fwd_key_a, fwd_key_b;
        const bool got_a = find_http_header_value(child_a.get_last_req(), "x-api-key", fwd_key_a);
        const bool got_b = find_http_header_value(child_b.get_last_req(), "x-api-key", fwd_key_b);
        check(got_a && fwd_key_a == "top-secret-key",
              "router_forwards_x_api_key_to_child_a",
              got_a ? fwd_key_a : "<missing>");
        check(got_b && fwd_key_b == "top-secret-key",
              "router_forwards_x_api_key_to_child_b",
              got_b ? fwd_key_b : "<missing>");

        const std::string resp_xkey = http_request_loopback(
            rport, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: top-secret-key\r\nContent-Length: " +
                   std::to_string(body_b.size()) + "\r\n\r\n" + body_b);
        std::string fwd_key_x;
        const bool got_x = find_http_header_value(child_b.get_last_req(), "x-api-key", fwd_key_x);
        check(resp_xkey.find("200 OK") != std::string::npos && got_x && fwd_key_x == "top-secret-key",
              "router_forwards_x_api_key_from_xkey_client",
              got_x ? fwd_key_x : "<missing>");
    }

    rstop.store(true);
    rthread.join();
    router.shutdown_all();
    child_a.shutdown();
    child_b.shutdown();
}

} // namespace

int main() {
    test_cli_args_hardening();
    test_model_router();
    test_model_router_security_and_concurrency();
    std::printf("test_m5_depth_host: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
