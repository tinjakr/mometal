// M5 Multi-Model Router Process (NORTH_STAR 4.9 "Multi-model" & M5 Depth).
// Pure C++20 + POSIX sockets/fork/exec/waitpid. One model per child process so process exit is
// the exact OS memory barrier; routes OpenAI/Anthropic requests by JSON `model` field with LRU eviction.
#pragma once

#include "http_codec.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

namespace mi::server {

struct RouteEntry {
    std::string model_id;
    std::string model_spec;
};

struct RouterConfig {
    std::string host = "127.0.0.1";
    int port = 8089;
    size_t max_resident = 1;
    std::string mometal_bin = "mometal";
    std::string api_key;
    std::vector<RouteEntry> routes;
    std::string cors_origin;
};

struct ChildHandle {
    pid_t pid  = -1;
    int   port = 0;
};

struct RouterStats {
    uint64_t requests_routed = 0;
    uint64_t spawns          = 0;
    uint64_t evictions       = 0;
    uint64_t errors          = 0;
};

inline bool parse_route_spec(std::string_view spec, RouteEntry& out) {
    const size_t eq = spec.find('=');
    if (eq == std::string_view::npos || eq == 0u || eq + 1u >= spec.size()) return false;
    out.model_id = std::string(spec.substr(0, eq));
    out.model_spec = std::string(spec.substr(eq + 1u));
    return true;
}

class ModelRouter {
public:
    using SpawnFn = std::function<ChildHandle(const RouteEntry& entry)>;
    using StopFn  = std::function<void(const ChildHandle& child)>;

    static constexpr int    kMaxActiveClients = 32;
    static constexpr size_t kMaxTotalInflightBodyBytes = 128ull * 1024ull * 1024ull;

    explicit ModelRouter(RouterConfig cfg, SpawnFn spawner = nullptr, StopFn stopper = nullptr)
        : cfg_(std::move(cfg)),
          using_default_spawner_(!spawner),
          spawner_(spawner ? std::move(spawner) : [this](const RouteEntry& e) { return default_spawn(e); }),
          stopper_(stopper ? std::move(stopper) : [](const ChildHandle& c) { default_stop(c); }) {
        if (cfg_.max_resident == 0u) cfg_.max_resident = 1u;
        for (const auto& r : cfg_.routes) route_map_[r.model_id] = r;
    }

    ~ModelRouter() { shutdown_all(); }

    ModelRouter(const ModelRouter&) = delete;
    ModelRouter& operator=(const ModelRouter&) = delete;

    // Start listening socket (supports port == 0 ephemeral binding and IPv4/IPv6 loopback).
    int bind_and_listen() {
        for (unsigned char c : cfg_.cors_origin) {
            if (c == '\r' || c == '\n' || c == '\0') {
                throw std::runtime_error("ModelRouter: cors_origin must not contain CR, LF, or NUL characters");
            }
        }
        for (unsigned char c : cfg_.api_key) {
            if (c == '\r' || c == '\n' || c == '\0') {
                throw std::runtime_error("ModelRouter: api_key must not contain CR, LF, or NUL characters");
            }
        }
        if (cfg_.port < 0 || cfg_.port > 65535) {
            throw std::runtime_error("ModelRouter: invalid port: " + std::to_string(cfg_.port));
        }
        if (cfg_.api_key.empty() && !mi::server_detail::is_loopback_bind_host(cfg_.host)) {
            throw std::runtime_error(
                "ModelRouter: refusing to bind non-loopback address '" + cfg_.host +
                "' without --api-key");
        }
        {
            std::lock_guard<std::mutex> llk(listen_mu_);
            close_listen_fds_locked();
        }

        std::string bind_host_str = cfg_.host;
        if (bind_host_str.size() >= 2u && bind_host_str.front() == '[' && bind_host_str.back() == ']') {
            bind_host_str = bind_host_str.substr(1, bind_host_str.size() - 2u);
        }

        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_PASSIVE;
        const std::string port_str = std::to_string(cfg_.port);
        addrinfo* res = nullptr;
        const int gai_rc = ::getaddrinfo(bind_host_str.empty() ? nullptr : bind_host_str.c_str(),
                                         port_str.c_str(), &hints, &res);
        if (gai_rc != 0 || res == nullptr) {
            throw std::runtime_error("ModelRouter: invalid host '" + cfg_.host + "': " + ::gai_strerror(gai_rc));
        }
        struct AddrInfoGuard {
            addrinfo* p = nullptr;
            ~AddrInfoGuard() { if (p != nullptr) ::freeaddrinfo(p); }
        } ai_guard{res};

        int srv = -1;
        int last_err = 0;
        for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            const int s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (s < 0) {
                last_err = errno;
                continue;
            }
            int yes = 1;
            (void)::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
            (void)::fcntl(s, F_SETFD, FD_CLOEXEC);
            const int sfl = ::fcntl(s, F_GETFL, 0);
            if (sfl >= 0) (void)::fcntl(s, F_SETFL, sfl | O_NONBLOCK);
            if (::bind(s, rp->ai_addr, rp->ai_addrlen) == 0) {
                srv = s;
                break;
            }
            last_err = errno;
            ::close(s);
        }
        if (srv < 0) {
            throw std::runtime_error("ModelRouter: bind() failed on " + cfg_.host + ":" + port_str +
                                     " (" + std::strerror(last_err) + ")");
        }
        if (::listen(srv, 64) != 0) {
            const int err = errno;
            ::close(srv);
            throw std::runtime_error(std::string("ModelRouter: listen() failed (") + std::strerror(err) + ")");
        }

        int bound_port = cfg_.port;
        sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        if (::getsockname(srv, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
            if (ss.ss_family == AF_INET) {
                bound_port = static_cast<int>(ntohs(reinterpret_cast<const sockaddr_in*>(&ss)->sin_port));
            } else if (ss.ss_family == AF_INET6) {
                bound_port = static_cast<int>(ntohs(reinterpret_cast<const sockaddr_in6*>(&ss)->sin6_port));
            }
        }
        int wp[2] = {-1, -1};
        if (::pipe(wp) == 0) {
            for (int k = 0; k < 2; ++k) {
                (void)::fcntl(wp[k], F_SETFD, FD_CLOEXEC);
                const int wfl = ::fcntl(wp[k], F_GETFL, 0);
                if (wfl >= 0) (void)::fcntl(wp[k], F_SETFL, wfl | O_NONBLOCK);
            }
        }
        {
            std::lock_guard<std::mutex> llk(listen_mu_);
            listen_fd_ = srv;
            wake_pipe_[0] = wp[0];
            wake_pipe_[1] = wp[1];
        }
        shutting_down_.store(false, std::memory_order_release);
        return bound_port;
    }

    // Ensure `model_id` has a live child server; evicts an unpinned LRU child if over max_resident.
    ChildHandle ensure_resident(const std::string& model_id) {
        ChildLease lease = acquire_lease(model_id);
        return lease.child();
    }

    void shutdown_all() {
        shutting_down_.store(true, std::memory_order_release);
        wake_accept_loop();
        {
            std::unique_lock<std::mutex> llk(listen_mu_);
            listen_cv_.wait(llk, [this]() { return !accept_loop_active_; });
            close_listen_fds_locked();
        }
        abort_active_client_fds();
        state_cv_.notify_all();
        wait_for_workers();

        std::vector<ChildHandle> to_stop;
        {
            std::unique_lock<std::mutex> lk(mu_);
            state_cv_.wait(lk, [this]() {
                return spawning_.empty() && stopping_models_.empty();
            });
            to_stop.reserve(resident_.size());
            for (const auto& kv : resident_) {
                to_stop.push_back(kv.second->child);
            }
            resident_.clear();
            lru_.clear();
        }
        for (const auto& ch : to_stop) {
            stopper_(ch);
        }
        join_all_drainers();
    }

    RouterStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    void serve_until(std::atomic<bool>& stop_flag) {
        int lfd = -1;
        int wfd = -1;
        {
            std::unique_lock<std::mutex> llk(listen_mu_);
            if (shutting_down_.load(std::memory_order_acquire)) return;
            if (listen_fd_ < 0) {
                llk.unlock();
                (void)bind_and_listen();
                llk.lock();
                if (shutting_down_.load(std::memory_order_acquire) || listen_fd_ < 0) return;
            }
            accept_loop_active_ = true;
            lfd = listen_fd_;
            wfd = wake_pipe_[0];
        }

        {
            struct AcceptLoopGuard {
                ModelRouter* self;
                ~AcceptLoopGuard() {
                    std::lock_guard<std::mutex> lk(self->listen_mu_);
                    self->accept_loop_active_ = false;
                    self->listen_cv_.notify_all();
                }
            } loop_guard{this};

            while (!stop_flag.load(std::memory_order_relaxed) &&
                   !shutting_down_.load(std::memory_order_acquire)) {
                pollfd pfds[2]{};
                nfds_t nfds = 1;
                pfds[0] = pollfd{lfd, POLLIN, 0};
                if (wfd >= 0) {
                    pfds[1] = pollfd{wfd, POLLIN, 0};
                    nfds = 2;
                }
                const int rc = ::poll(pfds, nfds, 50);
                if (rc <= 0) continue;
                if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
                    char drain[64];
                    while (::read(wfd, drain, sizeof(drain)) > 0) {}
                    continue;
                }
                if ((pfds[0].revents & POLLIN) == 0) continue;
                int cfd = -1;
                do {
                    cfd = ::accept(lfd, nullptr, nullptr);
                } while (cfd < 0 && errno == EINTR);
                if (cfd < 0) continue;
                configure_client_socket(cfd);

                // Register client FD under active_fds_mu_ (checking shutting_down_) BEFORE spawning
                // the worker thread so shutdown_all() can never miss a freshly accepted socket.
                if (!try_register_client_fd(cfd)) {
                    ::close(cfd);
                    break;
                }

                if (active_clients_.fetch_add(1, std::memory_order_acq_rel) >= kMaxActiveClients) {
                    active_clients_.fetch_sub(1, std::memory_order_acq_rel);
                    mi::server_detail::send_json_response(
                        cfd, 503, "Service Unavailable",
                        mi::server_detail::make_openai_error_json("too many active connections", "server_error"),
                        {}, /*head_only=*/false, /*timeout_ms=*/200);
                    unregister_client_fd(cfd);
                    ::close(cfd);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> wlk(worker_mu_);
                    ++live_workers_;
                }
                try {
                    std::thread([this, cfd]() {
                        struct WorkerGuard {
                            ModelRouter* self;
                            int fd;
                            ~WorkerGuard() {
                                self->unregister_client_fd(fd);
                                if (fd >= 0) ::close(fd);
                                self->active_clients_.fetch_sub(1, std::memory_order_acq_rel);
                                std::lock_guard<std::mutex> lk(self->worker_mu_);
                                if (--self->live_workers_ == 0) {
                                    self->worker_cv_.notify_all();
                                }
                            }
                        } guard{this, cfd};

                        try {
                            handle_client(cfd);
                        } catch (...) {
                        }
                    }).detach();
                } catch (...) {
                    unregister_client_fd(cfd);
                    active_clients_.fetch_sub(1, std::memory_order_acq_rel);
                    ::close(cfd);
                    std::lock_guard<std::mutex> wlk(worker_mu_);
                    if (--live_workers_ == 0) {
                        worker_cv_.notify_all();
                    }
                }
            }
        }

        shutting_down_.store(true, std::memory_order_release);
        abort_active_client_fds();
        state_cv_.notify_all();
        wait_for_workers();
        {
            std::lock_guard<std::mutex> llk(listen_mu_);
            if (!accept_loop_active_) {
                close_listen_fds_locked();
            }
        }
    }

    static std::string extract_model_from_json_body(std::string_view body) {
        if (body.empty()) return {};
        try {
            const mi::Json j = mi::parse_json(body);
            if (j.is_object() && j.contains("model") && j["model"].is_string()) {
                return j["model"].as_string();
            }
        } catch (...) {
        }
        return {};
    }

private:
    struct ResidentEntry {
        ChildHandle child;
        std::list<std::string>::iterator lru_it;
        size_t active_requests = 0;
    };

    struct PipeDrainer {
        std::atomic<bool> done{false};
        std::thread th;
    };

    class ChildLease {
    public:
        ChildLease() = default;
        ChildLease(ModelRouter* router, std::shared_ptr<ResidentEntry> entry) noexcept
            : router_(router), entry_(std::move(entry)) {}
        ~ChildLease() { release(); }

        ChildLease(const ChildLease&) = delete;
        ChildLease& operator=(const ChildLease&) = delete;

        ChildLease(ChildLease&& other) noexcept
            : router_(std::exchange(other.router_, nullptr)),
              entry_(std::move(other.entry_)) {}

        ChildLease& operator=(ChildLease&& other) noexcept {
            if (this != &other) {
                release();
                router_ = std::exchange(other.router_, nullptr);
                entry_ = std::move(other.entry_);
            }
            return *this;
        }

        ChildHandle child() const noexcept { return entry_ ? entry_->child : ChildHandle{}; }

        void release() noexcept {
            if (router_ && entry_) {
                router_->release_lease(entry_);
                entry_.reset();
                router_ = nullptr;
            }
        }

    private:
        ModelRouter* router_ = nullptr;
        std::shared_ptr<ResidentEntry> entry_;
    };

    void release_lease(const std::shared_ptr<ResidentEntry>& ent) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (ent->active_requests > 0u) --ent->active_requests;
        if (ent->active_requests == 0u) state_cv_.notify_all();
    }

    mi::ServerConfig make_security_cfg() const {
        mi::ServerConfig sc{};
        sc.host = cfg_.host;
        sc.port = cfg_.port;
        sc.api_key = cfg_.api_key;
        sc.cors_origin = cfg_.cors_origin;
        return sc;
    }

    static void set_cloexec_and_nosigpipe(int fd) noexcept {
        if (fd < 0) return;
        (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
    }

    static void configure_client_socket(int fd) noexcept {
        set_cloexec_and_nosigpipe(fd);
        const int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0 && (fl & O_NONBLOCK) != 0) {
            (void)::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
        }
        int nodelay = 1;
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        timeval rtv{15, 0};
        timeval stv{30, 0};
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
    }

    void close_listen_fds_locked() noexcept {
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (wake_pipe_[0] >= 0) {
            ::close(wake_pipe_[0]);
            wake_pipe_[0] = -1;
        }
        if (wake_pipe_[1] >= 0) {
            ::close(wake_pipe_[1]);
            wake_pipe_[1] = -1;
        }
    }

    void wake_accept_loop() noexcept {
        std::lock_guard<std::mutex> lk(listen_mu_);
        if (wake_pipe_[1] >= 0) {
            const char b = 1;
            (void)::write(wake_pipe_[1], &b, 1);
        }
    }

    bool try_register_client_fd(int fd) {
        std::lock_guard<std::mutex> lk(active_fds_mu_);
        if (shutting_down_.load(std::memory_order_acquire)) {
            return false;
        }
        active_fds_.insert(fd);
        return true;
    }

    void unregister_client_fd(int fd) {
        std::lock_guard<std::mutex> lk(active_fds_mu_);
        active_fds_.erase(fd);
    }

    void abort_active_client_fds() {
        std::lock_guard<std::mutex> lk(active_fds_mu_);
        shutting_down_.store(true, std::memory_order_release);
        for (int fd : active_fds_) {
            (void)::shutdown(fd, SHUT_RDWR);
        }
    }

    void wait_for_workers() {
        std::unique_lock<std::mutex> lk(worker_mu_);
        worker_cv_.wait(lk, [this]() { return live_workers_ == 0; });
    }

    bool is_child_dead_and_reaped(const ChildHandle& ch) const noexcept {
        if (ch.pid <= 0) return false;
        int st = 0;
        pid_t wr = 0;
        do {
            wr = ::waitpid(ch.pid, &st, WNOHANG);
        } while (wr < 0 && errno == EINTR);
        if (wr == ch.pid) return true;
        if (wr < 0 && errno == ECHILD && using_default_spawner_) return true;
        return false;
    }

    // Acquire a pinned lease for `model_id`, spawning/evicting outside `mu_` and skipping pinned LRU entries.
    ChildLease acquire_lease(const std::string& model_id) {
        RouteEntry route{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto rit = route_map_.find(model_id);
            if (rit == route_map_.end()) {
                throw std::out_of_range("Unknown model route: " + model_id);
            }
            route = rit->second;
        }

        while (true) {
            std::vector<std::pair<std::string, ChildHandle>> victims_to_stop;
            bool need_spawn = false;

            {
                std::unique_lock<std::mutex> lk(mu_);
                if (shutting_down_.load(std::memory_order_acquire)) {
                    throw std::runtime_error("ModelRouter shutting down");
                }

                // Wait if this model is currently being spawned or stopped by another worker.
                if (spawning_.count(model_id) > 0u || stopping_models_.count(model_id) > 0u) {
                    state_cv_.wait(lk, [this, &model_id]() {
                        return shutting_down_.load(std::memory_order_acquire) ||
                               (spawning_.count(model_id) == 0u && stopping_models_.count(model_id) == 0u);
                    });
                    continue;
                }

                // Fast path: already resident and alive.
                if (auto it = resident_.find(model_id); it != resident_.end()) {
                    if (is_child_dead_and_reaped(it->second->child)) {
                        lru_.erase(it->second->lru_it);
                        resident_.erase(it);
                        state_cv_.notify_all();
                        // Fall through to respawn.
                    } else {
                        lru_.splice(lru_.begin(), lru_, it->second->lru_it);
                        ++it->second->active_requests;
                        return ChildLease(this, it->second);
                    }
                }

                // Reap any crashed resident entries first before evicting live ones.
                for (auto it = lru_.begin(); it != lru_.end(); ) {
                    auto vit = resident_.find(*it);
                    if (vit != resident_.end() && is_child_dead_and_reaped(vit->second->child)) {
                        resident_.erase(vit);
                        it = lru_.erase(it);
                        state_cv_.notify_all();
                    } else {
                        ++it;
                    }
                }

                // Evict unpinned LRU entries until capacity allows reserving a slot for `model_id`.
                while (resident_.size() + spawning_.size() >= cfg_.max_resident) {
                    bool evicted_one = false;
                    for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
                        auto vit = resident_.find(*rit);
                        if (vit != resident_.end() && vit->second->active_requests == 0u) {
                            std::string vid = *rit;
                            ChildHandle vch = vit->second->child;
                            resident_.erase(vit);
                            lru_.erase(std::next(rit).base());
                            stopping_models_.insert(vid);
                            ++stats_.evictions;
                            victims_to_stop.emplace_back(std::move(vid), vch);
                            evicted_one = true;
                            break;
                        }
                    }
                    if (!evicted_one) break;
                }

                if (resident_.size() + spawning_.size() < cfg_.max_resident) {
                    spawning_.insert(model_id);
                    need_spawn = true;
                } else {
                    // All resident children are pinned or slots are currently spawning; wait for a release.
                    if (victims_to_stop.empty()) {
                        state_cv_.wait(lk);
                        continue;
                    }
                }
            }

            // Stop evicted children completely outside `mu_`.
            if (!victims_to_stop.empty()) {
                for (const auto& v : victims_to_stop) {
                    stopper_(v.second);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (const auto& v : victims_to_stop) {
                        stopping_models_.erase(v.first);
                    }
                }
                state_cv_.notify_all();
            }

            if (!need_spawn) continue;

            // Spawn the new child outside `mu_`.
            ChildHandle ch{};
            try {
                ch = spawner_(route);
                if (ch.port <= 0 || ch.port > 65535) {
                    if (ch.pid > 0) stopper_(ch);
                    throw std::runtime_error("ModelRouter: child failed to bind a valid port");
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    spawning_.erase(model_id);
                }
                state_cv_.notify_all();
                throw;
            }

            bool abort_due_to_shutdown = false;
            std::shared_ptr<ResidentEntry> ent;
            {
                std::lock_guard<std::mutex> lk(mu_);
                spawning_.erase(model_id);
                if (shutting_down_.load(std::memory_order_acquire)) {
                    abort_due_to_shutdown = true;
                } else {
                    lru_.push_front(model_id);
                    ent = std::make_shared<ResidentEntry>();
                    ent->child = ch;
                    ent->lru_it = lru_.begin();
                    ent->active_requests = 1u;
                    resident_[model_id] = ent;
                    ++stats_.spawns;
                }
            }
            state_cv_.notify_all();

            if (abort_due_to_shutdown) {
                stopper_(ch);
                throw std::runtime_error("ModelRouter shutting down");
            }
            return ChildLease(this, std::move(ent));
        }
    }

    bool send_all_checked(int fd, std::string_view data, int timeout_ms = 30000) const noexcept {
        size_t off = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (off < data.size()) {
            int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
            flags |= MSG_NOSIGNAL;
#endif
            const ssize_t n = ::send(fd, data.data() + off, data.size() - off, flags);
            if (n > 0) {
                off += static_cast<size_t>(n);
                continue;
            }
            if (n == 0) return false;
            if (errno == EINTR) continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK) return false;
            if (shutting_down_.load(std::memory_order_acquire)) return false;
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            const int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
            pollfd pfd{fd, POLLOUT, 0};
            const int pr = ::poll(&pfd, 1, slice_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
        }
        return true;
    }

    bool send_two_checked(int fd, std::string_view a, std::string_view b, int timeout_ms = 30000) const noexcept {
        size_t off_a = 0;
        size_t off_b = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (off_a < a.size() || off_b < b.size()) {
            iovec iov[2];
            int iovcnt = 0;
            if (off_a < a.size()) {
                iov[iovcnt].iov_base = const_cast<char*>(a.data() + off_a);
                iov[iovcnt].iov_len = a.size() - off_a;
                ++iovcnt;
            }
            if (off_b < b.size()) {
                iov[iovcnt].iov_base = const_cast<char*>(b.data() + off_b);
                iov[iovcnt].iov_len = b.size() - off_b;
                ++iovcnt;
            }
            msghdr msg{};
            msg.msg_iov = iov;
            msg.msg_iovlen = static_cast<decltype(msg.msg_iovlen)>(iovcnt);
            int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
            flags |= MSG_NOSIGNAL;
#endif
            const ssize_t n = ::sendmsg(fd, &msg, flags);
            if (n > 0) {
                size_t rem = static_cast<size_t>(n);
                if (off_a < a.size()) {
                    const size_t take_a = std::min(rem, a.size() - off_a);
                    off_a += take_a;
                    rem -= take_a;
                }
                if (rem > 0 && off_b < b.size()) {
                    off_b += std::min(rem, b.size() - off_b);
                }
                continue;
            }
            if (n == 0) return false;
            if (errno == EINTR) continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK) return false;
            if (shutting_down_.load(std::memory_order_acquire)) return false;
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            const int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
            pollfd pfd{fd, POLLOUT, 0};
            const int pr = ::poll(&pfd, 1, slice_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
        }
        return true;
    }

    std::string build_forward_request(const std::string& method,
                                      const std::string& path,
                                      int child_port,
                                      const mi::server_detail::RequestHeaders& req_hdr,
                                      size_t body_size) const {
        std::string req;
        req.reserve(256u + path.size() + cfg_.api_key.size());
        req += method;
        req += ' ';
        req += path;
        req += " HTTP/1.1\r\n";
        req += "Host: 127.0.0.1:";
        req += std::to_string(child_port);
        req += "\r\n";
        if (!req_hdr.origin.empty()) {
            req += "Origin: ";
            req += req_hdr.origin;
            req += "\r\n";
        }
        if (!cfg_.api_key.empty()) {
            req += "x-api-key: ";
            req += cfg_.api_key;
            req += "\r\n";
        }
        req += "Content-Type: application/json\r\n";
        req += "Content-Length: ";
        req += std::to_string(body_size);
        req += "\r\n";
        req += "Connection: close\r\n\r\n";
        return req;
    }

    // Proxies `fwd_hdrs` + `req_body` to child on 127.0.0.1:child_port without copying the payload,
    // immediately frees both request buffers and invokes `on_payload_freed` before streaming the response.
    // Returns false if upstream connect/send failed or 0 bytes were received before EOF/error.
    bool proxy_to_child(int client_fd,
                        int child_port,
                        std::string&& fwd_hdrs,
                        std::string&& req_body,
                        const std::function<void()>& on_payload_freed,
                        bool& sent_to_client) const {
        sent_to_client = false;
        struct PayloadCleanup {
            std::string& hdrs;
            std::string& body;
            const std::function<void()>& on_freed;
            bool done = false;
            void release_now() noexcept {
                if (!done) {
                    done = true;
                    hdrs.clear();
                    hdrs.shrink_to_fit();
                    body.clear();
                    body.shrink_to_fit();
                    if (on_freed) {
                        try { on_freed(); } catch (...) {}
                    }
                }
            }
            ~PayloadCleanup() { release_now(); }
        } payload_cleanup{fwd_hdrs, req_body, on_payload_freed};

        const int ufd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (ufd < 0) return false;
        struct FdCloser {
            int fd = -1;
            ~FdCloser() { if (fd >= 0) ::close(fd); }
        } ufd_guard{ufd};

        set_cloexec_and_nosigpipe(ufd);
        int nodelay = 1;
        (void)::setsockopt(ufd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(child_port));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        int crc = -1;
        do {
            crc = ::connect(ufd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        } while (crc < 0 && errno == EINTR);
        if (crc != 0) return false;

        const bool sent_ok = send_two_checked(ufd, fwd_hdrs, req_body);
        payload_cleanup.release_now();
        if (!sent_ok) return false;

        char buf[8192];
        size_t total_forwarded = 0;
        while (true) {
            pollfd pfd{ufd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, 250);
            if (pr == 0) {
                if (shutting_down_.load(std::memory_order_acquire)) break;
                if (mi::server_detail::is_client_disconnected(client_fd, /*detect_fin=*/false)) break;
                continue;
            }
            if (pr < 0) {
                if (errno == EINTR) continue;
                return total_forwarded > 0u;
            }
            ssize_t n = 0;
            do {
                n = ::recv(ufd, buf, sizeof(buf), 0);
            } while (n < 0 && errno == EINTR);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return false;
            }
            if (n == 0) break;
            if (!send_all_checked(client_fd, std::string_view(buf, static_cast<size_t>(n)))) {
                return false;
            }
            sent_to_client = true;
            total_forwarded += static_cast<size_t>(n);
        }
        return total_forwarded > 0u;
    }

    void handle_client(int cfd) {
        using namespace mi::server_detail;

        std::string rx_carry, method, path, body, err_msg;
        int err_status = 0;
        bool client_keep_alive = false;
        bool clean_eof = false;
        RequestHeaders req_hdr;
        HttpBodyState body_st;

        auto send_read_err = [&](const std::string& cors_hdr = {}) {
            if (err_status != 0) {
                const char* stxt = (err_status == 413) ? "Payload Too Large"
                                 : (err_status == 431) ? "Request Header Fields Too Large"
                                 : (err_status == 417) ? "Expectation Failed"
                                 : (err_status == 408) ? "Request Timeout"
                                 : (err_status == 503) ? "Service Unavailable"
                                 : "Bad Request";
                const char* oai_type = (err_status >= 500) ? "server_error" : "invalid_request_error";
                send_json_response(cfd, err_status, stxt, make_openai_error_json(err_msg, oai_type), cors_hdr);
                drain_and_halfclose_on_error(cfd);
            }
        };

        if (!read_http_headers(cfd, rx_carry, method, path, req_hdr, body_st, err_status, err_msg,
                               client_keep_alive, /*header_timeout_ms=*/15000, &clean_eof, &shutting_down_)) {
            if (!clean_eof) send_read_err();
            return;
        }
        (void)client_keep_alive;

        const mi::ServerConfig sec_cfg = make_security_cfg();
        const std::string cors = allowed_cors_origin(sec_cfg, req_hdr.origin);
        if (!is_allowed_host_header(sec_cfg, req_hdr.host)) {
            send_json_response(cfd, 403, "Forbidden", make_openai_error_json(
                "Host header '" + req_hdr.host + "' is not allowed while the router listens on a loopback address"));
            drain_and_halfclose_on_error(cfd);
            return;
        }
        if (!req_hdr.origin.empty() && cors.empty()) {
            send_json_response(cfd, 403, "Forbidden", make_openai_error_json(
                "Origin '" + req_hdr.origin + "' is not allowed; start the router with --cors-origin to allow it"));
            drain_and_halfclose_on_error(cfd);
            return;
        }
        if (method != "OPTIONS" && !has_valid_api_key(sec_cfg, req_hdr)) {
            send_json_response(cfd, 401, "Unauthorized",
                               make_openai_error_json("missing or invalid API key", "authentication_error"), cors);
            drain_and_halfclose_on_error(cfd);
            return;
        }

        // Strip optional ?query string for local router route matching (preserve full `path` for forwarding).
        std::string route = path;
        if (const size_t qm = route.find('?'); qm != std::string::npos) {
            route.resize(qm);
        }

        if (method == "OPTIONS") {
            std::string resp = "HTTP/1.1 204 No Content\r\n";
            if (!cors.empty()) {
                const std::string allow_hdrs = sanitize_cors_request_headers(req_hdr.cors_request_headers);
                resp += cors_header_lines(cors);
                resp += "Access-Control-Allow-Headers: " +
                        (allow_hdrs.empty() ? std::string("Content-Type, Authorization, X-API-Key")
                                            : allow_hdrs) + "\r\n";
                resp += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
                resp += "Access-Control-Max-Age: 600\r\n";
            }
            resp += "Content-Length: 0\r\nConnection: close\r\n\r\n";
            (void)send_all_checked(cfd, resp);
            return;
        }

        if (route == "/health") {
            if (method != "GET" && method != "HEAD") {
                send_json_response(cfd, 405, "Method Not Allowed",
                                   make_openai_error_json("method not allowed"), cors);
                return;
            }
            mi::Json::Object resp;
            {
                std::lock_guard<std::mutex> lk(mu_);
                resp["status"] = "ok";
                resp["mode"] = "router";
                resp["configured_routes"] = static_cast<int64_t>(cfg_.routes.size());
                resp["resident_count"] = static_cast<int64_t>(resident_.size());
            }
            send_json_response(cfd, 200, "OK", mi::Json(std::move(resp)).dump(), cors,
                               /*head_only=*/(method == "HEAD"));
            return;
        }

        if (route == "/v1/models") {
            if (method != "GET" && method != "HEAD") {
                send_json_response(cfd, 405, "Method Not Allowed",
                                   make_openai_error_json("method not allowed"), cors);
                return;
            }
            mi::Json::Array data;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (const auto& r : cfg_.routes) {
                    mi::Json::Object m;
                    m["id"] = r.model_id;
                    m["object"] = "model";
                    m["resident"] = (resident_.count(r.model_id) > 0u);
                    data.push_back(std::move(m));
                }
            }
            mi::Json::Object resp;
            resp["object"] = "list";
            resp["data"] = std::move(data);
            send_json_response(cfd, 200, "OK", mi::Json(std::move(resp)).dump(), cors,
                               /*head_only=*/(method == "HEAD"));
            return;
        }

        if (route == "/v1/status") {
            if (method != "GET" && method != "HEAD") {
                send_json_response(cfd, 405, "Method Not Allowed",
                                   make_openai_error_json("method not allowed"), cors);
                return;
            }
            mi::Json::Object resp;
            {
                std::lock_guard<std::mutex> lk(mu_);
                mi::Json::Array res_arr;
                for (const auto& id : lru_) res_arr.push_back(id);
                resp["mode"] = "router";
                resp["max_resident"] = static_cast<int64_t>(cfg_.max_resident);
                resp["configured_routes"] = static_cast<int64_t>(cfg_.routes.size());
                resp["resident_models"] = std::move(res_arr);
                resp["spawns"] = static_cast<int64_t>(stats_.spawns);
                resp["evictions"] = static_cast<int64_t>(stats_.evictions);
                resp["requests_routed"] = static_cast<int64_t>(stats_.requests_routed);
                resp["errors"] = static_cast<int64_t>(stats_.errors);
            }
            send_json_response(cfd, 200, "OK", mi::Json(std::move(resp)).dump(), cors,
                               /*head_only=*/(method == "HEAD"));
            return;
        }

        const bool is_forward_route =
            (method == "POST") &&
            (route == "/v1/chat/completions" ||
             route == "/v1/completions" ||
             route == "/v1/messages" ||
             route == "/v1/responses" ||
             route == "/v1/messages/count_tokens" ||
             route == "/v1/messages/prewarm" ||
             route == "/v1/prewarm");
        if (!is_forward_route) {
            send_json_response(cfd, 404, "Not Found",
                               make_openai_error_json("not found", "invalid_request_error"), cors);
            drain_and_halfclose_on_error(cfd);
            return;
        }

        struct BodyBudgetGuard {
            std::atomic<size_t>& counter;
            size_t reserved = 0;
            void release() noexcept {
                if (reserved > 0u) {
                    counter.fetch_sub(reserved, std::memory_order_acq_rel);
                    reserved = 0u;
                }
            }
            ~BodyBudgetGuard() { release(); }
        } body_budget{inflight_body_bytes_, 0u};

        // Ensure `body` is freed before `body_budget` is released on every exit path.
        struct BodyBufferReleaser {
            std::string& buf;
            ~BodyBufferReleaser() {
                buf.clear();
                buf.shrink_to_fit();
            }
        } body_releaser{body};

        if (!read_http_body(cfd, body_st, body, rx_carry, err_status, err_msg,
                            &inflight_body_bytes_, kMaxTotalInflightBodyBytes, &body_budget.reserved,
                            &shutting_down_)) {
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            send_read_err(cors);
            return;
        }

        const std::string model_id = extract_model_from_json_body(body);
        if (model_id.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.errors;
            }
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            send_json_response(cfd, 400, "Bad Request",
                               make_openai_error_json("Missing JSON 'model' field for routing"), cors);
            return;
        }

        try {
            ChildLease lease = acquire_lease(model_id);
            const ChildHandle ch = lease.child();
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.requests_routed;
            }
            std::string fwd_hdrs = build_forward_request(method, path, ch.port, req_hdr, body.size());
            bool sent_to_client = false;
            if (!proxy_to_child(cfd, ch.port, std::move(fwd_hdrs), std::move(body),
                                [&]() noexcept { body_budget.release(); }, sent_to_client)) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++stats_.errors;
                }
                if (!sent_to_client) {
                    send_json_response(cfd, 502, "Bad Gateway",
                                       make_openai_error_json("Child server proxy failure", "server_error"), cors);
                }
            }
        } catch (const std::out_of_range& e) {
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.errors;
            }
            send_json_response(cfd, 404, "Not Found",
                               make_openai_error_json(e.what(), "invalid_request_error"), cors);
        } catch (const std::exception& e) {
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.errors;
            }
            send_json_response(cfd, 503, "Service Unavailable",
                               make_openai_error_json(e.what(), "server_error"), cors);
        }
    }

    void reap_finished_drainers() {
        std::vector<std::unique_ptr<PipeDrainer>> done_list;
        {
            std::lock_guard<std::mutex> lk(drain_mu_);
            for (auto it = drainers_.begin(); it != drainers_.end(); ) {
                if ((*it)->done.load(std::memory_order_acquire)) {
                    done_list.push_back(std::move(*it));
                    it = drainers_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& d : done_list) {
            if (d->th.joinable()) d->th.join();
        }
    }

    void join_all_drainers() {
        std::vector<std::unique_ptr<PipeDrainer>> all;
        {
            std::lock_guard<std::mutex> lk(drain_mu_);
            all.swap(drainers_);
        }
        for (auto& d : all) {
            if (d->th.joinable()) d->th.join();
        }
    }

    static int parse_port_from_line(std::string_view line) noexcept {
        constexpr std::string_view kNeedle = "http://127.0.0.1:";
        const size_t pos = line.find(kNeedle);
        if (pos == std::string_view::npos) return 0;
        size_t p = pos + kNeedle.size();
        if (p >= line.size() || line[p] < '0' || line[p] > '9') return 0;
        unsigned int val = 0;
        while (p < line.size() && line[p] >= '0' && line[p] <= '9') {
            val = val * 10u + static_cast<unsigned int>(line[p] - '0');
            if (val > 65535u) return 0;
            ++p;
        }
        return (val >= 1u && val <= 65535u) ? static_cast<int>(val) : 0;
    }

    // Default POSIX child spawner: spawns `mometal serve --model <spec> --host 127.0.0.1 --port 0 --parent-pid <pid> ...`.
    ChildHandle default_spawn(const RouteEntry& entry) {
        reap_finished_drainers();

        int pipefd[2] = {-1, -1};
        if (::pipe(pipefd) != 0) throw std::runtime_error("ModelRouter: pipe() failed");
        (void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
        (void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

        const int devnull_fd = ::open("/dev/null", O_RDWR | O_CLOEXEC);
        if (devnull_fd >= 0) (void)::fcntl(devnull_fd, F_SETFD, FD_CLOEXEC);

        long open_max = ::sysconf(_SC_OPEN_MAX);
        if (open_max < 256) open_max = 1024;
        if (open_max > 65536) open_max = 65536;
        const int max_fd_to_close = static_cast<int>(open_max);

        // Prepare all exec strings and argv BEFORE fork() so child runs only async-signal-safe syscalls.
        const pid_t parent_pid = ::getpid();
        std::string bin_s = cfg_.mometal_bin;
        std::string serve_s = "serve";
        std::string model_flag = "--model";
        std::string spec_s = entry.model_spec;
        std::string host_flag = "--host";
        std::string host_val = "127.0.0.1";
        std::string port_flag = "--port";
        std::string port_val = "0";
        std::string ppid_flag = "--parent-pid";
        std::string ppid_s = std::to_string(parent_pid);
        std::string name_flag = "--served-model-name";
        std::string name_val = entry.model_id;
        std::string cors_flag = "--cors-origin";
        std::string cors_val = cfg_.cors_origin;
        std::string api_key_flag = "--api-key";
        std::string api_key_val = cfg_.api_key;

        std::vector<char*> args = {
            bin_s.data(), serve_s.data(),
            model_flag.data(), spec_s.data(),
            host_flag.data(), host_val.data(),
            port_flag.data(), port_val.data(),
            ppid_flag.data(), ppid_s.data(),
            name_flag.data(), name_val.data(),
        };
        if (!cors_val.empty()) {
            args.push_back(cors_flag.data());
            args.push_back(cors_val.data());
        }
        if (!api_key_val.empty()) {
            args.push_back(api_key_flag.data());
            args.push_back(api_key_val.data());
        }
        args.push_back(nullptr);
        const char* exe_cstr = bin_s.c_str();
        char* const* argv_ptr = args.data();

        const pid_t pid = ::fork();
        if (pid < 0) {
            if (devnull_fd >= 0) ::close(devnull_fd);
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            throw std::runtime_error("ModelRouter: fork() failed");
        }
        if (pid == 0) {
            // Child process: strictly async-signal-safe syscalls only.
            int dn = devnull_fd;
            if (dn < 0) {
                dn = ::open("/dev/null", O_RDWR | O_CLOEXEC);
            }
            if (dn == STDERR_FILENO) {
                const int moved = ::fcntl(dn, F_DUPFD, 3);
                if (moved >= 0) dn = moved;
            }
            if (pipefd[1] != STDERR_FILENO) {
                (void)::dup2(pipefd[1], STDERR_FILENO);
            } else {
                (void)::fcntl(STDERR_FILENO, F_SETFD, 0);
            }
            if (dn >= 0) {
                if (dn != STDIN_FILENO) (void)::dup2(dn, STDIN_FILENO);
                else (void)::fcntl(STDIN_FILENO, F_SETFD, 0);
                if (dn != STDOUT_FILENO) (void)::dup2(dn, STDOUT_FILENO);
                else (void)::fcntl(STDOUT_FILENO, F_SETFD, 0);
            }
            // Close every descriptor > 2 so concurrent client sockets or pipes never leak into children.
            for (int fd = 3; fd < max_fd_to_close; ++fd) {
                ::close(fd);
            }
            ::execvp(exe_cstr, argv_ptr);
            ::_exit(127);
        }

        if (devnull_fd >= 0) ::close(devnull_fd);
        ::close(pipefd[1]);

        // Read complete '\n'-terminated lines from child stderr until `http://127.0.0.1:<port>` appears.
        std::string acc;
        char buf[512];
        int port = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (std::chrono::steady_clock::now() < deadline && port == 0 &&
               !shutting_down_.load(std::memory_order_acquire)) {
            pollfd pfd{pipefd[0], POLLIN, 0};
            const int pr = ::poll(&pfd, 1, 100);
            if (pr == 0) continue;
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            ssize_t n = 0;
            do {
                n = ::read(pipefd[0], buf, sizeof(buf));
            } while (n < 0 && errno == EINTR);
            if (n <= 0) break;
            acc.append(buf, static_cast<size_t>(n));
            size_t nl = std::string::npos;
            while ((nl = acc.find('\n')) != std::string::npos) {
                std::string_view line(acc.data(), nl);
                if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
                const int parsed = parse_port_from_line(line);
                acc.erase(0, nl + 1u);
                if (parsed > 0) {
                    port = parsed;
                    break;
                }
            }
            if (acc.size() > 65536u) {
                acc.erase(0, acc.size() - 4096u);
            }
        }

        if (port <= 0) {
            ::close(pipefd[0]);
            default_stop(ChildHandle{pid, 0});
            throw std::runtime_error("ModelRouter: child failed to report bound port for " + entry.model_id);
        }

        // Keep draining child stderr until child exits so child never hits EPIPE or blocks on a full pipe.
        try {
            auto drainer = std::make_unique<PipeDrainer>();
            std::atomic<bool>* done_flag = &drainer->done;
            std::lock_guard<std::mutex> dlk(drain_mu_);
            drainers_.reserve(drainers_.size() + 1u);
            drainer->th = std::thread([rfd = pipefd[0], done_flag]() {
                char sink[4096];
                while (true) {
                    const ssize_t n = ::read(rfd, sink, sizeof(sink));
                    if (n > 0) continue;
                    if (n < 0 && errno == EINTR) continue;
                    break;
                }
                ::close(rfd);
                done_flag->store(true, std::memory_order_release);
            });
            drainers_.push_back(std::move(drainer));
        } catch (...) {
            ::close(pipefd[0]);
            default_stop(ChildHandle{pid, port});
            throw;
        }
        return ChildHandle{pid, port};
    }

    static void default_stop(const ChildHandle& child) noexcept {
        if (child.pid <= 0) return;
        if (::kill(child.pid, SIGTERM) != 0 && errno == ESRCH) {
            int status = 0;
            while (::waitpid(child.pid, &status, WNOHANG) < 0 && errno == EINTR) {}
            return;
        }
        int status = 0;
        for (int i = 0; i < 50; ++i) {
            pid_t wr = 0;
            do {
                wr = ::waitpid(child.pid, &status, WNOHANG);
            } while (wr < 0 && errno == EINTR);
            if (wr == child.pid || wr < 0) return;
            ::usleep(50000);
        }
        (void)::kill(child.pid, SIGKILL);
        pid_t wr = 0;
        do {
            wr = ::waitpid(child.pid, &status, 0);
        } while (wr < 0 && errno == EINTR);
    }

    RouterConfig cfg_;
    bool using_default_spawner_ = true;
    SpawnFn spawner_;
    StopFn stopper_;
    std::mutex listen_mu_;
    std::condition_variable listen_cv_;
    bool accept_loop_active_ = false;
    int listen_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};
    std::atomic<bool> shutting_down_{false};
    std::atomic<int> active_clients_{0};
    std::atomic<size_t> inflight_body_bytes_{0};

    mutable std::mutex mu_;
    std::condition_variable state_cv_;
    std::unordered_map<std::string, RouteEntry> route_map_;
    std::list<std::string> lru_;
    std::unordered_map<std::string, std::shared_ptr<ResidentEntry>> resident_;
    std::unordered_set<std::string> spawning_;
    std::unordered_set<std::string> stopping_models_;
    RouterStats stats_{};

    std::mutex worker_mu_;
    std::condition_variable worker_cv_;
    int live_workers_ = 0;

    std::mutex active_fds_mu_;
    std::unordered_set<int> active_fds_;

    std::mutex drain_mu_;
    std::vector<std::unique_ptr<PipeDrainer>> drainers_;
};

} // namespace mi::server
