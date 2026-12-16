#pragma once

#include "model.hpp"
#include "stt.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace mi {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8089;
    std::string model_id;
    std::string cache_dir;
    uint64_t cache_max_bytes = 6ull * 1024 * 1024 * 1024;
    int min_disk_cache_tokens = 1024;
    bool enable_keep_warm = true;
    // Extra web origin allowed to call the server, or "*" for any. Pages served from this machine are always allowed.
    std::string cors_origin;
    // When set, every request must carry it as "Authorization: Bearer KEY" or "x-api-key: KEY".
    std::string api_key;
    // Default reasoning effort for OpenAI requests that omit reasoning_effort / enable_thinking (default: "none").
    std::string default_effort = "none";
    // Strip Claude Code's per-session attribution line (`x-anthropic-billing-header:...`) before tokenization (default: on).
    bool strip_attribution = true;
    // Server-default sampling options from the M1 option table (fallback: request -> server default -> API default).
    // Penalties never fall back; they apply only when sent in a request (NORTH_STAR.md 4.9).
    std::optional<float>    default_temperature;
    std::optional<int>      default_top_k;
    std::optional<float>    default_top_p;
    std::optional<uint64_t> default_seed;
    // Optional parent router PID (--parent-pid): exit gracefully when parent dies.
    int parent_pid = 0;
    // Optional local Unix domain socket path (--vision-sock) for zero-copy IOSurface / raw frame pair ingest.
    std::string vision_sock_path;
    // Optional built-in speech-to-text engine (--stt) serving POST /v1/audio/transcriptions and POST /transcribe.
    SttEngine* stt = nullptr;
};

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg);

// Handle HTTP connection on `client_fd` (takes ownership and closes `client_fd`).
// Set `allow_keep_alive = true` to serve multiple sequential HTTP/1.1 requests over one socket.
void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg,
                                  int client_fd, bool allow_keep_alive = false);

} // namespace mi
