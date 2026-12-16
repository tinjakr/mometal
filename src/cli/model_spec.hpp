#pragma once

#include "../core/options.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mi {

inline std::string expand_tilde(const std::string& p) {
    if (p == "~") {
        if (auto home = options::get_string(options::OptionId::Home)) return *home;
    } else if (p.size() >= 2 && p[0] == '~' && p[1] == '/') {
        if (auto home = options::get_string(options::OptionId::Home)) return *home + p.substr(1);
    }
    return p;
}

inline std::string expand_model_alias(const std::string& spec) {
    if (spec == "qwen4") return "mlx-community/Qwen4-35B-A3B-4bit";
    if (spec == "qwen4-dflash") return "RadixArk/Qwen4-35B-A3B-Dflash2";
    if (spec == "qwen3.8" || spec == "qwen38") return "mlx-community/Qwen3.8-27B-4bit";
    if (spec == "qwen3.5-9b" || spec == "qwen35-9b") return "mlx-community/Qwen3.5-9B-MLX-4bit";
    if (spec == "qwen3.5-4b" || spec == "qwen35-4b") return "mlx-community/Qwen3.5-4B-MLX-4bit";
    if (spec == "cohere-transcribe-2-nano" || spec == "cohere-stt-nano")
        return "mlx-community/cohere-transcribe-2.0-nano-8bit";
    if (spec == "cohere-transcribe-2" || spec == "cohere-stt")
        return "mlx-community/cohere-transcribe-2.0-8bit";
    if (spec == "cohere-transcribe-2-nano-bf16")
        return "CohereLabs/cohere-transcribe-2.0-nano";
    if (spec == "cohere-transcribe-2-bf16")
        return "CohereLabs/cohere-transcribe-2.0";
    return spec;
}

// Resolves a local path (safetensors dir, .gguf file, or .gguf dir), HuggingFace org/repo cached locally,
// or built-in alias (qwen4, qwen3.8) to a local model path.
inline std::string resolve_model_spec(const std::string& raw_spec, bool require_config = true) {
    namespace fs = std::filesystem;
    auto is_gguf_file = [](const fs::path& f) {
        std::error_code fec;
        if (!fs::is_regular_file(f, fec) || fec) return false;
        std::string ext = f.extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return ext == ".gguf";
    };
    auto dir_has_gguf = [&](const fs::path& d) {
        std::error_code dec;
        for (const auto& entry : fs::directory_iterator(d, dec)) {
            if (dec) break;
            if (is_gguf_file(entry.path())) return true;
        }
        return false;
    };
    auto is_usable = [&](const fs::path& d) {
        if (is_gguf_file(d)) return true;
        std::error_code dec;
        if (!fs::is_directory(d, dec) || dec) return false;
        if (!require_config) {
            auto it = fs::directory_iterator(d, dec);
            return !dec && it != fs::directory_iterator();
        }
        if (fs::is_regular_file(d / "config.json", dec) && !dec) return true;
        return dir_has_gguf(d);
    };

    const std::string expanded = expand_tilde(raw_spec);
    if (is_usable(expanded)) return expanded;

    const std::string spec = expand_model_alias(expanded);
    const bool was_alias = (spec != expanded);
    if (was_alias && is_usable(spec)) return spec;

    // Recognize HuggingFace repo IDs ("org/repo", single slash, safe path components).
    const size_t slash = spec.find('/');
    const bool is_hf_repo = (slash != std::string::npos && slash > 0 && slash + 1 < spec.size() &&
                             spec.find('/', slash + 1) == std::string::npos &&
                             spec[0] != '/' && spec[0] != '.');
    if (!is_hf_repo) return expanded;

    const std::string org = spec.substr(0, slash);
    const std::string repo = spec.substr(slash + 1);
    auto safe_component = [](const std::string& s) {
        return !s.empty() && s != "." && s != ".." &&
               s.find('/') == std::string::npos &&
               s.find('\\') == std::string::npos &&
               s.find("..") == std::string::npos &&
               s.find('\0') == std::string::npos;
    };
    if (!safe_component(org) || !safe_component(repo)) {
        throw std::runtime_error("Invalid HuggingFace model spec: '" + spec + "'");
    }

    // If a non-alias local directory exists at raw_spec (e.g. "models/foo" without config.json yet),
    // return it only if no cached HF snapshot matches below.
    const std::string cache_name = "models--" + org + "--" + repo;

    std::vector<fs::path> hub_roots;
    if (auto hc = options::get_string(options::OptionId::HfHubCache)) {
        hub_roots.emplace_back(expand_tilde(*hc));
    }
    if (auto hh = options::get_string(options::OptionId::HfHome)) {
        hub_roots.push_back(fs::path(expand_tilde(*hh)) / "hub");
    }
    const auto home = options::get_string(options::OptionId::Home);
    if (home.has_value()) {
        hub_roots.push_back(fs::path(*home) / ".cache" / "huggingface" / "hub");
    }

    for (const fs::path& hub : hub_roots) {
        const fs::path repo_root = hub / cache_name;
        const fs::path snaps = repo_root / "snapshots";
        std::error_code sec;
        if (!fs::is_directory(snaps, sec) || sec) continue;

        // Prefer refs/main when present and its revision is a single safe path component.
        std::ifstream rf(repo_root / "refs" / "main");
        if (rf.good()) {
            std::string rev;
            std::getline(rf, rev);
            while (!rev.empty() && (rev.back() == '\r' || rev.back() == '\n' || rev.back() == ' ')) rev.pop_back();
            if (safe_component(rev) && is_usable(snaps / rev)) return (snaps / rev).string();
        }

        // Fall back to the newest usable snapshot directory.
        std::vector<std::pair<fs::file_time_type, fs::path>> cands;
        std::error_code dec;
        for (const auto& entry : fs::directory_iterator(snaps, dec)) {
            if (dec) break;
            if (is_usable(entry.path())) {
                std::error_code tec;
                auto mt = fs::last_write_time(entry.path(), tec);
                cands.emplace_back(tec ? fs::file_time_type::min() : mt, entry.path());
            }
        }
        if (!cands.empty()) {
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            return cands.front().second.string();
        }
    }

    if (home.has_value()) {
        const fs::path local_m = fs::path(*home) / "models" / repo;
        if (is_usable(local_m)) return local_m.string();
    }

    std::error_code lec;
    if (!was_alias && fs::is_directory(expanded, lec) && !lec) return expanded;

    throw std::runtime_error("Model '" + spec + "' not found locally. Download with:\n  mometal pull " + raw_spec);
}

inline std::string default_model_id(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::string cleaned = model_dir;
    while (cleaned.size() > 1 && cleaned.back() == '/') cleaned.pop_back();
    fs::path p(cleaned);
    {
        std::error_code ec;
        fs::path canon = fs::weakly_canonical(p, ec);
        if (!ec && !canon.empty()) p = std::move(canon);
    }
    // HuggingFace hub snapshot: .../models--<org>--<repo>/snapshots/<revision> -> "<repo>"
    if (p.has_parent_path() && p.parent_path().filename() == "snapshots") {
        const std::string hub_dir = p.parent_path().parent_path().filename().string();
        if (hub_dir.rfind("models--", 0) == 0) {
            const size_t sep = hub_dir.find("--", 8);
            if (sep != std::string::npos && sep + 2 < hub_dir.size()) {
                return hub_dir.substr(sep + 2);
            }
        }
    }
    std::string base = p.filename().string();
    return base.empty() ? cleaned : base;
}

} // namespace mi
