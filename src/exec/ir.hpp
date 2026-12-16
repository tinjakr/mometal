// Shape-only checkpoint inspection: reads config.json and safetensors headers ONLY (zero weight bytes touched).
// Pure C++20 (zero Metal / ObjC++ headers).
#pragma once

#include "core/json.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi::exec {

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
};

struct ShapeOnlyCheckpoint {
    std::string model_type;
    mi::Json config;
    std::unordered_map<std::string, TensorMeta> tensors;

    static constexpr uint64_t kMaxConfigBytes = 16ull << 20u;        // 16 MiB cap for config.json / index.json
    static constexpr uint64_t kMaxSafetensorsHeader = 100ull << 20u; // 100 MiB cap for safetensors header

    static std::string read_bounded_file(const std::filesystem::path& p, uint64_t max_bytes, const char* label) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec) || ec) {
            throw std::runtime_error(std::string("ShapeOnlyCheckpoint: cannot open ") + p.string());
        }
        const uint64_t fsz = std::filesystem::file_size(p, ec);
        if (!ec && fsz > max_bytes) {
            throw std::runtime_error(std::string("ShapeOnlyCheckpoint: ") + label + " exceeds size limit: " + p.string());
        }
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error(std::string("ShapeOnlyCheckpoint: cannot open ") + p.string());
        }
        std::string out;
        if (!ec && fsz > 0u) out.reserve(static_cast<size_t>(fsz));
        char buf[65536];
        while (ifs) {
            ifs.read(buf, sizeof(buf));
            const std::streamsize got = ifs.gcount();
            if (got <= 0) break;
            if (out.size() + static_cast<size_t>(got) > static_cast<size_t>(max_bytes)) {
                throw std::runtime_error(std::string("ShapeOnlyCheckpoint: ") + label + " exceeds size limit: " + p.string());
            }
            out.append(buf, static_cast<size_t>(got));
        }
        return out;
    }

    static ShapeOnlyCheckpoint from_config_json(const std::string& json_text) {
        ShapeOnlyCheckpoint ckpt;
        ckpt.config = mi::parse_json(json_text);
        if (!ckpt.config.is_object()) {
            throw std::runtime_error("ShapeOnlyCheckpoint: config.json root must be a JSON object");
        }
        // Check text_config.model_type FIRST (multimodal/VLM wrappers place backbone model_type there).
        if (ckpt.config.contains("text_config") && ckpt.config["text_config"].is_object()) {
            const mi::Json& tc = ckpt.config["text_config"];
            if (tc.contains("model_type") && tc["model_type"].is_string() && !tc["model_type"].as_string().empty()) {
                ckpt.model_type = tc["model_type"].as_string();
            }
        }
        if (ckpt.model_type.empty() &&
            ckpt.config.contains("model_type") && ckpt.config["model_type"].is_string()) {
            ckpt.model_type = ckpt.config["model_type"].as_string();
        }
        return ckpt;
    }

    static ShapeOnlyCheckpoint from_dir(const std::string& model_dir) {
        const std::filesystem::path cfg_p = std::filesystem::path(model_dir) / "config.json";
        ShapeOnlyCheckpoint ckpt = from_config_json(read_bounded_file(cfg_p, kMaxConfigBytes, "config.json"));
        // Read safetensors JSON header ONLY (first 8 bytes = header length; zero weight bytes touched).
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(model_dir, ec)) {
            if (ec) break;
            std::error_code fec;
            if (!ent.is_regular_file(fec) || fec || ent.path().extension() != ".safetensors") continue;
            const uint64_t fsz = ent.file_size(fec);
            if (fec || fsz < sizeof(uint64_t)) continue;
            std::ifstream sf(ent.path(), std::ios::binary);
            if (!sf) continue;
            uint64_t hlen = 0;
            sf.read(reinterpret_cast<char*>(&hlen), 8);
            if (!sf || hlen == 0 || hlen > kMaxSafetensorsHeader || hlen > fsz - sizeof(uint64_t)) continue;
            std::string hdr(static_cast<size_t>(hlen), '\0');
            sf.read(hdr.data(), static_cast<std::streamsize>(hlen));
            if (!sf) continue;
            mi::Json hj;
            try {
                hj = mi::parse_json(hdr);
            } catch (const std::exception&) {
                continue;
            }
            if (hj.is_object()) {
                for (const auto& [k, v] : hj.as_object()) {
                    if (k == "__metadata__" || !v.is_object()) continue;
                    TensorMeta tm;
                    if (v.contains("dtype") && v["dtype"].is_string()) tm.dtype = v["dtype"].as_string();
                    bool shape_ok = true;
                    if (v.contains("shape")) {
                        if (!v["shape"].is_array()) {
                            shape_ok = false;
                        } else {
                            for (const auto& d : v["shape"].as_array()) {
                                if (!d.is_int() || d.as_int() < 0) {
                                    shape_ok = false;
                                    break;
                                }
                                tm.shape.push_back(d.as_int());
                            }
                        }
                    }
                    if (!shape_ok) continue;
                    ckpt.tensors[k] = std::move(tm);
                }
            }
        }
        // Index-only fallback (e.g., hosted CI fixtures with model.safetensors.index.json and no shard files).
        if (ckpt.tensors.empty()) {
            const std::filesystem::path idx_p = std::filesystem::path(model_dir) / "model.safetensors.index.json";
            std::error_code iec;
            if (std::filesystem::is_regular_file(idx_p, iec) && !iec) {
                try {
                    const std::string idx_text = read_bounded_file(idx_p, kMaxConfigBytes, "model.safetensors.index.json");
                    const auto idx = mi::parse_json(idx_text);
                    if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                        for (const auto& [k, v] : idx["weight_map"].as_object()) {
                            (void)v;
                            ckpt.tensors.emplace(k, TensorMeta{});
                        }
                    }
                } catch (const std::exception&) {}
            }
        }
        return ckpt;
    }
};

} // namespace mi::exec
