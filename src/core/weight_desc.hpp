#pragma once

// Model-source format descriptors (100% pure C++20; zero ObjC++/Metal headers).
// Shared across mometal_host (GGUF/config probing, BlockPlan builders, CLI) and mometal_runtime.

#include <cstdint>
#include <string>
#include <vector>

namespace mi {

enum class ModelFormat : uint8_t {
    UNKNOWN = 0,
    SAFETENSORS_DIR,
    GGUF_FILE,
    GGUF_DIR
};

// Summary produced by probing a local model path (directory of safetensors, single .gguf, or sharded .gguf dir).
struct ModelSourceInfo {
    ModelFormat format = ModelFormat::UNKNOWN;
    std::string root_path;                // canonical input path (file or directory)
    std::vector<std::string> shard_paths; // sorted shard file paths
    std::string arch;                     // normalized arch id ("qwen4", "qwen38", "lfm3", "llama", "qwen2", "qwen3", "mistral", "gemma2", "gemma3", "inkling2")
    std::string raw_model_type;           // raw config.json model_type or GGUF general.architecture

    bool is_gguf() const noexcept {
        return format == ModelFormat::GGUF_FILE || format == ModelFormat::GGUF_DIR;
    }
    bool is_safetensors() const noexcept {
        return format == ModelFormat::SAFETENSORS_DIR;
    }
};

// Maps a HuggingFace config.json `model_type` or GGUF `general.architecture` string to a normalized mometal arch ID.
inline std::string normalize_arch_name(const std::string& raw) {
    if (raw == "qwen3_5" || raw == "qwen3_5_text" || raw == "qwen35") return "qwen38";
    if (raw == "qwen3_5_moe" || raw == "qwen3_5_moe_text") return "qwen3_5_moe";
    if (raw == "qwen3_moe" || raw == "qwen3_moe_text" || raw == "qwen3moe") return "qwen3_moe";
    if (raw == "qwen2_moe" || raw == "qwen2_moe_text" || raw == "qwen2moe") return "qwen2_moe";
    if (raw == "mixtral") return "mixtral";
    if (raw == "qwen4_moe" || raw == "qwen4_moe_text" || raw == "qwen4moe") return "qwen4";
    if (raw == "inkling2_loop" || raw == "inkling2_loop_text") return "inkling2";
    if (raw == "lfm3" || raw == "lfm3_text") return "lfm3";
    if (raw == "llama") return "llama";
    if (raw == "mistral") return "mistral";
    if (raw == "qwen2" || raw == "qwen2_text") return "qwen2";
    if (raw == "qwen3" || raw == "qwen3_text") return "qwen3";
    if (raw == "gemma2" || raw == "gemma2_text") return "gemma2";
    if (raw == "gemma3" || raw == "gemma3_text") return "gemma3";
    return raw;
}

} // namespace mi
