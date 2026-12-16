#pragma once

#include <string>

namespace mi {

struct HfPullOptions {
    std::string spec;               // org/repo or built-in alias (qwen4, qwen3.5-9b, etc.)
    std::string revision = "main";  // branch, tag, or commit SHA
    std::string file_filter;        // optional filename/substring filter (e.g. for multi-GGUF repos)
};

// Native zero-Python HuggingFace Hub downloader backed by macOS NSURLSession.
// Writes directly into the standard HuggingFace cache layout
// (`$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/<sha>` + `refs/<rev>`)
// with HTTP Range resume, streaming disk writes, and atomic rename.
// Returns 0 on success, non-zero on error.
int hf_pull_model(const HfPullOptions& opts);

} // namespace mi
