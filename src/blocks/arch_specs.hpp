#pragma once

// Pure-C++20 declarative BlockPlan builders for HuggingFace config.json (Safetensors) and GGUF metadata.
// Lives in mometal_host so every architecture plan is unit-testable with zero GPU or ObjC++.

#include "block_plan.hpp"
#include "../core/gguf.hpp"
#include "../core/json.hpp"

#include <string>

namespace mi::blocks {

// Returns true if the normalized architecture name can be executed by BlockGraphModel.
bool is_block_plan_arch(const std::string& normalized_arch) noexcept;

// Strictly validates a HuggingFace config.json against supported keys and implemented semantics
// across all supported architectures (BlockPlan families + qwen4, inkling2).
// Throws std::runtime_error naming the offending key/value on any unsupported or unknown option.
void validate_hf_config_strict(const Json& cfg);

// Builds a validated BlockPlan from HuggingFace `config.json` (plus optional `generation_config.json`).
// `detected_model_pfx` (e.g. "model." or "language_model.model.") and `detected_lm_pfx` ("", "language_model.")
// may be supplied by the caller or left empty to default to standard HF naming ("model." / "").
BlockPlan build_block_plan_from_hf(const Json& cfg,
                                   const std::string& model_dir,
                                   const std::string& detected_model_pfx = "",
                                   const std::string& detected_lm_pfx = "",
                                   bool has_separate_lm_head = true);

// Builds a validated BlockPlan directly from parsed GGUF metadata + tensor table.
BlockPlan build_block_plan_from_gguf(const GgufFile& gguf);

// Validates structural constraints required by LinearExec / AttnExec / block_ops kernels.
void validate_block_plan(const BlockPlan& plan);

} // namespace mi::blocks
