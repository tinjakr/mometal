#pragma once

// Unified ModelRegistry: probes Safetensors or GGUF model sources and dispatches to
// specialized flagship engines (Qwen4, Inkling2) or the universal declarative BlockGraphModel
// (Qwen3.5/3.8, Qwen3.5-MoE, Llama, Mistral, Mixtral, Qwen2/3, Gemma2/3, Liquid LFM3).

#include "../core/metal_ctx.hpp"
#include "../core/model.hpp"
#include "../core/runtime.hpp"

#include <memory>

namespace mi {

class ModelRegistry {
public:
    // Loads any supported Safetensors or GGUF checkpoint according to `cfg`.
    static std::unique_ptr<Model> load(MetalContext& ctx, const ModelLoadConfig& cfg);
};

} // namespace mi
