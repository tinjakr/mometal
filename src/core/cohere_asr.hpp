#pragma once

// Internal ObjC++/Metal factory for CohereAsrV2 STT engine (do not include from pure C++ host dirs).
#include "metal_ctx.hpp"
#include "stt.hpp"

#include <memory>
#include <string>

namespace mi {

std::unique_ptr<SttEngine> load_cohere_asr_v2(MetalContext& ctx, const std::string& model_dir);

} // namespace mi
