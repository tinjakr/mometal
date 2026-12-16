#pragma once

// Zero-copy mmap Metal weight store for GGUF v2/v3 shards.
// Maps each GGUF shard directly into page-aligned NoCopy MTLBuffers (0 extra weight copies, 0 disk cache),
// returning TensorViews + native GgmlType descriptors for zero-lossy-requant execution in BlockGraphModel.

#include "gguf.hpp"
#include "quant_kind.hpp"
#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

inline constexpr std::optional<QuantKind> quant_kind_from_ggml(GgmlType t) noexcept {
    return quant_kind_from_ggml_id(static_cast<uint32_t>(t));
}

struct GgufTensorMetalView {
    TensorView view;
    GgmlType   ggml_type           = GgmlType::F32;
    uint32_t   out_dim             = 0u; // rows per matrix (for 3D [K, N, E], N)
    uint32_t   in_dim              = 0u; // innermost dim K
    uint32_t   row_bytes           = 0u;
    uint32_t   num_experts         = 1u; // E for 3D [K, N, E] expert tensors, 1 otherwise
    size_t     expert_stride_bytes = 0u; // byte stride between consecutive experts (out_dim * row_bytes)

    bool valid() const noexcept { return view.valid() && out_dim > 0u && in_dim > 0u; }
};

class GgufMetalStore {
public:
    GgufMetalStore() = default;
    ~GgufMetalStore();

    GgufMetalStore(const GgufMetalStore&) = delete;
    GgufMetalStore& operator=(const GgufMetalStore&) = delete;

    // Maps every shard in `gguf` via mmap(MAP_SHARED) + newBufferWithBytesNoCopy.
    // Tensors whose exact names are in `skip_tensors` are omitted from GPU sub-range mappings when sub-ranging.
    void load(id device, const GgufFile& gguf,
              const std::vector<std::string>& skip_tensors = {},
              bool prefetch_now = true);

    void clear();

    bool valid() const noexcept { return !shards_.empty(); }
    bool has(const std::string& name) const noexcept;
    const GgufTensorMetalView& get(const std::string& name) const;

    size_t total_mapped_bytes() const noexcept { return total_mapped_bytes_; }
    size_t tensor_count() const noexcept { return tensors_.size(); }

    std::vector<id> mtl_buffers() const {
        std::vector<id> out;
        for (const auto& s : shards_) {
            if (s.mtl_buffer != nil) out.push_back(s.mtl_buffer);
            for (const auto& sr : s.sub_ranges) {
                if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
            }
        }
        return out;
    }

private:
    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, GgufTensorMetalView> tensors_;
    size_t total_mapped_bytes_ = 0u;
};

} // namespace mi
