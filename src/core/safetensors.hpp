#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "quant_spec.hpp"

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
#error "safetensors.hpp requires Objective-C++ (.mm); do not include from pure C++ (.cpp) to prevent ARC id ODR UB"
#endif

namespace mi {

enum class DType {
    F32,
    F16,
    BF16,
    U32,
    I32,
    U8,
    F8_E4M3,
    UNKNOWN
};

struct TensorView {
    id buffer = nil;      // id<MTLBuffer>: the mmap'd shard buffer, or an aligned copy
    size_t offset = 0;    // byte offset inside `buffer`
    size_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;

    bool valid() const { return buffer != nil; }
    int64_t numel() const {
        if (shape.empty()) return valid() ? 1 : 0;
        uint64_t n = 1;
        for (int64_t s : shape) {
            if (s < 0) return 0;
            uint64_t su = static_cast<uint64_t>(s);
            if (su != 0 && n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / su) return 0;
            n *= su;
        }
        return static_cast<int64_t>(n);
    }
};

// Owner of an mmap'd safetensors shard, held by shared_ptr. Every NoCopy MTLBuffer deallocator captures
// one, so munmap() runs only after Metal has released every buffer that points into the mapping.
struct MmapRegion {
    void* ptr = nullptr;
    size_t size = 0;

    MmapRegion() = default;
    MmapRegion(void* p, size_t s) : ptr(p), size(s) {}
    ~MmapRegion();

    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;
};

struct MappedSubRange {
    size_t offset = 0;
    size_t length = 0;
    id mtl_buffer = nil; // id<MTLBuffer>
};

struct MappedShard {
    std::string path;
    std::shared_ptr<MmapRegion> region;
    void* mmap_ptr = nullptr; // non-owning view of region->ptr
    size_t file_size = 0;
    size_t mapped_size = 0;
    id mtl_buffer = nil; // id<MTLBuffer> over the whole shard; nil when sub_ranges is used
    std::vector<MappedSubRange> sub_ranges; // page-aligned buffers, used when filtering or past maxBufferLength
};

class SafetensorsStore {
public:
    SafetensorsStore() = default;
    ~SafetensorsStore();

    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    // Loads a model directory: the shards in model.safetensors.index.json if present, else every *.safetensors
    // file without "mtp" in its name. Maps shards in parallel and skips tensors matching any skip_prefix.
    void load_dir(id device, const std::string& dir, const std::vector<std::string>& skip_prefixes = {},
                  bool prefetch_now = true, bool allow_unaligned_q4 = false,
                  bool allow_unaligned_bf16 = false);

    // Loads only tensors matching at least one include_prefix. Metal buffers cover only their pages.
    void load_dir_only(id device, const std::string& dir, const std::vector<std::string>& include_prefixes,
                       bool prefetch_now = true, bool allow_unaligned_q4 = false,
                       bool allow_unaligned_bf16 = false);

    // Loads a single .safetensors file (e.g. mtp.safetensors).
    void load_file(id device, const std::string& path,
                   bool prefetch_now = true, const std::vector<std::string>& skip_prefixes = {},
                   bool allow_unaligned_q4 = false, bool allow_unaligned_bf16 = false);

    bool has(const std::string& name) const;
    const TensorView& get(const std::string& name) const;

    // Strips a leading prefix (e.g. "language_model.") from every matching key in the tensor table.
    void strip_key_prefix(const std::string& prefix);

    // Allocates a shared untracked Metal buffer owned by this store, copies `nbytes` from `data`, and
    // inserts or replaces `name` in the tensor table (used for load-time layout normalization).
    TensorView add_owned_tensor(id device, const std::string& name, DType dtype,
                                const std::vector<int64_t>& shape, const void* data, size_t nbytes);

    size_t total_mapped_bytes() const { return total_mapped_bytes_; }
    size_t tensor_count() const { return tensors_.size(); }
    std::vector<id> mtl_buffers() const {
        std::vector<id> out;
        for (const auto& s : shards_) {
            if (s.mtl_buffer != nil) out.push_back(s.mtl_buffer);
            for (const auto& sr : s.sub_ranges)
                if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
        }
        for (id b : aligned_copies_)
            if (b != nil) out.push_back(b);
        return out;
    }

private:
    std::vector<MappedShard> shards_;
    std::vector<id> aligned_copies_; // packed copies of tensors whose file offset is misaligned, and of 0-byte tensors
    std::unordered_map<std::string, TensorView> tensors_;
    size_t total_mapped_bytes_ = 0;
};

// CPU-only, read-only mmap reader for Q4_g64 embedding tables (e.g. embed_tokens).
// It creates no MTLBuffer and requests no read-ahead, so rows that are never read are not faulted in or wired.
class CpuMmapQ4Weight {
public:
    CpuMmapQ4Weight() = default;
    ~CpuMmapQ4Weight();

    CpuMmapQ4Weight(const CpuMmapQ4Weight&) = delete;
    CpuMmapQ4Weight& operator=(const CpuMmapQ4Weight&) = delete;

    // Opens <prefix>.weight (plus optional .scales / .biases) from model_dir, located through index.json or a scan of *.safetensors.
    // Supports MLX affine quantization for bits in {3, 4, 5, 6, 8} and group_size in {32, 64, 128}, plus unquantized BF16/F16.
    bool open(const std::string& model_dir, const std::string& prefix,
              uint32_t expected_in_dim = 0u, const QuantConfigMap* qcfg = nullptr);
    void close();

    bool valid() const { return w_ptr_ != nullptr; }
    uint32_t out_dim() const { return out_dim_; }
    uint32_t in_dim() const { return in_dim_; }
    const QuantSpec& quant_spec() const { return qspec_; }

    // Dequantizes the M requested rows into out_f32[M * in_dim]. An out-of-range token id reads row 0.
    void gather_f32(const int* token_ids, int M, float* out_f32) const;

private:
    struct RawMap {
        std::string path;
        void* ptr = nullptr;
        size_t size = 0;
    };
    std::vector<RawMap> maps_;
    const uint8_t*  w_ptr_ = nullptr;
    const uint8_t*  s_ptr_ = nullptr;
    const uint8_t*  b_ptr_ = nullptr;
    DType w_dtype_ = DType::U32;
    DType s_dtype_ = DType::BF16;
    DType b_dtype_ = DType::BF16;
    uint32_t out_dim_ = 0;
    uint32_t in_dim_ = 0;
    uint32_t groups_per_row_ = 0;
    QuantSpec qspec_ = QuantSpec::q4_g64();
};

DType parse_dtype(const std::string& s);
size_t dtype_size(DType d);
std::string read_file_to_string(const std::string& path);

} // namespace mi
