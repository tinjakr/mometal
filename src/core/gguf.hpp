#pragma once

// Zero-dependency pure-C++20 GGUF v2/v3 parser, multi-shard resolver, GGML block dequantizer,
// row-streaming MLX Q4_g64 quantizer, and unwired mmap GGUF embedding table.
// Lives in mometal_host (zero ObjC++/Metal headers).

#include "weight_desc.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

enum class GgufValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12
};

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30
};

struct GgufValue {
    GgufValType type = GgufValType::UINT32;
    GgufValType elem_type = GgufValType::UINT32; // valid when type == ARRAY

    uint64_t u64 = 0u;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;

    // Flat typed storage for ARRAY values (avoids recursive heap blowup on 250k-entry vocab arrays).
    std::vector<std::string> arr_str;
    std::vector<int64_t>     arr_i64;
    std::vector<uint64_t>    arr_u64;
    std::vector<double>      arr_f64;

    bool is_int() const noexcept {
        return type == GgufValType::UINT8 || type == GgufValType::INT8 ||
               type == GgufValType::UINT16 || type == GgufValType::INT16 ||
               type == GgufValType::UINT32 || type == GgufValType::INT32 ||
               type == GgufValType::UINT64 || type == GgufValType::INT64;
    }
    bool is_float() const noexcept {
        return type == GgufValType::FLOAT32 || type == GgufValType::FLOAT64;
    }
    int64_t as_i64(int64_t def = 0) const noexcept {
        if (type == GgufValType::INT8 || type == GgufValType::INT16 ||
            type == GgufValType::INT32 || type == GgufValType::INT64) return i64;
        if (type == GgufValType::UINT8 || type == GgufValType::UINT16 ||
            type == GgufValType::UINT32 || type == GgufValType::UINT64) return static_cast<int64_t>(u64);
        return def;
    }
    uint64_t as_u64(uint64_t def = 0u) const noexcept {
        if (type == GgufValType::UINT8 || type == GgufValType::UINT16 ||
            type == GgufValType::UINT32 || type == GgufValType::UINT64) return u64;
        if (type == GgufValType::INT8 || type == GgufValType::INT16 ||
            type == GgufValType::INT32 || type == GgufValType::INT64) return static_cast<uint64_t>(i64);
        return def;
    }
    double as_f64(double def = 0.0) const noexcept {
        if (is_float()) return f64;
        if (is_int()) return static_cast<double>(as_i64());
        return def;
    }
    bool as_bool(bool def = false) const noexcept {
        if (type == GgufValType::BOOL) return b;
        if (is_int()) return as_i64() != 0;
        return def;
    }
    const std::string& as_string() const noexcept { return str; }
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> ne; // GGUF order: ne[0] = innermost (in_dim), ne[1] = out_dim
    GgmlType type = GgmlType::F32;
    size_t shard_idx = 0u;
    uint64_t rel_offset = 0u; // offset relative to shard's tensor_data_offset
    uint64_t abs_offset = 0u; // absolute byte offset inside shard file
    uint64_t nbytes = 0u;

    uint64_t numel() const noexcept;
    uint32_t in_dim() const noexcept {
        return (ne.empty() || ne[0] > static_cast<uint64_t>(UINT32_MAX)) ? 0u : static_cast<uint32_t>(ne[0]);
    }
    uint32_t out_dim() const noexcept {
        if (ne.empty()) return 0u;
        if (ne.size() == 1u) {
            return (ne[0] <= static_cast<uint64_t>(UINT32_MAX)) ? static_cast<uint32_t>(ne[0]) : 0u;
        }
        uint64_t rows = 1u;
        for (size_t i = 1u; i < ne.size(); ++i) {
            if (ne[i] == 0u || rows > static_cast<uint64_t>(UINT32_MAX) / ne[i]) return 0u;
            rows *= ne[i];
        }
        return static_cast<uint32_t>(rows);
    }
};

struct GgufShardMeta {
    std::string path;
    uint64_t file_size = 0u;
    int64_t  mtime_sec = 0;
    int64_t  mtime_nsec = 0;
    uint64_t ino = 0u;
    uint32_t version = 0u;
    uint64_t alignment = 32u;
    uint64_t tensor_data_offset = 0u;
};

// Parsed GGUF file (single file or multi-part sharded set). Keeps only metadata & tensor descriptors
// in memory; shard payloads are read/mmap'd lazily by callers (TileCache, GgufEmbedTable, BlockGraphModel).
class GgufFile {
public:
    GgufFile() = default;

    // Opens a single `.gguf` file (automatically discovering sibling `-00001-of-NNNNN.gguf` shards)
    // or a directory containing `.gguf` shard(s).
    void open(const std::string& path);

    bool valid() const noexcept { return !shards_.empty(); }
    const std::vector<GgufShardMeta>& shards() const noexcept { return shards_; }
    const std::unordered_map<std::string, GgufValue>& metadata() const noexcept { return kv_; }
    const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }

    bool has_kv(const std::string& key) const noexcept { return kv_.find(key) != kv_.end(); }
    const GgufValue* find_kv(const std::string& key) const noexcept {
        auto it = kv_.find(key);
        return (it != kv_.end()) ? &it->second : nullptr;
    }

    std::string get_string(const std::string& key, const std::string& def = "") const;
    int64_t     get_i64(const std::string& key, int64_t def = 0) const;
    double      get_f64(const std::string& key, double def = 0.0) const;

    std::string arch() const { return get_string("general.architecture", ""); }

    bool has_tensor(const std::string& name) const noexcept {
        return tensor_index_.find(name) != tensor_index_.end();
    }
    const GgufTensorInfo* find_tensor(const std::string& name) const noexcept {
        auto it = tensor_index_.find(name);
        return (it != tensor_index_.end()) ? &tensors_[it->second] : nullptr;
    }
    const GgufTensorInfo& get_tensor(const std::string& name) const;

    // Reads a small/1D tensor (e.g. norm weights, biases) directly via pread and dequantizes to FP32 or BF16.
    std::vector<float>    read_tensor_f32(const std::string& name) const;
    std::vector<uint16_t> read_tensor_bf16(const std::string& name) const;

private:
    std::vector<GgufShardMeta> shards_;
    std::unordered_map<std::string, GgufValue> kv_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

// CPU-only unwired mmap reader for GGUF `token_embd.weight` (zero GPU wiring; faults only requested rows).
class GgufEmbedTable {
public:
    GgufEmbedTable() = default;
    ~GgufEmbedTable();

    GgufEmbedTable(const GgufEmbedTable&) = delete;
    GgufEmbedTable& operator=(const GgufEmbedTable&) = delete;

    bool open(const GgufFile& gguf, const std::string& tensor_name = "token_embd.weight");
    void close();

    bool valid() const noexcept { return data_ptr_ != nullptr; }
    uint32_t out_dim() const noexcept { return out_dim_; }
    uint32_t in_dim() const noexcept { return in_dim_; }
    GgmlType type() const noexcept { return type_; }

    // Dequantizes M requested token rows into out_f32[M * in_dim]. Out-of-range ids read row 0.
    void gather_f32(const int* token_ids, int M, float* out_f32) const;

private:
    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0u;
    const uint8_t* data_ptr_ = nullptr;
    size_t row_bytes_ = 0u;
    uint32_t out_dim_ = 0u;
    uint32_t in_dim_ = 0u;
    GgmlType type_ = GgmlType::F32;
};

// Pure-C++20 GGML type traits and exact block dequantization / MLX Q4_g64 re-quantization helpers.
uint32_t ggml_block_size(GgmlType t) noexcept;
uint32_t ggml_type_size(GgmlType t) noexcept;
bool     ggml_type_supported_dequant(GgmlType t) noexcept;

float    fp16_bits_to_f32(uint16_t h) noexcept;
uint16_t f32_to_bf16_bits(float x) noexcept;
float    bf16_bits_to_f32(uint16_t b) noexcept;

// Dequantizes one row of length `K` (must be divisible by ggml_block_size(type)) from GGML bytes to FP32.
bool ggml_dequantize_row(GgmlType type, const uint8_t* src, uint32_t K, float* dst) noexcept;

// Quantizes one FP32 row of length `K` (multiple of 64) into MLX Q4_g64 affine format:
//   w_out: K/8 uint32 words (8 unsigned 4-bit nibbles per word, little-endian)
//   s_out: K/64 BF16 scales
//   b_out: K/64 BF16 biases  (dequant: val = scale * q + bias)
void quantize_row_f32_to_q4_g64(const float* src, uint32_t K,
                                uint32_t* w_out, uint16_t* s_out, uint16_t* b_out) noexcept;

// Resolves multi-shard GGUF file list from a single file path or directory.
std::vector<std::string> discover_gguf_shards(const std::string& path);

// Fast probe of any local model path (safetensors directory, .gguf file, or .gguf directory).
ModelSourceInfo probe_model_source(const std::string& path);

} // namespace mi
