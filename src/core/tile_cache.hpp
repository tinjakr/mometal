// Disk-backed MAP_SHARED lane-interleaved Q4_g64 weight cache (Tile288 / Tile576 / Tile272 / Tile544).
// Repacks raw safetensors Q4_g64 weights once into canonical Apple-GPU simdgroup MMA lane order
// with 16-byte alignment per tile, then mmaps the cache via NoCopy MTLBuffers so raw safetensors
// pages never need to be faulted into RAM during inference. Eligible bit-exact tensors (where
// every group satisfies B = BF16(-k * S) +/- 1 ULP and exp_span(|S|) <= 8) transparently upgrade
// to 100.000% bit-exact Tile272 / Tile544 (4.250 bpw, -5.56% DRAM).
#pragma once

#include "gguf.hpp"
#include "linear_roles.hpp"
#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

struct TileMeta {
    TileKind kind = TileKind::TILE288;
    uint16_t exp_base0 = 0; // BF16 exponent base for TILE272 / TILE544 matrix 0
    uint16_t exp_base1 = 0; // BF16 exponent base for TILE544 matrix 1
};

struct TileSpec {
    std::string key;         // lookup key (e.g. "L0.mlp.gu", "L0.mlp.down", "L0.gdn.qkv")
    std::string src_prefix0; // safetensors prefix without ".weight/.scales/.biases"
    std::string src_prefix1; // second safetensors prefix for TILE576/TILE544; empty for TILE288/TILE272
    uint32_t N = 0;          // out_dim (multiple of 32 for TILE576/544; padded to 32-row slabs for TILE288/272)
    uint32_t K = 0;          // in_dim  (multiple of 64)
    TileKind kind = TileKind::TILE288;
    // Optional G64 group permutation (empty = identity, bit-exact main cache key):
    //   - For TILE576/TILE544: permutes output rows in 64-row groups (size == N / 64).
    //   - For TILE288/TILE272: permutes input columns in 64-col groups (size == K / 64).
    std::vector<uint32_t> group_perm = {};
};

class TileQ4Cache {
public:
    TileQ4Cache() = default;
    ~TileQ4Cache();

    TileQ4Cache(const TileQ4Cache&) = delete;
    TileQ4Cache& operator=(const TileQ4Cache&) = delete;

    // Opens a validated disk cache for (model_dir, specs), building it atomically on first use.
    // Supports both MLX Q4_g64 (.weight/.scales/.biases) and dense BF16/F16/F32 safetensors (.weight).
    // When `allow_packed_sb` is true, eligible LinearExec tensors transparently upgrade to bit-exact
    // TILE272 / TILE544 (verified 100.000% bit-exact per group; falls back to TILE288 / TILE576 otherwise).
    // Returns false (non-fatal) if disabled via MOMETAL_NO_TILE_CACHE=1, incompatible dtypes/group_size,
    // insufficient disk space, or unwritable cache directory; callers fall back to raw safetensors.
    bool open_or_build(id device, const std::string& model_dir, const std::vector<TileSpec>& specs,
                       bool prefetch_now = true, bool allow_lossy_q4 = false,
                       bool allow_packed_sb = true);

    // Opens or builds a validated disk TileQ4 cache directly from a GGUF file/sharded set.
    // In `specs`, `src_prefix0` / `src_prefix1` are exact GGUF tensor names (e.g. "blk.0.attn_q.weight").
    bool open_or_build_from_gguf(id device, const GgufFile& gguf, const std::vector<TileSpec>& specs,
                                 bool prefetch_now = true, bool allow_lossy_q4 = false);

    void release();

    bool ready() const noexcept { return ready_; }
    bool has(const std::string& key) const noexcept { return views_.find(key) != views_.end(); }
    TensorView get(const std::string& key) const;
    TileMeta meta(const std::string& key) const;
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    const std::string& cache_path() const noexcept { return cache_path_; }
    std::vector<id> mtl_buffers() const;

    // Thread-safe lookup of TileMeta for a TensorView owned by any live TileQ4Cache.
    static bool lookup_view_meta(const TensorView& tv, TileMeta& out) noexcept;

    // Pure-integer bit-exact packed-(scale, bias) codec matching shaders/tfc/tfc_linear.metal & tfc_head.metal.
    static void unpack_psb_bits(uint16_t p, uint32_t exp_base,
                                uint16_t& out_s_bf16, uint16_t& out_b_bf16) noexcept;
    static bool encode_psb_bits(uint16_t s_bf16, uint16_t b_bf16, uint32_t exp_base,
                                uint16_t& out_p, bool& out_flip) noexcept;
    static bool check_tile272_eligible(const uint8_t* s_bytes, const uint8_t* b_bytes,
                                       uint32_t N, uint32_t K, uint16_t& out_exp_base) noexcept;

    // Pure CPU repack helpers exposed for unit testing parity against raw MLX Q4_g64 and GGML weights.
    static void repack_tile288(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                               uint32_t N, uint32_t K, uint8_t* dst,
                               const uint32_t* col_group_perm = nullptr);
    static void repack_tile576(const uint8_t* w0_bytes, const uint8_t* s0_bytes, const uint8_t* b0_bytes,
                               const uint8_t* w1_bytes, const uint8_t* s1_bytes, const uint8_t* b1_bytes,
                               uint32_t N, uint32_t K, uint8_t* dst,
                               const uint32_t* row_group_perm = nullptr);
    static bool repack_tile272(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                               uint32_t N, uint32_t K, uint16_t exp_base, uint8_t* dst,
                               const uint32_t* col_group_perm = nullptr);
    static bool repack_tile544(const uint8_t* w0_bytes, const uint8_t* s0_bytes, const uint8_t* b0_bytes,
                               uint16_t exp_base0,
                               const uint8_t* w1_bytes, const uint8_t* s1_bytes, const uint8_t* b1_bytes,
                               uint16_t exp_base1,
                               uint32_t N, uint32_t K, uint8_t* dst,
                               const uint32_t* row_group_perm = nullptr);
    static bool repack_ggml_to_tile288(GgmlType type, const uint8_t* src,
                                       uint32_t N, uint32_t K, uint8_t* dst);
    static bool repack_ggml_to_tile576(GgmlType type0, const uint8_t* src0,
                                       GgmlType type1, const uint8_t* src1,
                                       uint32_t N, uint32_t K, uint8_t* dst);

    static size_t tile_nbytes(uint32_t N, uint32_t K, TileKind kind) noexcept {
        return tile_kind_nbytes(N, K, kind);
    }

    // Fast lightweight prefix detection (reads index.json or first shard header only; no mmap of weights).
    static std::string detect_key_prefix(const std::string& model_dir, const std::string& suffix,
                                         const std::vector<std::string>& candidates);

private:
    struct RegisteredKey {
        uintptr_t buf = 0;
        size_t offset = 0;
    };

    bool ready_ = false;
    std::string cache_path_;
    std::shared_ptr<MmapRegion> region_;
    size_t file_size_ = 0;
    size_t mapped_bytes_ = 0;
    std::vector<MappedSubRange> sub_ranges_;
    std::unordered_map<std::string, TensorView> views_;
    std::unordered_map<std::string, TileMeta> metas_;
    std::vector<RegisteredKey> registered_keys_;
};

} // namespace mi
