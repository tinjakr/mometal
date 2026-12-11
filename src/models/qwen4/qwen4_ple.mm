// Qwen4 n-gram per-layer embedding (layers.py PLELayer and NGramEmbedding). See qwen4_parts.hpp for the contract and
// kgen_ple.hpp for the kernels and the hash.
//
// prepare() runs on the CPU: it hashes the n-grams of the next M tokens (PleHash, bit-exact with the reference's int64
// arithmetic), reads their rows from the 16 Q4 tables through CpuMmapQ4Weight (CPU mmap, never a Metal buffer, so the
// ~11.5 GB of tables are never wired), dequantizes them and writes them as FP16 into one of two shared staging buffers.
// encode() records: key = key_proj(emb) and value = value_proj(emb) (FP32 out), the gate kernel (three RMSNorms and the
// sigmoid gate per stream; the conv input overwrites key), and the conv kernel (dilated depthwise conv over the conv
// state and the M new rows, h += gated + silu(conv), and the new conv state into the other of two state buffers).
//
// On a cold page cache each row costs three page faults (weight, scales, biases). When a gather task sees its first
// hard fault it asks the kernel to read the pages of its remaining rows (madvise MADV_WILLNEED on a second read-only
// CPU mapping of the shard files, TableReadahead), so those reads are in flight at once; after a prepare that met a
// cold row, the next one advises all its rows before reading. MOMETAL_PLE_NO_READAHEAD turns this off.
#include "qwen4_parts.hpp"

#include "embedded_metallib.hpp"
#include "json.hpp"
#include "qwen4_ple_hash.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4m {

namespace {

constexpr uint32_t PLE_GATE_TG = 256u;
constexpr uint32_t PLE_CONV_TG = 256u;
enum PleRole : int {
    PL_KEY1 = 0, PL_KEY2, PL_KEY3, PL_KEY4, PL_KEY8, PL_KEYT,
    PL_VAL1, PL_VAL2, PL_VAL3, PL_VAL4, PL_VAL8, PL_VALT,
    PL_GATE, PL_CONV, PL_COUNT
};

struct QmmParamsHost { uint32_t M, N, K, add_residual; };
struct PleRtHost { uint32_t M; float eps; uint32_t state_valid; uint32_t pad; };

id<MTLComputePipelineState> ple_tfc_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
    const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
    uint32_t imm_mask = 0u) {
    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_ple", lib, name, u32_consts, bool_consts,
        mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
}

// A small float tensor (BF16, F16 or F32) read through its host pointer as n floats.
std::vector<float> read_f32(const mi::TensorView& t, size_t n, const std::string& what) {
    if (!t.host_ptr) throw std::runtime_error("Ple: " + what + " has no host pointer");
    if (static_cast<size_t>(t.numel()) != n) throw std::runtime_error("Ple: " + what + " has " + std::to_string(t.numel()) +
                                                                      " elements, expected " + std::to_string(n));
    std::vector<float> out(n);
    const uint8_t* p = t.host_ptr;
    for (size_t i = 0; i < n; ++i) {
        if (t.dtype == mi::DType::BF16) {
            uint16_t b;
            std::memcpy(&b, p + 2 * i, 2);
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            std::memcpy(&out[i], &u, 4);
        } else if (t.dtype == mi::DType::F16) {
            __fp16 h;
            std::memcpy(&h, p + 2 * i, 2);
            out[i] = static_cast<float>(h);
        } else if (t.dtype == mi::DType::F32) {
            std::memcpy(&out[i], p + 4 * i, 4);
        } else {
            throw std::runtime_error("Ple: " + what + ": expected a BF16, F16 or F32 tensor");
        }
    }
    return out;
}

// Read-only CPU mappings of the shards that hold the n-gram tables, used only to issue madvise(MADV_WILLNEED) for the
// pages of the rows a gather is about to read. No Metal buffer, no wiring: the pages land in the page cache, where
// CpuMmapQ4Weight's own mapping finds them. Any failure to locate a table leaves it disabled (the gather still works).
class TableReadahead {
public:
    TableReadahead() = default;
    TableReadahead(const TableReadahead&) = delete;
    TableReadahead& operator=(const TableReadahead&) = delete;
    ~TableReadahead() { close(); }

    bool open(const std::string& model_dir, const std::string& table_prefix, uint32_t heads, uint32_t row_dim) {
        close();
        try {
            page_ = static_cast<size_t>(getpagesize());
            std::ifstream f(model_dir + "/model.safetensors.index.json", std::ios::binary);
            if (!f) return false;
            std::stringstream ss;
            ss << f.rdbuf();
            const mi::Json idx = mi::JsonParser(ss.str()).parse();
            struct MappedFile { const uint8_t* data = nullptr; size_t data_bytes = 0; mi::Json hdr; };
            std::map<std::string, MappedFile> files;   // path -> (data start, data size, header)
            const char* sfx[3] = {".weight", ".scales", ".biases"};
            for (uint32_t h = 0; h < heads; ++h) {
                std::array<Part, 3> parts{};
                for (int k = 0; k < 3; ++k) {
                    const std::string key = table_prefix + std::to_string(h) + sfx[k];
                    const std::string& fname = idx["weight_map"][key].as_string();
                    if (fname.empty() || fname.find('/') != std::string::npos || fname.find("..") != std::string::npos) { close(); return false; }
                    const std::string path = model_dir + "/" + fname;
                    auto it = files.find(path);
                    if (it == files.end()) {
                        const int fd = ::open(path.c_str(), O_RDONLY);
                        if (fd < 0) { close(); return false; }
                        struct stat st{};
                        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) { ::close(fd); close(); return false; }
                        const size_t fsz = static_cast<size_t>(st.st_size);
                        void* p = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
                        ::close(fd);
                        if (p == MAP_FAILED) { close(); return false; }
                        struct UnmapGuard { void* ptr; size_t sz; ~UnmapGuard() { if (ptr) munmap(ptr, sz); } } ug{p, fsz};
                        madvise(p, fsz, MADV_RANDOM);
                        maps_.emplace_back(p, fsz);
                        ug.ptr = nullptr;
                        uint64_t hlen = 0;
                        std::memcpy(&hlen, p, 8);
                        if (hlen > static_cast<uint64_t>(fsz) - 8) { close(); return false; }
                        const uint8_t* data = static_cast<const uint8_t*>(p) + 8 + hlen;
                        const size_t data_bytes = fsz - 8u - static_cast<size_t>(hlen);
                        it = files.emplace(path, MappedFile{data, data_bytes,
                                                            mi::JsonParser(std::string_view(static_cast<const char*>(p) + 8, hlen)).parse()}).first;
                    }
                    const mi::Json& t = it->second.hdr[key];
                    const int64_t a = t["data_offsets"][0].as_int(-1), b = t["data_offsets"][1].as_int(-1);
                    const auto& sh_arr = t["shape"].as_array();
                    const mi::DType tdt = mi::parse_dtype(t["dtype"].as_string());
                    const size_t rb = (sh_arr.size() == 2 && sh_arr[1].as_int(0) > 0)
                        ? (static_cast<size_t>(sh_arr[1].as_int()) * mi::dtype_size(tdt))
                        : ((k == 0) ? row_dim / 2 : (row_dim / 64) * 2);
                    if (a < 0 || b < a || static_cast<uint64_t>(b) > it->second.data_bytes) { close(); return false; }
                    parts[k] = Part{it->second.data + a, rb, static_cast<size_t>(b - a)};
                }
                heads_.push_back(parts);
            }
        } catch (...) {
            close();
            return false;
        }
        return true;
    }

    void close() {
        for (auto& [p, n] : maps_) munmap(p, n);
        maps_.clear();
        heads_.clear();
    }

    bool ok() const { return !heads_.empty(); }

    // Starts the reads of the pages the n rows of head h touch.
    void advise(uint32_t h, const int* rows, uint32_t n) const {
        for (const Part& p : heads_[h])
            for (uint32_t i = 0; i < n; ++i) {
                const size_t off = static_cast<size_t>(rows[i]) * p.row_bytes;
                if (off + p.row_bytes > p.bytes) continue;
                const uintptr_t a = reinterpret_cast<uintptr_t>(p.base + off), lo = a & ~(page_ - 1);
                madvise(reinterpret_cast<void*>(lo), a + p.row_bytes - lo, MADV_WILLNEED);
            }
    }

private:
    struct Part { const uint8_t* base = nullptr; size_t row_bytes = 0, bytes = 0; };
    std::vector<std::array<Part, 3>> heads_;   // weight, scales, biases
    std::vector<std::pair<void*, size_t>> maps_;
    size_t page_ = 16384;
};

// Shared-mmap CPU reader for sharded Q4_g64 PLE tables (mlx-vlm layout: ...ngram_embedding.shards.0..S-1).
// Maps each underlying safetensors file once (no Metal buffers, no kernel read-ahead) and supports MADV_WILLNEED advice.
class ShardedMmapQ4Table {
public:
    ShardedMmapQ4Table() = default;
    ShardedMmapQ4Table(const ShardedMmapQ4Table&) = delete;
    ShardedMmapQ4Table& operator=(const ShardedMmapQ4Table&) = delete;
    ~ShardedMmapQ4Table() { close(); }

    static float read_scalar(const uint8_t* ptr, mi::DType dt, size_t idx) {
        if (dt == mi::DType::BF16) {
            uint16_t b = 0;
            std::memcpy(&b, ptr + idx * 2u, 2);
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            return v;
        }
        if (dt == mi::DType::F16) {
            __fp16 h = 0;
            std::memcpy(&h, ptr + idx * 2u, 2);
            return static_cast<float>(h);
        }
        float v = 0.0f;
        std::memcpy(&v, ptr + idx * 4u, 4);
        return v;
    }

    bool open(const std::string& model_dir, const std::string& shard_prefix, const std::vector<uint64_t>& head_offsets,
              const std::vector<uint64_t>& head_sizes, uint32_t row_dim, const mi::QuantConfigMap* qcfg = nullptr) {
        close();
        try {
            page_ = static_cast<size_t>(getpagesize());
            std::ifstream f(model_dir + "/model.safetensors.index.json", std::ios::binary);
            if (!f) return false;
            std::stringstream ss;
            ss << f.rdbuf();
            const mi::Json idx = mi::JsonParser(ss.str()).parse();
            if (!idx.is_object() || !idx.contains("weight_map") || !idx["weight_map"].is_object()) return false;
            const auto& wm = idx["weight_map"].as_object();
            if (wm.find(shard_prefix + "0.weight") == wm.end()) return false;

            mi::QuantConfigMap local_qcfg;
            const mi::QuantConfigMap* active_qcfg = qcfg;
            if (active_qcfg == nullptr) {
                try {
                    local_qcfg = mi::QuantConfigMap::from_config_file(model_dir + "/config.json");
                } catch (...) {
                    local_qcfg = mi::QuantConfigMap{};
                }
                active_qcfg = &local_qcfg;
            }

            struct MappedFile { const uint8_t* data = nullptr; size_t data_bytes = 0; mi::Json hdr; };
            std::map<std::string, MappedFile> files;
            auto load_file = [&](const std::string& rel) -> MappedFile* {
                if (rel.empty() || rel.find('/') != std::string::npos || rel.find("..") != std::string::npos) return nullptr;
                const std::string path = model_dir + "/" + rel;
                auto it = files.find(path);
                if (it != files.end()) return &it->second;
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0) return nullptr;
                struct stat st{};
                if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) { ::close(fd); return nullptr; }
#ifdef F_RDAHEAD
                (void)fcntl(fd, F_RDAHEAD, 0);
#endif
                const size_t fsz = static_cast<size_t>(st.st_size);
                void* p = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
                if (p == MAP_FAILED) p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
                ::close(fd);
                if (p == MAP_FAILED) return nullptr;
                struct UnmapGuard { void* ptr; size_t sz; ~UnmapGuard() { if (ptr) munmap(ptr, sz); } } ug{p, fsz};
                madvise(p, fsz, MADV_RANDOM);
                maps_.emplace_back(p, fsz);
                ug.ptr = nullptr;
                uint64_t hlen = 0;
                std::memcpy(&hlen, p, 8);
                if (hlen == 0 || hlen > static_cast<uint64_t>(fsz) - 8) return nullptr;
                const uint8_t* data = static_cast<const uint8_t*>(p) + 8 + hlen;
                const size_t data_bytes = fsz - 8u - static_cast<size_t>(hlen);
                mi::Json hdr = mi::JsonParser(std::string_view(static_cast<const char*>(p) + 8, static_cast<size_t>(hlen))).parse();
                if (!hdr.is_object()) return nullptr;
                return &files.emplace(path, MappedFile{data, data_bytes, std::move(hdr)}).first->second;
            };

            auto parse_tensor = [&](const std::string& key, const uint8_t*& ptr, size_t& nbytes, mi::DType& dt,
                                    std::vector<int64_t>& shape) -> bool {
                auto it = wm.find(key);
                if (it == wm.end() || !it->second.is_string()) return false;
                auto* mf = load_file(it->second.as_string());
                if (!mf || !mf->hdr.contains(key)) return false;
                const mi::Json& t = mf->hdr[key];
                dt = mi::parse_dtype(t["dtype"].as_string());
                const int64_t a = t["data_offsets"][0].as_int(-1), b = t["data_offsets"][1].as_int(-1);
                if (a < 0 || b < a || static_cast<uint64_t>(b) > mf->data_bytes) return false;
                shape.clear();
                for (const mi::Json& d : t["shape"].as_array()) shape.push_back(d.as_int(-1));
                ptr = mf->data + static_cast<size_t>(a);
                nbytes = static_cast<size_t>(b - a);
                return true;
            };

            // Optional scalar weight_scale next to shards (e.g. ...ngram_embedding.weight_scale in oQ4e/oQ3e).
            weight_scale_ = 1.0f;
            if (shard_prefix.size() > 7u && shard_prefix.compare(shard_prefix.size() - 7u, 7u, "shards.") == 0) {
                const std::string ws_key = shard_prefix.substr(0, shard_prefix.size() - 7u) + "weight_scale";
                const uint8_t* ws_ptr = nullptr;
                size_t ws_nbytes = 0;
                mi::DType ws_dt = mi::DType::UNKNOWN;
                std::vector<int64_t> ws_sh;
                if (parse_tensor(ws_key, ws_ptr, ws_nbytes, ws_dt, ws_sh) &&
                    (ws_dt == mi::DType::BF16 || ws_dt == mi::DType::F16 || ws_dt == mi::DType::F32) &&
                    ws_nbytes >= mi::dtype_size(ws_dt)) {
                    weight_scale_ = read_scalar(ws_ptr, ws_dt, 0u);
                }
            }

            auto is_float_dt = [](mi::DType d) { return d == mi::DType::BF16 || d == mi::DType::F16 || d == mi::DType::F32; };
            auto dt_bytes = [](mi::DType d) -> size_t { return d == mi::DType::F32 ? 4u : 2u; };
            uint64_t total_rows = 0;
            bool uniform = true;
            uint64_t first_rows = 0;
            for (size_t s = 0;; ++s) {
                const std::string base = shard_prefix + std::to_string(s);
                if (wm.find(base + ".weight") == wm.end()) break;
                Shard sh{};
                std::vector<int64_t> wsh, ssh, bsh;
                mi::DType wdt = mi::DType::UNKNOWN;
                if (!parse_tensor(base + ".weight", sh.w_ptr, sh.w_bytes, wdt, wsh) || wdt != mi::DType::U32 || wsh.size() != 2 ||
                    !parse_tensor(base + ".scales", sh.s_ptr, sh.s_bytes, sh.s_dtype, ssh) || ssh.size() != 2 ||
                    !parse_tensor(base + ".biases", sh.b_ptr, sh.b_bytes, sh.b_dtype, bsh) || bsh != ssh ||
                    !is_float_dt(sh.s_dtype) || !is_float_dt(sh.b_dtype) || wsh[0] <= 0 || ssh[0] != wsh[0] ||
                    wsh[1] <= 0 || ssh[1] <= 0) {
                    close();
                    return false;
                }
                const mi::QuantSpec sh_spec = active_qcfg->resolve_quantized(base, wsh[1], ssh[1], row_dim);
                const uint64_t w_need = static_cast<uint64_t>(wsh[0]) * static_cast<uint64_t>(wsh[1]) * 4ull;
                const uint64_t s_need = static_cast<uint64_t>(ssh[0]) * static_cast<uint64_t>(ssh[1]) * dt_bytes(sh.s_dtype);
                const uint64_t b_need = static_cast<uint64_t>(bsh[0]) * static_cast<uint64_t>(bsh[1]) * dt_bytes(sh.b_dtype);
                if (sh.w_bytes != w_need || sh.s_bytes != s_need || sh.b_bytes != b_need) {
                    close();
                    return false;
                }
                if (s == 0) {
                    in_dim_ = row_dim;
                    groups_per_row_ = static_cast<uint32_t>(ssh[1]);
                    spec_ = sh_spec;
                    if ((in_dim_ % groups_per_row_) != 0 || ((in_dim_ / groups_per_row_) & 7u) != 0u) { close(); return false; }
                    first_rows = static_cast<uint64_t>(wsh[0]);
                } else {
                    if (sh_spec != spec_ || static_cast<uint32_t>(ssh[1]) != groups_per_row_) { close(); return false; }
                    if (static_cast<uint64_t>(wsh[0]) != first_rows) uniform = false;
                }
                sh.rows = static_cast<uint64_t>(wsh[0]);
                shard_offsets_.push_back(total_rows);
                total_rows += sh.rows;
                shards_.push_back(sh);
            }
            if (shards_.empty()) { close(); return false; }
            for (size_t h = 0; h < head_offsets.size(); ++h) {
                if (head_offsets[h] + head_sizes[h] > total_rows) { close(); return false; }
            }
            head_offsets_ = head_offsets;
            head_sizes_ = head_sizes;
            uniform_rows_ = uniform ? first_rows : 0ull;
            total_rows_ = total_rows;
            return true;
        } catch (...) {
            close();
            return false;
        }
    }

    void close() {
        for (auto& [p, n] : maps_) munmap(p, n);
        maps_.clear();
        shards_.clear();
        shard_offsets_.clear();
        head_offsets_.clear();
        head_sizes_.clear();
        in_dim_ = 0;
        groups_per_row_ = 0;
        uniform_rows_ = 0;
        total_rows_ = 0;
        spec_ = mi::QuantSpec::q4_g64();
        weight_scale_ = 1.0f;
    }

    bool ok() const { return !shards_.empty(); }
    const mi::QuantSpec& quant_spec() const { return spec_; }

    void locate(uint32_t h, int r, size_t& si, uint64_t& lr) const {
        const uint64_t rr = (r >= 0 && static_cast<uint64_t>(r) < head_sizes_[h]) ? static_cast<uint64_t>(r) : 0ull;
        const uint64_t g = head_offsets_[h] + rr;
        if (uniform_rows_ > 0) {
            si = static_cast<size_t>(g / uniform_rows_);
            lr = g - static_cast<uint64_t>(si) * uniform_rows_;
        } else {
            auto it = std::upper_bound(shard_offsets_.begin(), shard_offsets_.end(), g);
            si = static_cast<size_t>((it - shard_offsets_.begin()) - 1);
            lr = g - shard_offsets_[si];
        }
    }

    void gather_row_f32(uint32_t h, int r, float* dst) const {
        size_t si = 0;
        uint64_t lr = 0;
        locate(h, r, si, lr);
        const Shard& sh = shards_[si];
        const uint32_t gsize = in_dim_ / groups_per_row_;
        const size_t row_bytes = spec_.row_bytes(in_dim_);
        const uint8_t* wr = sh.w_ptr + static_cast<size_t>(lr) * row_bytes;
        const float wscale = weight_scale_;
        if (spec_.bits == 4u) {
            const uint32_t words_per_g = gsize >> 3;
            for (uint32_t g = 0; g < groups_per_row_; ++g) {
                const size_t sidx = static_cast<size_t>(lr) * groups_per_row_ + g;
                const float sc = read_scalar(sh.s_ptr, sh.s_dtype, sidx) * wscale;
                const float bi = read_scalar(sh.b_ptr, sh.b_dtype, sidx) * wscale;
                const uint8_t* wg = wr + static_cast<size_t>(g) * words_per_g * 4u;
                float* dg = dst + static_cast<size_t>(g) * gsize;
#if defined(__aarch64__) || defined(__ARM_NEON)
                const float32x4_t vsc = vdupq_n_f32(sc);
                const float32x4_t vbi = vdupq_n_f32(bi);
                const uint8x8_t vmask = vdup_n_u8(0x0Fu);
                uint32_t wi = 0;
                for (; wi + 2u <= words_per_g; wi += 2u) {
                    uint8x8_t raw = vld1_u8(wg + static_cast<size_t>(wi) * 4u);
                    uint8x8_t lo = vand_u8(raw, vmask);
                    uint8x8_t hi = vshr_n_u8(raw, 4);
                    uint16x8_t u16_0 = vmovl_u8(vzip1_u8(lo, hi));
                    uint16x8_t u16_1 = vmovl_u8(vzip2_u8(lo, hi));
                    float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0)));
                    float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(u16_0));
                    float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1)));
                    float32x4_t f3 = vcvtq_f32_u32(vmovl_high_u16(u16_1));
                    vst1q_f32(dg + wi * 8u + 0u,  vfmaq_f32(vbi, f0, vsc));
                    vst1q_f32(dg + wi * 8u + 4u,  vfmaq_f32(vbi, f1, vsc));
                    vst1q_f32(dg + wi * 8u + 8u,  vfmaq_f32(vbi, f2, vsc));
                    vst1q_f32(dg + wi * 8u + 12u, vfmaq_f32(vbi, f3, vsc));
                }
                if (wi < words_per_g) {
                    uint8_t tail[8] = {};
                    std::memcpy(tail, wg + static_cast<size_t>(wi) * 4u, 4);
                    uint8x8_t raw = vld1_u8(tail);
                    uint8x8_t lo = vand_u8(raw, vmask);
                    uint8x8_t hi = vshr_n_u8(raw, 4);
                    uint16x8_t u16_0 = vmovl_u8(vzip1_u8(lo, hi));
                    float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0)));
                    float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(u16_0));
                    vst1q_f32(dg + wi * 8u + 0u, vfmaq_f32(vbi, f0, vsc));
                    vst1q_f32(dg + wi * 8u + 4u, vfmaq_f32(vbi, f1, vsc));
                }
#else
                for (uint32_t wi = 0; wi < words_per_g; ++wi) {
                    uint32_t word = 0;
                    std::memcpy(&word, wg + static_cast<size_t>(wi) * 4u, 4);
                    for (uint32_t b = 0; b < 8u; ++b) dg[wi * 8u + b] = static_cast<float>((word >> (4u * b)) & 0xFu) * sc + bi;
                }
#endif
            }
            return;
        }
        const size_t group_w_bytes = (static_cast<size_t>(gsize) * spec_.bits) >> 3u;
        uint8_t codes_buf[128];
        for (uint32_t g = 0; g < groups_per_row_; ++g) {
            const size_t sidx = static_cast<size_t>(lr) * groups_per_row_ + g;
            const float sc = read_scalar(sh.s_ptr, sh.s_dtype, sidx) * wscale;
            const float bi = read_scalar(sh.b_ptr, sh.b_dtype, sidx) * wscale;
            mi::unpack_mlx_affine_codes_u8(wr + static_cast<size_t>(g) * group_w_bytes, gsize, spec_.bits, codes_buf);
            float* dg = dst + static_cast<size_t>(g) * gsize;
            for (uint32_t i = 0; i < gsize; ++i) dg[i] = static_cast<float>(codes_buf[i]) * sc + bi;
        }
    }

    void advise(uint32_t h, const int* rows, uint32_t n) const {
        const size_t w_rb = spec_.row_bytes(in_dim_);
        for (uint32_t i = 0; i < n; ++i) {
            size_t si = 0;
            uint64_t lr = 0;
            locate(h, rows[i], si, lr);
            const Shard& sh = shards_[si];
            const size_t s_rb = static_cast<size_t>(groups_per_row_) * mi::dtype_size(sh.s_dtype);
            const size_t b_rb = static_cast<size_t>(groups_per_row_) * mi::dtype_size(sh.b_dtype);
            auto adv = [&](const uint8_t* base, size_t bytes, size_t rb) {
                const size_t off = static_cast<size_t>(lr) * rb;
                if (off + rb > bytes) return;
                const uintptr_t a = reinterpret_cast<uintptr_t>(base + off), lo = a & ~(page_ - 1);
                madvise(reinterpret_cast<void*>(lo), a + rb - lo, MADV_WILLNEED);
            };
            adv(sh.w_ptr, sh.w_bytes, w_rb);
            adv(sh.s_ptr, sh.s_bytes, s_rb);
            adv(sh.b_ptr, sh.b_bytes, b_rb);
        }
    }

private:
    struct Shard {
        const uint8_t* w_ptr = nullptr;
        const uint8_t* s_ptr = nullptr;
        const uint8_t* b_ptr = nullptr;
        size_t w_bytes = 0, s_bytes = 0, b_bytes = 0;
        uint64_t rows = 0;
        mi::DType s_dtype = mi::DType::BF16;
        mi::DType b_dtype = mi::DType::BF16;
    };
    std::vector<Shard> shards_;
    std::vector<uint64_t> shard_offsets_, head_offsets_, head_sizes_;
    std::vector<std::pair<void*, size_t>> maps_;
    uint32_t in_dim_ = 0, groups_per_row_ = 0;
    uint64_t uniform_rows_ = 0, total_rows_ = 0;
    size_t page_ = 16384;
    mi::QuantSpec spec_ = mi::QuantSpec::q4_g64();
    float weight_scale_ = 1.0f;
};

constexpr uint32_t kSlots = 3;          // staging buffers for the gathered rows: up to 3 chunks in flight (run_triple)
constexpr uint32_t kGatherRows = 32;    // rows per CPU task of the gather
constexpr uint32_t kMaxRowDim = 256;    // floats per table row the gather's stack scratch holds
constexpr uint32_t kAdviseHereRows = 4; // up to this many rows, prepare issues the read-ahead itself before the gather

}  // namespace

struct Ple::Impl {
    PleConfig c;
    Dims d;
    std::unique_ptr<PleHash> hash;
    std::vector<std::unique_ptr<mi::CpuMmapQ4Weight>> tables;
    std::vector<mi::CpuMmapQ4Weight*> table_ptrs;   // the same, for the gather tasks
    std::unique_ptr<ShardedMmapQ4Table> sharded;    // non-null when loaded from mlx-vlm ngram_embedding.shards.0..S-1
    std::unique_ptr<TableReadahead> readahead;      // null when off or when the tables could not be located
    bool sharded_readahead = false;
    uint64_t cold_ticks = 0;                        // mach_absolute_time ticks of a row read that took a hard fault
    std::atomic<bool> saw_cold{false};              // the last prepare met a cold row
    uint32_t heads = 0, row_dim = 0, E = 0, C = 0, NS = 0;
    Q4W key, val;
    id<MTLComputePipelineState> pso[PL_COUNT];
    id<MTLBuffer> emb[kSlots];
    id<MTLBuffer> key_buf, val_buf, sig_buf, state[2], wk, wq, wc, cw;

    std::vector<int64_t> hist;      // the ngram_size - 1 tokens before the next prepare
    std::vector<uint32_t> rows;     // [heads, M] of the last prepare
    uint32_t next_slot = 0, slot = 0, prepared_M = 0;
    bool prepared = false;
    uint32_t st_cur = 0;
    bool state_valid = false;       // false: the conv state reads as zeros (a new sequence)
    bool ready = false;             // init completed
    // Speculative verify (mark / encode_keep): the history and conv-state validity before the call, and its tokens.
    std::vector<int64_t> mark_hist;
    bool mark_valid = false, marked = false;
    std::vector<int> last_tokens;   // tokens of the last prepare
    uint32_t last_M = 0;            // rows of the last encode
    uint32_t keep_n = 0;            // keep(n) waiting for encode_keep (0: none)
    id<MTLBuffer> keep_h = nil;     // scratch the state-only conv writes its (unused) h rows to
};

Ple::Ple() : impl_(std::make_unique<Impl>()) {}
Ple::~Ple() = default;

void Ple::init(id<MTLDevice> dev, const std::string& model_dir, const mi::SafetensorsStore& st, const PleConfig& c,
               const Dims& d, const mi::QuantConfigMap* qcfg) {
    impl_ = std::make_unique<Impl>();   // a fresh state on re-init
    Impl& I = *impl_;
    I.c = c;
    I.d = d;
    if (c.ngram_size < 2 || c.heads_per_ngram < 1 || c.conv_kernel < 1) throw std::invalid_argument("Ple: bad n-gram config");
    if (d.max_rows < 1) throw std::invalid_argument("Ple: Dims.max_rows must be >= 1");

    PleHashConfig hc;
    hc.vocab_size = c.vocab_size;
    hc.ngram_vocab_size_base = c.ngram_vocab_size_base;
    hc.seed = c.seed;
    hc.ngram_size = c.ngram_size;
    hc.heads_per_ngram = c.heads_per_ngram;
    hc.ple_index = c.ple_index;
    hc.eos = c.eos_token_id;
    I.hash = std::make_unique<PleHash>(hc);
    I.heads = I.hash->heads;
    I.E = c.ple_embed_dim;
    if (I.E % I.heads != 0) throw std::invalid_argument("Ple: ple_embed_dim is not a multiple of the hash head count");
    I.row_dim = I.E / I.heads;
    if (I.row_dim > kMaxRowDim) throw std::invalid_argument("Ple: table rows wider than the gather scratch");
    I.C = d.HC * d.D;
    I.NS = (c.conv_kernel - 1) * c.ngram_size;

    const std::string pre = "model.layers." + std::to_string(c.layer) + ".ple.";
    const bool allow_readahead = (std::getenv("MOMETAL_PLE_NO_READAHEAD") == nullptr);
    bool opened_per_head = true;
    for (uint32_t h = 0; h < I.heads; ++h) {
        auto t = std::make_unique<mi::CpuMmapQ4Weight>();
        const std::string name = pre + "ple_embedding.ngram_embedding." + std::to_string(h);
        if (!t->open(model_dir, name, I.row_dim, qcfg)) {
            if (h == 0) {
                opened_per_head = false;
                break;
            }
            throw std::runtime_error("Ple: cannot open n-gram table " + name + " in " + model_dir);
        }
        if (t->out_dim() != I.hash->sizes[h] || t->in_dim() != I.row_dim)
            throw std::runtime_error("Ple: " + name + " is [" + std::to_string(t->out_dim()) + ", " + std::to_string(t->in_dim()) +
                                     "], the hash expects [" + std::to_string(I.hash->sizes[h]) + ", " + std::to_string(I.row_dim) + "]");
        if (I.hash->sizes[h] > 0x7FFFFFFFull) throw std::runtime_error("Ple: table rows exceed the gather's int row index");
        I.table_ptrs.push_back(t.get());
        I.tables.push_back(std::move(t));
    }
    if (opened_per_head) {
        if (allow_readahead) {
            I.readahead = std::make_unique<TableReadahead>();
            if (!I.readahead->open(model_dir, pre + "ple_embedding.ngram_embedding.", I.heads, I.row_dim)) I.readahead.reset();
        }
    } else {
        for (uint32_t h = 0; h < I.heads; ++h)
            if (I.hash->sizes[h] > 0x7FFFFFFFull) throw std::runtime_error("Ple: table rows exceed the gather's int row index");
        auto sh = std::make_unique<ShardedMmapQ4Table>();
        if (!sh->open(model_dir, pre + "ple_embedding.ngram_embedding.shards.", I.hash->offsets, I.hash->sizes, I.row_dim, qcfg) &&
            !sh->open(model_dir, "language_model." + pre + "ple_embedding.ngram_embedding.shards.", I.hash->offsets, I.hash->sizes, I.row_dim, qcfg))
            throw std::runtime_error("Ple: cannot open n-gram table " + pre + "ple_embedding.ngram_embedding.{0..|shards.0..} in " + model_dir);
        I.sharded = std::move(sh);
        I.sharded_readahead = allow_readahead;
    }
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    I.cold_ticks = 20000ull * tb.denom / std::max<uint32_t>(tb.numer, 1u);   // 20 us: a warm row reads in well under 1 us

    I.key = load_q4w(st, pre + "key_proj", qcfg, I.E);
    I.val = load_q4w(st, pre + "value_proj", qcfg, I.E);
    if (I.key.experts != 0 || I.key.out != I.C || I.key.in != I.E)
        throw std::runtime_error("Ple: key_proj is not [HC * D, ple_embed_dim]");
    if (I.val.experts != 0 || I.val.out != d.D || I.val.in != I.E)
        throw std::runtime_error("Ple: value_proj is not [D, ple_embed_dim]");

    const std::vector<float> wk = read_f32(st.get(pre + "norm_key.weight"), I.C, "norm_key.weight");
    const std::vector<float> wq = read_f32(st.get(pre + "norm_query.weight"), I.C, "norm_query.weight");
    const std::vector<float> wc = read_f32(st.get(pre + "norm_conv.weight"), I.C, "norm_conv.weight");
    // conv1d.weight is [C, taps, 1] (mlx) or [C, 1, taps] (torch): either way c * taps + j in memory.
    const std::vector<float> cw = read_f32(st.get(pre + "conv1d.weight"), static_cast<size_t>(I.C) * c.conv_kernel, "conv1d.weight");

    if (d.D == 0u || d.HC == 0u || I.E == 0u || d.D % (4u * PLE_GATE_TG) != 0u || d.D > 4u * PLE_GATE_TG * 8u ||
        (I.C % PLE_CONV_TG) != 0u || I.E % 64u != 0u || d.D % 64u != 0u || c.conv_kernel < 1u || c.ngram_size < 1u)
        throw std::runtime_error("Ple: unsupported PLE dimensions for offline TFC kernels");
    const bool key_a16 = (I.key.w.offset % 16u == 0u) && (I.key.row_bytes() % 16u == 0u);
    const bool val_a16 = (I.val.w.offset % 16u == 0u) && (I.val.row_bytes() % 16u == 0u);
    const bool key_a8  = (I.key.w.offset % 8u == 0u)  && (I.key.row_bytes() % 8u == 0u);
    const bool val_a8  = (I.val.w.offset % 8u == 0u)  && (I.val.row_bytes() % 8u == 0u);
    const uint32_t key_qs = I.key.scheme_code();
    const uint32_t val_qs = I.val.scheme_code();

    @autoreleasepool {
        id<MTLLibrary> ops_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
        id<MTLLibrary> hp_lib  = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m30.metallib");
        if (ops_lib == nil || hp_lib == nil)
            throw std::runtime_error("Ple: embedded tfc_ops/tfc_hc_ple metallibs unavailable");

        auto with_qs = [](std::vector<std::pair<uint32_t, uint32_t>> v, uint32_t qs) {
            if (qs != 0u) v.push_back({mi::fc::FC_QUANT_SCHEME, qs});
            return v;
        };

        for (uint32_t mr = 1u; mr <= 4u; ++mr) {
            const std::string gname = "tfc_gemv_q4_m" + std::to_string(mr);
            I.pso[PL_KEY1 + int(mr - 1u)] = ple_tfc_pipeline(
                dev, ops_lib, gname,
                with_qs({{mi::fc::FC_DIM_N, I.C}, {mi::fc::FC_DIM_K, I.E}, {mi::fc::FC_EPILOGUE, 0u}}, key_qs),
                {{mi::fc::FC_ALIGNED16, key_a16}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_SKIP_LOGITS, false}});
            I.pso[PL_VAL1 + int(mr - 1u)] = ple_tfc_pipeline(
                dev, ops_lib, gname,
                with_qs({{mi::fc::FC_DIM_N, d.D}, {mi::fc::FC_DIM_K, I.E}, {mi::fc::FC_EPILOGUE, 0u}}, val_qs),
                {{mi::fc::FC_ALIGNED16, val_a16}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_SKIP_LOGITS, false}});
        }
        I.pso[PL_KEY8] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_gemm_m8_tn4",
                                          with_qs({{mi::fc::FC_DIM_N, I.C}, {mi::fc::FC_DIM_K, I.E}}, key_qs),
                                          {{mi::fc::FC_ALIGNED16, key_a8}});
        I.pso[PL_KEYT] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_tiled_q4_store",
                                          with_qs({{mi::fc::FC_DIM_N, I.C}, {mi::fc::FC_DIM_K, I.E}}, key_qs),
                                          {{mi::fc::FC_ALIGNED16, key_a8}});
        I.pso[PL_VAL8] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_gemm_m8_tn2",
                                          with_qs({{mi::fc::FC_DIM_N, d.D}, {mi::fc::FC_DIM_K, I.E}}, val_qs),
                                          {{mi::fc::FC_ALIGNED16, val_a8}});
        I.pso[PL_VALT] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_tiled_q4_store",
                                          with_qs({{mi::fc::FC_DIM_N, d.D}, {mi::fc::FC_DIM_K, I.E}}, val_qs),
                                          {{mi::fc::FC_ALIGNED16, val_a8}});
        const uint32_t nv = d.D / (4u * PLE_GATE_TG);
        const uint32_t nv_cap = (nv <= 1u) ? 1u : ((nv <= 2u) ? 2u : ((nv <= 4u) ? 4u : 8u));
        I.pso[PL_GATE] = ple_tfc_pipeline(dev, ops_lib, "tfc_ple_gate_nv" + std::to_string(nv_cap),
                                          {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}});
        I.pso[PL_CONV] = ple_tfc_pipeline(dev, ops_lib, "tfc_ple_conv",
                                          {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC},
                                           {mi::fc::FC_CONV_WIDTH, c.conv_kernel}});
        if ([I.pso[PL_KEY8] maxTotalThreadsPerThreadgroup] < 256u) I.pso[PL_KEY8] = nil;
        if ([I.pso[PL_VAL8] maxTotalThreadsPerThreadgroup] < 256u) I.pso[PL_VAL8] = nil;
    }

    const MTLResourceOptions priv = MTLResourceStorageModePrivate;
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    const size_t R = d.max_rows;
    for (uint32_t i = 0; i < kSlots; ++i) I.emb[i] = [dev newBufferWithLength:R * I.E * sizeof(uint16_t) options:shared];
    I.key_buf = [dev newBufferWithLength:R * I.C * sizeof(float) options:priv];
    I.val_buf = [dev newBufferWithLength:R * d.D * sizeof(float) options:priv];
    I.sig_buf = [dev newBufferWithLength:R * d.HC * sizeof(float) options:priv];
    for (int i = 0; i < 2; ++i) I.state[i] = [dev newBufferWithLength:std::max<size_t>(I.NS, 1) * I.C * sizeof(float) options:priv];
    I.wk = [dev newBufferWithBytes:wk.data() length:wk.size() * sizeof(float) options:shared];
    I.wq = [dev newBufferWithBytes:wq.data() length:wq.size() * sizeof(float) options:shared];
    I.wc = [dev newBufferWithBytes:wc.data() length:wc.size() * sizeof(float) options:shared];
    I.cw = [dev newBufferWithBytes:cw.data() length:cw.size() * sizeof(float) options:shared];
    for (uint32_t i = 0; i < kSlots; ++i)
        if (I.emb[i] == nil) throw std::runtime_error("Ple: buffer allocation failed");
    if (I.key_buf == nil || I.val_buf == nil || I.sig_buf == nil || I.state[0] == nil || I.state[1] == nil || I.wk == nil ||
        I.wq == nil || I.wc == nil || I.cw == nil)
        throw std::runtime_error("Ple: buffer allocation failed");
    I.ready = true;
    reset();
}

void Ple::reset() {
    Impl& I = *impl_;
    I.hist.assign(I.c.ngram_size - 1, static_cast<int64_t>(I.c.eos_token_id));
    I.prepared = false;
    I.prepared_M = 0;
    I.state_valid = false;
    I.marked = false;
    I.keep_n = 0;
}

void Ple::prepare(const int* tokens, uint32_t M) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::prepare before init");
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("Ple::prepare: M exceeds Dims.max_rows");
    if (I.prepared) throw std::logic_error("Ple::prepare: the previous prepare was not encoded");
    I.rows.resize(static_cast<size_t>(I.heads) * M);
    I.hash->rows(tokens, M, I.hist, I.rows.data());   // validates the tokens before it advances the history
    I.last_tokens.assign(tokens, tokens + M);

    const uint32_t slot = I.next_slot;
    __fp16* dst = static_cast<__fp16*>([I.emb[slot] contents]);
    const int* rows = reinterpret_cast<const int*>(I.rows.data());   // every row < 2^31 (checked in init)
    mi::CpuMmapQ4Weight* const* tabs = I.table_ptrs.data();
    const ShardedMmapQ4Table* sh = I.sharded.get();
    const TableReadahead* ra = I.readahead.get();
    const bool has_ra = (sh != nullptr) ? I.sharded_readahead : (ra != nullptr);
    const uint32_t heads = I.heads, rd = I.row_dim, E = I.E;
    const uint32_t chunks = (M + kGatherRows - 1) / kGatherRows;
    const uint64_t cold_ticks = I.cold_ticks;
    // After a prepare that met a cold row, advise every row up front (the faults of a row's weight, scales and biases
    // pages then overlap, which is what a 1-row decode step can gain); otherwise only on a task's first cold row.
    const bool advise_all = has_ra && I.saw_cold.load(std::memory_order_relaxed);
    I.saw_cold.store(false, std::memory_order_relaxed);
    std::atomic<bool>* saw_cold = &I.saw_cold;
    // A few rows (decode): issue every page's read from here before the tasks start, so all of them are in flight
    // together (advice calls from the tasks serialize behind their page faults).
    const bool advise_here = advise_all && M <= kAdviseHereRows;
    if (advise_here) {
        for (uint32_t h = 0; h < heads; ++h) {
            if (sh != nullptr) sh->advise(h, rows + static_cast<size_t>(h) * M, M);
            else ra->advise(h, rows + static_cast<size_t>(h) * M, M);
        }
    }
    // One task per (chunk of rows, head); the heads of a chunk are adjacent so concurrent tasks read different tables,
    // which keeps several page faults in flight on a cold page cache. A task reads its rows one by one; the first row
    // that takes a hard page fault (longer than cold_ticks) makes it start the reads of all its remaining rows at once.
    // A warm task makes no system call: read-ahead advice costs ~0.3 us per page even when the page is resident.
    dispatch_apply(static_cast<size_t>(chunks) * heads, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const uint32_t h = static_cast<uint32_t>(t % heads), ch = static_cast<uint32_t>(t / heads);
        const uint32_t m0 = ch * kGatherRows, cnt = std::min(kGatherRows, M - m0);
        const int* r = rows + static_cast<size_t>(h) * M + m0;
        float tmp[kMaxRowDim];
        bool advised = !has_ra || advise_here;
        if (advise_all && !advised) {
            if (sh != nullptr) sh->advise(h, r, cnt);
            else ra->advise(h, r, cnt);
            advised = true;
        }
        bool cold = false;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint64_t t0 = mach_absolute_time();
            if (sh != nullptr) sh->gather_row_f32(h, r[i], tmp);
            else tabs[h]->gather_f32(r + i, 1, tmp);
            if (!cold && mach_absolute_time() - t0 > cold_ticks) {
                cold = true;
                saw_cold->store(true, std::memory_order_relaxed);
            }
            if (cold && !advised && i + 1 < cnt) {
                if (sh != nullptr) sh->advise(h, r + i + 1, cnt - i - 1);
                else ra->advise(h, r + i + 1, cnt - i - 1);
                advised = true;
            }
            __fp16* o = dst + static_cast<size_t>(m0 + i) * E + static_cast<size_t>(h) * rd;
            for (uint32_t j = 0; j < rd; ++j) o[j] = static_cast<__fp16>(tmp[j]);
        }
    });
    I.slot = slot;
    I.next_slot = (slot + 1) % kSlots;
    I.prepared_M = M;
    I.prepared = true;
}

void Ple::encode(id<MTLComputeCommandEncoder> enc, id h, uint32_t M) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::encode before init");
    if (M == 0) return;
    if (!I.prepared || I.prepared_M != M) throw std::logic_error("Ple::encode: call prepare for the same M tokens first");
    if (I.keep_n != 0) throw std::logic_error("Ple::encode: encode_keep the pending keep first");
    id<MTLBuffer> x = I.emb[I.slot];
    const PleRtHost rt{M, I.d.eps, I.state_valid ? 1u : 0u, I.c.ngram_size};

    auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    barrier();   // h may have been written just before
    auto proj = [&](const Q4W& w, int role1, int role8, uint32_t m8_bn, int role_t, id<MTLBuffer> y, uint32_t N) {
        const QmmParamsHost qp{M, N, w.in, 0u};
        if (M <= 4) {
            [enc setComputePipelineState:I.pso[role1 + static_cast<int>(M) - 1]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (M <= 8 && I.pso[role8] != nil) {
            [enc setComputePipelineState:I.pso[role8]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / m8_bn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:I.pso[role_t]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    proj(I.key, PL_KEY1, PL_KEY8, 32u, PL_KEYT, I.key_buf, I.C);
    proj(I.val, PL_VAL1, PL_VAL8, 16u, PL_VALT, I.val_buf, I.d.D);
    barrier();

    [enc setComputePipelineState:I.pso[PL_GATE]];
    bind_buffers(enc, {I.key_buf, I.val_buf, h, I.wk, I.wq, I.wc, I.sig_buf});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M) * I.d.HC, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_GATE_TG, 1, 1)];
    barrier();

    [enc setComputePipelineState:I.pso[PL_CONV]];
    bind_buffers(enc, {h, I.key_buf, I.val_buf, I.sig_buf, I.cw, I.state[I.st_cur], I.state[I.st_cur ^ 1u]});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, M + I.NS, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
    barrier();   // h and the new state, for whatever the caller records next

    I.st_cur ^= 1u;
    I.state_valid = true;
    I.prepared = false;
    I.last_M = M;
}

void Ple::mark() {
    Impl& I = *impl_;
    I.mark_hist = I.hist;
    I.mark_valid = I.state_valid;
    I.marked = true;
}

void Ple::keep(uint32_t n) {
    Impl& I = *impl_;
    if (!I.marked || n == 0 || n > I.last_M || I.last_tokens.size() != I.last_M)
        throw std::logic_error("Ple::keep: needs mark(), then prepare() and encode() of one call of at least n rows");
    I.marked = false;
    if (n == I.last_M) return;
    // History: the marked one advanced by the first n tokens (as PleHash::rows advances it).
    std::vector<int64_t> h = I.mark_hist;
    for (uint32_t i = 0; i < n && !h.empty(); ++i) {   // the history holds ngram_size - 1 ids (none for unigrams)
        h.erase(h.begin());
        h.push_back(static_cast<int64_t>(I.last_tokens[i]));
    }
    I.hist = h;
    I.keep_n = n;
}

void Ple::refill_last(const int* tokens, uint32_t M) {
    Impl& I = *impl_;
    if (!I.marked || M == 0 || I.last_tokens.size() != M || !std::equal(tokens, tokens + M - 1, I.last_tokens.begin()))
        throw std::logic_error("Ple::refill_last: needs mark() and a prepare() of the same tokens but the last");
    std::vector<int64_t> h = I.mark_hist;
    std::vector<uint32_t> rows(static_cast<size_t>(I.heads) * M);
    I.hash->rows(tokens, M, h, rows.data());   // validates the tokens
    I.hist = std::move(h);
    I.last_tokens.assign(tokens, tokens + M);
    __fp16* dst = static_cast<__fp16*>([I.emb[I.slot] contents]) + static_cast<size_t>(M - 1) * I.E;
    float tmp[kMaxRowDim];
    for (uint32_t hd = 0; hd < I.heads; ++hd) {
        const int r = static_cast<int>(rows[static_cast<size_t>(hd) * M + (M - 1)]);
        if (I.sharded) I.sharded->gather_row_f32(hd, r, tmp);
        else I.table_ptrs[hd]->gather_f32(&r, 1, tmp);
        __fp16* o = dst + static_cast<size_t>(hd) * I.row_dim;
        for (uint32_t j = 0; j < I.row_dim; ++j) o[j] = static_cast<__fp16>(tmp[j]);
    }
}

void Ple::encode_keep(id<MTLComputeCommandEncoder> enc) {
    Impl& I = *impl_;
    if (I.keep_n == 0) return;
    // Conv state: the conv kernel on the first n rows, from the state before the call (the other buffer) into the
    // current one; its h rows go to a scratch buffer. The conv inputs (key buffer), gate and value rows are the call's.
    if (I.keep_h == nil) {
        I.keep_h = [[enc device] newBufferWithLength:size_t(I.d.max_rows) * I.C * sizeof(float) options:MTLResourceStorageModePrivate];
        if (I.keep_h == nil) throw std::runtime_error("Ple: buffer allocation failed");
    }
    const uint32_t n = I.keep_n;
    const PleRtHost rt{n, I.d.eps, I.mark_valid ? 1u : 0u, I.c.ngram_size};
    [enc setComputePipelineState:I.pso[PL_CONV]];
    bind_buffers(enc, {I.keep_h, I.key_buf, I.val_buf, I.sig_buf, I.cw, I.state[I.st_cur ^ 1u], I.state[I.st_cur]});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, n + I.NS, 1) threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    I.keep_n = 0;
}

size_t Ple::conv_state_bytes() const {
    const Impl& I = *impl_;
    return std::max<size_t>(I.NS, 1) * I.C * sizeof(float);
}

id Ple::conv_state_buf() const {
    const Impl& I = *impl_;
    return I.state[I.st_cur];
}

void Ple::get_host_state(std::vector<int64_t>& hist, bool& valid) const {
    const Impl& I = *impl_;
    hist = I.hist;
    valid = I.state_valid;
}

void Ple::set_host_state(const std::vector<int64_t>& hist, bool valid) {
    Impl& I = *impl_;
    I.hist = hist;
    I.state_valid = valid;
    I.prepared = false;
    I.prepared_M = 0;
    I.marked = false;
    I.keep_n = 0;
}

mi::QuantSpec Ple::key_quant_spec() const { return impl_->key.qspec; }
mi::QuantSpec Ple::val_quant_spec() const { return impl_->val.qspec; }
mi::QuantSpec Ple::table_quant_spec() const {
    const Impl& I = *impl_;
    if (I.sharded) return I.sharded->quant_spec();
    if (!I.tables.empty() && I.tables[0]) return I.tables[0]->quant_spec();
    return mi::QuantSpec::q4_g64();
}

}  // namespace q4m
