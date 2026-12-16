#include "ane_builder.hpp"
#include "../core/options.hpp"
#include "../core/memory_governor.hpp"
#include "json.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace fs = std::filesystem;

namespace mi {

namespace {

// ---------------------------------------------------------------------------
// Minimal CoreML MIL BlobStorage v2 writer (weights/weight.bin), reusable across layers after reset()
// ---------------------------------------------------------------------------
class BlobWriter {
public:
    static constexpr uint32_t kDTypeFP16  = 1u;

    BlobWriter() { reset(); }

    void reset() {
        buf_.resize(64u);
        std::memset(buf_.data(), 0, 64u);
        count_ = 0;
    }

    uint64_t add_blob(uint32_t mil_dtype, const void* data, size_t nbytes) {
        align64();
        uint64_t meta_off = buf_.size();
        uint64_t data_off = meta_off + 64u;
        buf_.resize(meta_off + 64u);
        std::memset(buf_.data() + meta_off, 0, 64u);

        uint32_t sentinel = 0xDEADBEEFu;
        uint64_t sz64 = static_cast<uint64_t>(nbytes);
        std::memcpy(buf_.data() + meta_off + 0,  &sentinel, 4);
        std::memcpy(buf_.data() + meta_off + 4,  &mil_dtype, 4);
        std::memcpy(buf_.data() + meta_off + 8,  &sz64, 8);
        std::memcpy(buf_.data() + meta_off + 16, &data_off, 8);

        if (nbytes > 0) {
            size_t old_sz = buf_.size();
            buf_.resize(old_sz + nbytes);
            std::memcpy(buf_.data() + old_sz, data, nbytes);
        }
        align64();
        ++count_;
        return meta_off;
    }

    bool write_to(const std::string& path) {
        uint32_t ver = 2u;
        std::memcpy(buf_.data() + 0, &count_, 4);
        std::memcpy(buf_.data() + 4, &ver, 4);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        mi::set_fd_nocache(fd);
        const uint8_t* p = buf_.data();
        size_t rem = buf_.size();
        while (rem > 0) {
            ssize_t n = ::write(fd, p, std::min<size_t>(rem, 64ull << 20u));
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                return false;
            }
            if (n == 0) { ::close(fd); return false; }
            p += static_cast<size_t>(n);
            rem -= static_cast<size_t>(n);
        }
        if (::fsync(fd) != 0) {
            ::close(fd);
            return false;
        }
        return ::close(fd) == 0;
    }

private:
    void align64() {
        size_t rem = buf_.size() & 63u;
        if (rem != 0u) {
            size_t pad = 64u - rem;
            size_t old_sz = buf_.size();
            buf_.resize(old_sz + pad);
            std::memset(buf_.data() + old_sz, 0, pad);
        }
    }
    std::vector<uint8_t> buf_;
    uint32_t count_ = 0;
};

bool write_bytes_fd(const std::string& path, const void* data, size_t nbytes) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    mi::set_fd_nocache(fd);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t n = ::write(fd, p, std::min<size_t>(rem, 64ull << 20u));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) { ::close(fd); return false; }
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        return false;
    }
    return ::close(fd) == 0;
}

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>& stop_flag;
    bool stop_val = true;
    bool active = true;
    void dismiss() noexcept { active = false; }
    ~ThreadJoinGuard() {
        if (active) {
            stop_flag.store(stop_val, std::memory_order_relaxed);
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

struct AdvisoryFileLock {
    int fd = -1;
    bool acquire(const std::string& lock_path) {
        fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd < 0) return false;
        while (::flock(fd, LOCK_EX) != 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            fd = -1;
            return false;
        }
        return true;
    }
    ~AdvisoryFileLock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
};

uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

std::atomic<uint64_t> g_tmp_seq{0};

void cleanup_stale_tmp_entries(const std::string& out_dir, bool include_self = false) {
    const long long self_pid = static_cast<long long>(::getpid());
    std::error_code ec;
    for (auto it = fs::directory_iterator(out_dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::string name = it->path().filename().string();
        size_t pos = name.find(".tmp.");
        if (pos == std::string::npos) pos = name.find(".bak.");
        if (pos == std::string::npos) continue;
        size_t p_start = pos + 5u;
        if (p_start >= name.size() || !std::isdigit(static_cast<unsigned char>(name[p_start]))) continue;
        long long pid_ll = 0;
        size_t i = p_start;
        while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
            pid_ll = pid_ll * 10 + (name[i] - '0');
            if (pid_ll > 100000000LL) break;
            ++i;
        }
        if (pid_ll <= 0) continue;
        if (pid_ll == self_pid) {
            if (include_self) {
                std::error_code ec_rm;
                fs::remove_all(it->path(), ec_rm);
            }
            continue;
        }
        if (::kill(static_cast<pid_t>(pid_ll), 0) == -1 && errno == ESRCH) {
            std::error_code ec_rm;
            fs::remove_all(it->path(), ec_rm);
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal CoreML coremldata.bin writer (iOS18 / spec v9 MILProgram archive)
// ---------------------------------------------------------------------------
void pb_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

void pb_bytes_field(std::vector<uint8_t>& out, uint32_t field_num, const void* data, size_t len) {
    pb_varint(out, (static_cast<uint64_t>(field_num) << 3) | 2u);
    pb_varint(out, static_cast<uint64_t>(len));
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + len);
}

std::vector<uint8_t> pb_feature_fp16_dims(const std::string& name, const std::vector<int64_t>& dims) {
    std::vector<uint8_t> shape_packed;
    for (int64_t d : dims) {
        pb_varint(shape_packed, static_cast<uint64_t>(d));
    }

    std::vector<uint8_t> arr;
    pb_bytes_field(arr, 1u, shape_packed.data(), shape_packed.size());
    pb_varint(arr, (2u << 3) | 0u);
    pb_varint(arr, 65552u); // ArrayDataType::FLOAT16

    std::vector<uint8_t> ftype;
    pb_bytes_field(ftype, 5u, arr.data(), arr.size());

    std::vector<uint8_t> fdesc;
    pb_bytes_field(fdesc, 1u, name.data(), name.size());
    pb_bytes_field(fdesc, 3u, ftype.data(), ftype.size());
    return fdesc;
}

std::vector<uint8_t> make_coremldata_bin_io(const std::string& in_name, const std::vector<int64_t>& in_dims,
                                            const std::string& out_name, const std::vector<int64_t>& out_dims) {
    std::vector<uint8_t> proto;
    auto in_fd = pb_feature_fp16_dims(in_name, in_dims);
    auto out_fd = pb_feature_fp16_dims(out_name, out_dims);
    pb_bytes_field(proto, 1u, in_fd.data(), in_fd.size());
    pb_bytes_field(proto, 10u, out_fd.data(), out_fd.size());

    std::vector<uint8_t> buf;
    buf.reserve(83u + proto.size() + 16u);
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4]; std::memcpy(b, &v, 4); buf.insert(buf.end(), b, b + 4);
    };
    auto push_u64 = [&](uint64_t v) {
        uint8_t b[8]; std::memcpy(b, &v, 8); buf.insert(buf.end(), b, b + 8);
    };
    auto push_zeros = [&](size_t n) { buf.insert(buf.end(), n, 0u); };

    push_u32(502u);
    push_u32(9u);
    push_zeros(20u);
    push_u64(7u);
    const char* gen = "generic";
    buf.insert(buf.end(), gen, gen + 7);
    push_u32(9u);
    push_zeros(28u);
    push_u64(proto.size());
    buf.insert(buf.end(), proto.begin(), proto.end());
    push_u32(502u);
    push_zeros(12u);
    return buf;
}

// ---------------------------------------------------------------------------
// Read-only mmap pool of safetensors shards, shared by all workers (CPU only, no Metal buffers)
// ---------------------------------------------------------------------------
struct RawTensorMeta {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t data_off = 0;
    size_t nbytes = 0;
};

struct RawShard {
    std::string path;
    void* ptr = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, RawTensorMeta> metas;

    RawShard() = default;
    ~RawShard() { close(); }
    RawShard(const RawShard&) = delete;
    RawShard& operator=(const RawShard&) = delete;
    void close() {
        if (ptr && ptr != MAP_FAILED) {
            munmap(ptr, size);
            ptr = nullptr;
            size = 0;
        }
        metas.clear();
        path.clear();
    }
    bool open_file(const std::string& p) {
        if (path == p && ptr) return true;
        close();
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }
        size_t fsz = static_cast<size_t>(st.st_size);
        void* m = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        madvise(m, fsz, MADV_SEQUENTIAL);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(m);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, 8);
        if (fsz < 8u || hlen > fsz - 8u) { munmap(m, fsz); return false; }
        std::unordered_map<std::string, RawTensorMeta> parsed_metas;
        try {
            std::string_view hsv(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen));
            Json hdr = parse_json(hsv);
            size_t data_base = 8u + static_cast<size_t>(hlen);
            for (const auto& kv : hdr.as_object()) {
                if (kv.first == "__metadata__") continue;
                const Json& obj = kv.second;
                RawTensorMeta tm;
                tm.dtype = parse_dtype(obj["dtype"].as_string());
                for (const auto& s : obj["shape"].as_array()) {
                    int64_t dim = s.as_int();
                    if (dim < 0) { munmap(m, fsz); return false; }
                    tm.shape.push_back(dim);
                }
                const auto& offs = obj["data_offsets"].as_array();
                if (offs.size() != 2) { munmap(m, fsz); return false; }
                int64_t b0_i = offs[0].as_int();
                int64_t b1_i = offs[1].as_int();
                if (b0_i < 0 || b1_i < b0_i) { munmap(m, fsz); return false; }
                size_t b0 = static_cast<size_t>(b0_i);
                size_t b1 = static_cast<size_t>(b1_i);
                if (b1 > fsz - data_base) { munmap(m, fsz); return false; }
                tm.data_off = data_base + b0;
                tm.nbytes = b1 - b0;
                parsed_metas.emplace(kv.first, std::move(tm));
            }
        } catch (...) {
            munmap(m, fsz);
            return false;
        }
        metas = std::move(parsed_metas);
        path = p;
        ptr = m;
        size = fsz;
        return true;
    }
};

struct ShardPool {
    std::unordered_map<std::string, std::unique_ptr<RawShard>> shards;

    // Opens the shards that hold the given tensors (each name with its .weight, .scales and .biases).
    bool load_tensors(const std::string& model_dir,
                      const std::unordered_map<std::string, std::string>& wmap,
                      const std::vector<std::string>& prefixes) {
        std::unordered_set<std::string> files_set;
        for (const std::string& p : prefixes) {
            for (const char* sf : {".weight", ".scales", ".biases"}) {
                auto it = wmap.find(p + sf);
                if (it != wmap.end() && !shards.count(it->second)) files_set.insert(it->second);
            }
        }
        if (files_set.empty()) return true;
        return open_files(model_dir, std::vector<std::string>(files_set.begin(), files_set.end()));
    }

    bool open_files(const std::string& model_dir, const std::vector<std::string>& files) {
        if (files.empty()) return false;

        std::error_code ec_base;
        fs::path base_canon = fs::weakly_canonical(fs::path(model_dir), ec_base);
        if (ec_base) return false;
        std::vector<std::string> safe_paths(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            const std::string& rel = files[i];
            if (rel.empty() || rel.front() == '/' || rel.back() == '/' ||
                rel.find('\\') != std::string::npos || rel.find('\0') != std::string::npos) {
                return false;
            }
            fs::path rel_p(rel);
            if (rel_p.is_absolute()) return false;
            for (const auto& part : rel_p) {
                if (part == "..") return false;
            }
            // Confine the path lexically, without resolving the shard file itself: in a HuggingFace Hub
            // snapshot the shard is a symlink (snapshots/<rev>/*.safetensors -> ../../blobs/<sha>)
            // that points outside the model directory.
            fs::path cand = (base_canon / rel_p).lexically_normal();
            fs::path rel_chk = cand.lexically_relative(base_canon);
            if (rel_chk.empty() || rel_chk == "." || *rel_chk.begin() == ".." ||
                cand.filename().empty() || cand.filename() == ".") {
                return false;
            }
            safe_paths[i] = cand.string();
        }

        std::vector<std::unique_ptr<RawShard>> opened(files.size());
        std::atomic<size_t> next_i{0};
        std::atomic<bool> ok{true};
        int n_thr = std::min<int>(4, static_cast<int>(files.size()));
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_thr));
        {
            ThreadJoinGuard join_guard{ths, ok, false};
            for (int ti = 0; ti < n_thr; ++ti) {
                ths.emplace_back([&]() {
                    try {
                        while (ok.load(std::memory_order_relaxed)) {
                            size_t i = next_i.fetch_add(1);
                            if (i >= files.size()) break;
                            auto sh = std::make_unique<RawShard>();
                            if (!sh->open_file(safe_paths[i])) {
                                ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                            opened[i] = std::move(sh);
                        }
                    } catch (...) {
                        ok.store(false, std::memory_order_relaxed);
                    }
                });
            }
            for (auto& th : ths) th.join();
            ths.clear();
            join_guard.dismiss();
        }
        if (!ok.load()) return false;
        for (size_t i = 0; i < files.size(); ++i) {
            shards.emplace(files[i], std::move(opened[i]));
        }
        return true;
    }

    const RawShard* get(const std::string& fname) const {
        auto it = shards.find(fname);
        return (it == shards.end()) ? nullptr : it->second.get();
    }
};

inline float read_scalar(const uint8_t* p, DType dt, size_t idx) {
    if (dt == DType::F16) {
        __fp16 h;
        std::memcpy(&h, p + idx * 2u, 2);
        return static_cast<float>(h);
    } else if (dt == DType::BF16) {
        uint16_t raw = 0;
        std::memcpy(&raw, p + idx * 2u, 2);
        uint32_t u = static_cast<uint32_t>(raw) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    } else {
        float f = 0.0f;
        std::memcpy(&f, p + idx * 4u, 4);
        return f;
    }
}

inline uint16_t f32_to_f16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

inline float sanitize_scale_f32(float v) {
    constexpr float kMinFp16Normal = 6.103515625e-5f; // 2^-14
    if (std::isnan(v) || v < kMinFp16Normal) return kMinFp16Normal;
    if (v > 65504.0f) return 65504.0f;
    return v;
}

inline uint16_t scale_to_f16_bits(float v) {
    return f32_to_f16_bits(sanitize_scale_f32(v));
}

inline float f16_bits_to_scale(uint16_t bits) {
    return sanitize_scale_f32(f16_bits_to_f32(bits));
}

// Pointers into the mmapped shards for one weight matrix. No FP32 copy of the matrix is made.
struct RawWeightRef {
    uint32_t q_bits = 0u;   // 0 = float (F16/BF16/F32), 4 = MLX Q4_g64, 8 = MLX Q8_g64
    DType w_dtype = DType::UNKNOWN;
    DType s_dtype = DType::UNKNOWN;
    DType b_dtype = DType::UNKNOWN;
    const uint8_t* w_ptr = nullptr;
    const uint8_t* s_ptr = nullptr;
    const uint8_t* b_ptr = nullptr;
    uint32_t O = 0;
    uint32_t K = 0;
    uint32_t groups_per_row = 0;
    uint32_t gsize = 0;
    uint32_t bytes_per_row = 0;
};

bool resolve_weight_ref(const ShardPool& pool,
                        const std::unordered_map<std::string, std::string>& wmap,
                        const std::string& key_prefix,
                        uint32_t exp_O, uint32_t exp_K,
                        RawWeightRef& out) {
    out = RawWeightRef{};
    auto wit = wmap.find(key_prefix + ".weight");
    if (wit == wmap.end()) return false;
    const RawShard* wsh = pool.get(wit->second);
    if (!wsh) return false;
    auto wmit = wsh->metas.find(key_prefix + ".weight");
    if (wmit == wsh->metas.end()) return false;
    const RawTensorMeta& wm = wmit->second;
    if (wm.shape.size() != 2 || wm.shape[0] != static_cast<int64_t>(exp_O)) return false;

    out.O = exp_O;
    out.K = exp_K;
    out.w_dtype = wm.dtype;
    out.w_ptr = reinterpret_cast<const uint8_t*>(wsh->ptr) + wm.data_off;

    auto is_float_dtype = [](DType dt) {
        return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32;
    };

    if (wm.dtype == DType::U32) {
        // MLX affine packing: 4-bit stores 8 nibbles/u32 (shape[1] == exp_K/8),
        // 8-bit stores 4 bytes/u32 (shape[1] == exp_K/4).
        uint32_t bits = 0u;
        size_t row_bytes = 0u;
        if ((exp_K % 8u) == 0u && wm.shape[1] == static_cast<int64_t>(exp_K / 8u) &&
            wm.nbytes == static_cast<size_t>(exp_O) * (exp_K >> 1)) {
            bits = 4u;
            row_bytes = exp_K >> 1;
        } else if ((exp_K % 4u) == 0u && wm.shape[1] == static_cast<int64_t>(exp_K / 4u) &&
                   wm.nbytes == static_cast<size_t>(exp_O) * exp_K) {
            bits = 8u;
            row_bytes = exp_K;
        } else {
            return false;
        }

        auto sit = wmap.find(key_prefix + ".scales");
        auto bit = wmap.find(key_prefix + ".biases");
        if (sit == wmap.end() || bit == wmap.end()) return false;
        const RawShard* ssh = pool.get(sit->second);
        const RawShard* bsh = pool.get(bit->second);
        if (!ssh || !bsh) return false;
        auto smit = ssh->metas.find(key_prefix + ".scales");
        auto bmit = bsh->metas.find(key_prefix + ".biases");
        if (smit == ssh->metas.end() || bmit == bsh->metas.end()) return false;
        const RawTensorMeta& sm = smit->second;
        const RawTensorMeta& bm = bmit->second;
        if (sm.shape.size() != 2 || sm.shape[0] != static_cast<int64_t>(exp_O) ||
            sm.shape[1] <= 0 || sm.shape[1] > static_cast<int64_t>(exp_K)) return false;
        if (bm.shape != sm.shape) return false;
        if (!is_float_dtype(sm.dtype) || !is_float_dtype(bm.dtype)) return false;

        out.q_bits = bits;
        out.s_dtype = sm.dtype;
        out.b_dtype = bm.dtype;
        out.s_ptr = reinterpret_cast<const uint8_t*>(ssh->ptr) + sm.data_off;
        out.b_ptr = reinterpret_cast<const uint8_t*>(bsh->ptr) + bm.data_off;
        out.groups_per_row = static_cast<uint32_t>(sm.shape[1]);
        out.gsize = exp_K / out.groups_per_row;
        out.bytes_per_row = static_cast<uint32_t>(row_bytes);
        const size_t n_groups = static_cast<size_t>(exp_O) * out.groups_per_row;
        if (sm.nbytes < n_groups * dtype_size(sm.dtype)) return false;
        if (bm.nbytes < n_groups * dtype_size(bm.dtype)) return false;
        return (out.gsize > 0 && (out.gsize & 1u) == 0u && out.groups_per_row * out.gsize == exp_K);
    }
    if (!is_float_dtype(wm.dtype)) return false;
    if (wm.shape[1] != static_cast<int64_t>(exp_K)) return false;
    return wm.nbytes == static_cast<size_t>(exp_O) * exp_K * dtype_size(wm.dtype);
}

// Per-worker scratch, reused across packs.
struct WorkerScratch {
    std::vector<float> row_f32;
    BlobWriter bw;
};
// Dequantizes columns [col0, col0+K) of row `r` into `dst[K]` and returns its min and max.
inline void dequant_row_slice(const RawWeightRef& w, uint32_t r, uint32_t col0, uint32_t K,
                              float* dst, float& out_min, float& out_max) {
    if (K == 0u) {
        out_min = out_max = 0.0f;
        return;
    }
    if (w.q_bits == 4u && (col0 % w.gsize) == 0u && (K % w.gsize) == 0u && (w.gsize & 31u) == 0u) {
#if defined(__aarch64__) || defined(__ARM_NEON)
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint32_t g0 = col0 / w.gsize;
        const uint32_t ng = K / w.gsize;
        const uint32_t bytes_per_g = w.gsize >> 1;
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row + static_cast<size_t>(g0) * bytes_per_g;
        const size_t s_base = static_cast<size_t>(r) * w.groups_per_row + g0;

        float32x4_t vmn = vdupq_n_f32(1e38f);
        float32x4_t vmx = vdupq_n_f32(-1e38f);

        for (uint32_t gi = 0; gi < ng; ++gi) {
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_base + gi);
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_base + gi);
            float32x4_t vsc = vdupq_n_f32(sc);
            float32x4_t vbi = vdupq_n_f32(bi);
            const uint8_t* gb = wr + static_cast<size_t>(gi) * bytes_per_g;
            float* dg = dst + static_cast<size_t>(gi) * w.gsize;

            for (uint32_t off = 0; off < w.gsize; off += 32u) {
                uint8x16_t raw = vld1q_u8(gb + (off >> 1));
                uint8x16_t lo_n = vandq_u8(raw, v0f);
                uint8x16_t hi_n = vshrq_n_u8(raw, 4);
                uint8x16_t n0_15  = vzip1q_u8(lo_n, hi_n);
                uint8x16_t n16_31 = vzip2q_u8(lo_n, hi_n);

                uint16x8_t u0 = vmovl_u8(vget_low_u8(n0_15));
                uint16x8_t u1 = vmovl_u8(vget_high_u8(n0_15));
                uint16x8_t u2 = vmovl_u8(vget_low_u8(n16_31));
                uint16x8_t u3 = vmovl_u8(vget_high_u8(n16_31));

                float32x4_t f0 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u0))),  vsc);
                float32x4_t f1 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u0))), vsc);
                float32x4_t f2 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u1))),  vsc);
                float32x4_t f3 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u1))), vsc);
                float32x4_t f4 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u2))),  vsc);
                float32x4_t f5 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u2))), vsc);
                float32x4_t f6 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u3))),  vsc);
                float32x4_t f7 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u3))), vsc);

                float* d = dg + off;
                vst1q_f32(d +  0u, f0); vst1q_f32(d +  4u, f1);
                vst1q_f32(d +  8u, f2); vst1q_f32(d + 12u, f3);
                vst1q_f32(d + 16u, f4); vst1q_f32(d + 20u, f5);
                vst1q_f32(d + 24u, f6); vst1q_f32(d + 28u, f7);

                float32x4_t mn01 = vminq_f32(vminq_f32(f0, f1), vminq_f32(f2, f3));
                float32x4_t mn23 = vminq_f32(vminq_f32(f4, f5), vminq_f32(f6, f7));
                float32x4_t mx01 = vmaxq_f32(vmaxq_f32(f0, f1), vmaxq_f32(f2, f3));
                float32x4_t mx23 = vmaxq_f32(vmaxq_f32(f4, f5), vmaxq_f32(f6, f7));
                vmn = vminq_f32(vmn, vminq_f32(mn01, mn23));
                vmx = vmaxq_f32(vmx, vmaxq_f32(mx01, mx23));
            }
        }
        out_min = vminvq_f32(vmn);
        out_max = vmaxvq_f32(vmx);
        return;
#endif
    }

    if (w.q_bits == 8u && (col0 % w.gsize) == 0u && (K % w.gsize) == 0u && (w.gsize & 15u) == 0u) {
#if defined(__aarch64__) || defined(__ARM_NEON)
        const uint32_t g0 = col0 / w.gsize;
        const uint32_t ng = K / w.gsize;
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row + static_cast<size_t>(g0) * w.gsize;
        const size_t s_base = static_cast<size_t>(r) * w.groups_per_row + g0;

        float32x4_t vmn = vdupq_n_f32(1e38f);
        float32x4_t vmx = vdupq_n_f32(-1e38f);

        for (uint32_t gi = 0; gi < ng; ++gi) {
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_base + gi);
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_base + gi);
            float32x4_t vsc = vdupq_n_f32(sc);
            float32x4_t vbi = vdupq_n_f32(bi);
            const uint8_t* gb = wr + static_cast<size_t>(gi) * w.gsize;
            float* dg = dst + static_cast<size_t>(gi) * w.gsize;

            for (uint32_t off = 0; off < w.gsize; off += 16u) {
                uint8x16_t raw = vld1q_u8(gb + off);
                uint16x8_t u0 = vmovl_u8(vget_low_u8(raw));
                uint16x8_t u1 = vmovl_u8(vget_high_u8(raw));

                float32x4_t f0 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u0))),  vsc);
                float32x4_t f1 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u0))), vsc);
                float32x4_t f2 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u1))),  vsc);
                float32x4_t f3 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u1))), vsc);

                float* d = dg + off;
                vst1q_f32(d +  0u, f0); vst1q_f32(d +  4u, f1);
                vst1q_f32(d +  8u, f2); vst1q_f32(d + 12u, f3);

                vmn = vminq_f32(vmn, vminq_f32(vminq_f32(f0, f1), vminq_f32(f2, f3)));
                vmx = vmaxq_f32(vmx, vmaxq_f32(vmaxq_f32(f0, f1), vmaxq_f32(f2, f3)));
            }
        }
        out_min = vminvq_f32(vmn);
        out_max = vmaxvq_f32(vmx);
        return;
#endif
    }

    float mn = 1e38f, mx = -1e38f;
    if (w.q_bits == 4u) {
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
        const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t ck = col0 + k;
            uint32_t g = ck / w.gsize;
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
            uint8_t b = wr[ck >> 1];
            uint32_t q = (ck & 1u) ? (b >> 4) : (b & 0xFu);
            float v = static_cast<float>(q) * sc + bi;
            dst[k] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    } else if (w.q_bits == 8u) {
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
        const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t ck = col0 + k;
            uint32_t g = ck / w.gsize;
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
            float v = static_cast<float>(wr[ck]) * sc + bi;
            dst[k] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    } else {
        size_t base = static_cast<size_t>(r) * w.K + col0;
        for (uint32_t k = 0; k < K; ++k) {
            float v = read_scalar(w.w_ptr, w.w_dtype, base + k);
            dst[k] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    out_min = mn;
    out_max = mx;
}


std::string compute_model_fingerprint_shards(const std::string& model_dir,
                                             const std::vector<std::string>& sorted_shards) {
    uint64_t h = 14695981039346656037ull;
    auto hash_file_stat = [&](const std::string& rel, const fs::path& p) {
        h = fnv1a_update(h, rel.data(), rel.size());
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0) {
            uint64_t sz = static_cast<uint64_t>(st.st_size);
            uint64_t sec = static_cast<uint64_t>(st.st_mtimespec.tv_sec);
            uint64_t nsec = static_cast<uint64_t>(st.st_mtimespec.tv_nsec);
            h = fnv1a_update(h, &sz, sizeof(sz));
            h = fnv1a_update(h, &sec, sizeof(sec));
            h = fnv1a_update(h, &nsec, sizeof(nsec));
        }
    };
    fs::path base(model_dir);
    hash_file_stat("config.json", base / "config.json");
    if (fs::is_regular_file(base / "model.safetensors.index.json")) {
        hash_file_stat("model.safetensors.index.json", base / "model.safetensors.index.json");
    }
    for (const auto& rel : sorted_shards) {
        hash_file_stat(rel, base / rel);
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::string compute_model_fingerprint(const std::string& model_dir,
                                      const std::unordered_map<std::string, std::string>& wmap) {
    std::unordered_set<std::string> shard_set;
    for (const auto& kv : wmap) shard_set.insert(kv.second);
    std::vector<std::string> shards(shard_set.begin(), shard_set.end());
    std::sort(shards.begin(), shards.end());
    return compute_model_fingerprint_shards(model_dir, shards);
}


std::string default_ane_cache_dir(const std::string& model_dir, const std::string& fmt, int rows) {
    std::string cleaned = model_dir;
    while (cleaned.size() > 1u && cleaned.back() == '/') cleaned.pop_back();
    std::error_code ec;
    fs::path mp = fs::weakly_canonical(fs::path(cleaned), ec);
    if (ec) mp = fs::path(cleaned).lexically_normal();
    std::string mp_s = mp.string();
    while (mp_s.size() > 1u && mp_s.back() == '/') mp_s.pop_back();
    std::string base = fs::path(mp_s).filename().string();
    if (base.empty() || base == "." || base == "..") base = "model";

    const auto home = options::get_string(options::OptionId::Home);
    std::string root;
    if (home.has_value()) {
        root = *home + "/.cache/mometal/ane";
    } else {
        const auto tmpdir = options::get_string(options::OptionId::TmpDir);
        if (tmpdir.has_value()) {
            std::string t = *tmpdir;
            while (t.size() > 1 && t.back() == '/') t.pop_back();
            root = t + "/mometal-ane";
        } else {
            root = "/tmp/mometal-" + std::to_string(static_cast<unsigned long>(::geteuid())) + "-ane";
            ::mkdir(root.c_str(), 0700);
        }
    }
    std::string dir = root + "/" + base + "-" + fmt;
    if (rows != 256 && rows > 0) {
        dir += "-r" + std::to_string(rows);
    }
    return dir;
}



// 64-bit hash for pack integrity (not cryptographic), the XXH64 construction: four independent multiply-rotate lanes
// over 32-byte stripes, then the tail and a final avalanche.
constexpr uint64_t kH1 = 0x9E3779B185EBCA87ull, kH2 = 0xC2B2AE3D27D4EB4Full, kH3 = 0x165667B19E3779F9ull,
                   kH4 = 0x85EBCA77C2B2AE63ull, kH5 = 0x27D4EB2F165667C5ull;
inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t load64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline uint64_t hround(uint64_t acc, uint64_t in) { return rotl64(acc + in * kH2, 31) * kH1; }
inline uint64_t hmerge(uint64_t acc, uint64_t v) { return (acc ^ hround(0, v)) * kH1 + kH4; }

uint64_t pack_hash64(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + n;
    uint64_t h;
    if (n >= 32) {
        uint64_t v1 = seed + kH1 + kH2, v2 = seed + kH2, v3 = seed, v4 = seed - kH1;
        for (; p + 32 <= end; p += 32) {
            v1 = hround(v1, load64(p));
            v2 = hround(v2, load64(p + 8));
            v3 = hround(v3, load64(p + 16));
            v4 = hround(v4, load64(p + 24));
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = hmerge(hmerge(hmerge(hmerge(h, v1), v2), v3), v4);
    } else {
        h = seed + kH5;
    }
    h += n;
    for (; p + 8 <= end; p += 8) h = rotl64(h ^ hround(0, load64(p)), 27) * kH1 + kH4;
    if (p + 4 <= end) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        h = rotl64(h ^ (uint64_t(v) * kH1), 23) * kH2 + kH3;
        p += 4;
    }
    for (; p < end; ++p) h = rotl64(h ^ (uint64_t(*p) * kH5), 11) * kH1;
    h ^= h >> 33;
    h *= kH2;
    h ^= h >> 29;
    h *= kH3;
    h ^= h >> 32;
    return h;
}

constexpr const char* kSumTag = "v2 ";   // mometal.sum: this tag, then 16 hex digits

// The hash of a bundle (mometal.sum): model.mil, coremldata.bin and every byte of weights/weight.bin. weight.bin is
// read and hashed in 2 MB segments on all cores (each segment seeded with its index; pread, which reads a file that is
// not in the page cache about 3x faster than faulting in a mapping), then the parts in order: the two small files'
// hashes, weight.bin's size and its segments' hashes.
bool linear_bundle_sum(const std::string& mlc, std::string& out) {
    std::vector<uint64_t> parts;
    for (const char* f : {"/model.mil", "/coremldata.bin"}) {
        std::ifstream in(mlc + f, std::ios::binary);
        if (!in) return false;
        std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        parts.push_back(pack_hash64(data.data(), data.size(), parts.size()));
    }
    const std::string wpath = mlc + "/weights/weight.bin";
    const int fd = ::open(wpath.c_str(), O_RDONLY);
    if (fd < 0) return false;
    mi::set_fd_nocache(fd);
    struct stat stw{};
    if (::fstat(fd, &stw) != 0 || !S_ISREG(stw.st_mode) || stw.st_size < 0) {
        ::close(fd);
        return false;
    }
    const uint64_t size = static_cast<uint64_t>(stw.st_size);
    parts.push_back(size);
    constexpr uint64_t kSeg = 2ull << 20;
    const size_t nseg = static_cast<size_t>((size + kSeg - 1) / kSeg);
    std::vector<uint64_t> seg(nseg);
    std::vector<uint8_t> buf(static_cast<size_t>(std::min(kSeg, size)));
    bool short_read = false;
    for (size_t i = 0; i < nseg; ++i) {
        const uint64_t at = uint64_t(i) * kSeg;
        const size_t n = static_cast<size_t>(std::min(kSeg, size - at));
        size_t got = 0;
        while (got < n) {
            const ssize_t r = ::pread(fd, buf.data() + got, n - got, static_cast<off_t>(at + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += static_cast<size_t>(r);
        }
        if (got != n) {
            short_read = true;
            break;
        }
        seg[i] = pack_hash64(buf.data(), n, i);
    }
    ::close(fd);
    if (short_read) return false;
    parts.insert(parts.end(), seg.begin(), seg.end());
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx",
                  static_cast<unsigned long long>(pack_hash64(parts.data(), parts.size() * sizeof(uint64_t), 0x6d6f6d6574616c32ull)));
    out = std::string(kSumTag) + hex;
    return true;
}

}  // namespace

bool ane_linear_bundle_check(const std::string& mlc, std::string* out_reason) {
    auto fail = [&](const std::string& r) { if (out_reason) *out_reason = r; return false; };
    std::ifstream f(mlc + "/mometal.sum", std::ios::binary);
    if (!f) return fail(mlc + ": no mometal.sum (built before integrity sums, or not by build_ane_linear_packs)");
    std::string want((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (want.rfind(kSumTag, 0) != 0)
        return fail(mlc + ": mometal.sum is from an older build that hashed only samples of weight.bin (rebuild the packs)");
    std::string got;
    if (!linear_bundle_sum(mlc, got)) return fail(mlc + ": unreadable bundle");
    if (got != want) return fail(mlc + ": contents do not match mometal.sum");
    return true;
}

namespace {

std::unordered_map<std::string, std::string> read_weight_map(const std::string& model_dir) {
    std::unordered_map<std::string, std::string> wmap;
    const std::string idx_path = model_dir + "/model.safetensors.index.json";
    if (fs::is_regular_file(idx_path)) {
        Json idx = parse_json(read_file_to_string(idx_path));
        for (const auto& kv : idx["weight_map"].as_object()) wmap.emplace(kv.first, kv.second.as_string());
        return wmap;
    }
    std::vector<std::string> sf_files;
    std::error_code ec;
    for (auto it = fs::directory_iterator(model_dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::error_code ec_f;
        if (!it->is_regular_file(ec_f) || ec_f) continue;
        std::string fn = it->path().filename().string();
        if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0) sf_files.push_back(std::move(fn));
    }
    std::sort(sf_files.begin(), sf_files.end());
    for (const auto& fn : sf_files) {
        RawShard sh;
        if (!sh.open_file(model_dir + "/" + fn)) throw std::runtime_error("cannot open safetensors shard " + fn);
        for (const auto& kv : sh.metas) wmap.emplace(kv.first, fn);
    }
    return wmap;
}

// The [out, in] shape of a weight in the pool: MLX 4-bit (uint32 [out, in/8]), MLX 8-bit (uint32 [out, in/4]), or float.
bool weight_shape(const ShardPool& pool, const std::unordered_map<std::string, std::string>& wmap,
                  const std::string& prefix, uint32_t& out_O, uint32_t& out_K) {
    auto it = wmap.find(prefix + ".weight");
    if (it == wmap.end()) return false;
    const RawShard* sh = pool.get(it->second);
    if (sh == nullptr) return false;
    auto mit = sh->metas.find(prefix + ".weight");
    if (mit == sh->metas.end() || mit->second.shape.size() != 2) return false;
    const int64_t d0 = mit->second.shape[0], d1 = mit->second.shape[1];
    if (d0 <= 0 || d1 <= 0 || d0 > (1 << 24) || d1 > (1 << 24)) return false;
    out_O = static_cast<uint32_t>(d0);
    if (mit->second.dtype == DType::U32) {
        int64_t inferred_K = d1 * 8;
        auto sit = wmap.find(prefix + ".scales");
        if (sit != wmap.end()) {
            if (const RawShard* ssh = pool.get(sit->second)) {
                auto smit = ssh->metas.find(prefix + ".scales");
                if (smit != ssh->metas.end() && smit->second.shape.size() == 2 &&
                    smit->second.shape[0] == d0 && smit->second.shape[1] > 0) {
                    const int64_t g = smit->second.shape[1];
                    if (d1 * 4 == g * 64) inferred_K = d1 * 4;
                    else if (d1 * 8 == g * 64) inferred_K = d1 * 8;
                }
            }
        }
        out_K = static_cast<uint32_t>(inferred_K);
    } else {
        out_K = static_cast<uint32_t>(d1);
    }
    return true;
}

std::string linear_meta_string(const std::string& canon_model_dir, const std::string& model_fp, const std::string& fmt,
                               int rows, const std::vector<AneLinearPack>& packs) {
    uint64_t h = 14695981039346656037ull;
    for (const auto& p : packs) {
        h = fnv1a_update(h, p.name.data(), p.name.size());
        for (const auto& t : p.tensors) h = fnv1a_update(h, t.data(), t.size());
        h = fnv1a_update(h, &p.in, sizeof(p.in));
        if (p.kind != AnePackKind::Linear) {
            const uint8_t k = static_cast<uint8_t>(p.kind);
            h = fnv1a_update(h, &k, sizeof(k));
            h = fnv1a_update(h, &p.mid, sizeof(p.mid));
        }
    }
    char hb[24];
    std::snprintf(hb, sizeof(hb), "%016llx", static_cast<unsigned long long>(h));
    std::ostringstream oss;
    oss << "v=1|kind=linear|model=" << canon_model_dir << "|fp=" << model_fp << "|fmt=" << fmt << "|rows=" << rows
        << "|packs=" << packs.size() << "|plan=" << hb;
    if (fmt == "w8a8") oss << "|fwht=1";
    oss << "\n";
    return oss.str();
}

inline uint32_t ane_hadamard_block_for(uint32_t dim) noexcept {
    if (dim > 0u && (dim % 128u) == 0u) return 128u;
    if (dim > 0u && (dim % 64u) == 0u) return 64u;
    return 0u;
}

inline float ane_hadamard_inv_scale_f32(uint32_t B) noexcept {
    const float raw = 1.0f / std::sqrt(static_cast<float>(B));
    const float h_ane = f16_bits_to_f32(f32_to_f16_bits(raw));
    return static_cast<float>(1.0 / (static_cast<double>(B) * static_cast<double>(h_ane)));
}

std::vector<uint16_t> make_hadamard_fp16_blob(uint32_t B) {
    const float raw = 1.0f / std::sqrt(static_cast<float>(B));
    const uint16_t pos = f32_to_f16_bits( raw);
    const uint16_t neg = f32_to_f16_bits(-raw);
    std::vector<uint16_t> w(static_cast<size_t>(B) * B);
    for (uint32_t r = 0u; r < B; ++r) {
        uint16_t* row = w.data() + static_cast<size_t>(r) * B;
        for (uint32_t c = 0u; c < B; ++c) {
            row[c] = (__builtin_popcount(r & c) & 1) ? neg : pos;
        }
    }
    return w;
}

void fwht_row_strided_f32(float* x, uint32_t n, uint32_t blk, float scale) noexcept {
    if (!x || blk == 0u || (blk & (blk - 1u)) != 0u || (n % blk) != 0u) return;
    const uint32_t G = n / blk;
    for (uint32_t h = 1u; h < blk; h <<= 1u) {
        const uint32_t step = h << 1u;
        for (uint32_t i = 0u; i < blk; i += step) {
            for (uint32_t j = 0u; j < h; ++j) {
                float* pa = x + static_cast<size_t>(i + j) * G;
                float* pb = x + static_cast<size_t>(i + j + h) * G;
                for (uint32_t g = 0u; g < G; ++g) {
                    const float a = pa[g];
                    const float b = pb[g];
                    pa[g] = a + b;
                    pb[g] = a - b;
                }
            }
        }
    }
    for (uint32_t i = 0u; i < n; ++i) x[i] *= scale;
}

// Encodes one or more stacked weight matrices of shape [O, K] (or column slice [k_start, k_start + k_len)) into f16 or
// per-row i8 (+ f16 scales, plus optional int8 zero-point offsets for W8A8 and strided block FWHT rotation) blobs.
bool encode_linear_blobs(const ShardPool& pool, const std::unordered_map<std::string, std::string>& wmap,
                         const std::vector<std::string>& tensors, uint32_t O, uint32_t K, bool is_f16,
                         bool emit_zero_offset, WorkerScratch& ws, BlobWriter& bw,
                         uint64_t& d_off, uint64_t& o_off, uint64_t& s_off, std::string& err,
                         uint32_t k_start = 0u, uint32_t k_len = 0u,
                         uint32_t fwht_blk = 0u) {
    if (k_len == 0u) k_len = K;
    if (k_start > K || k_len > K - k_start) {
        err = "column slice [" + std::to_string(k_start) + ", +" + std::to_string(k_len) + ") exceeds K=" + std::to_string(K);
        return false;
    }
    const bool do_fwht = !is_f16 && fwht_blk > 0u && (k_len % fwht_blk) == 0u;
    const float fh_scale = do_fwht ? ane_hadamard_inv_scale_f32(fwht_blk) : 0.0f;
    std::vector<RawWeightRef> refs(tensors.size());
    uint64_t total_O = 0;
    for (size_t t = 0; t < tensors.size(); ++t) {
        uint32_t o = 0, k = 0;
        if (!weight_shape(pool, wmap, tensors[t], o, k) || k != K ||
            !resolve_weight_ref(pool, wmap, tensors[t], o, k, refs[t])) {
            err = "cannot read " + tensors[t] + " as a [*, " + std::to_string(K) + "] weight";
            return false;
        }
        total_O += o;
    }
    if (total_O != O) {
        err = "row count mismatch (got " + std::to_string(total_O) + ", expected " + std::to_string(O) + ")";
        return false;
    }
    std::vector<uint8_t> data(is_f16 ? size_t(O) * k_len * 2u : size_t(O) * k_len);
    std::vector<uint16_t> scale(is_f16 ? 0u : O);
    ws.row_f32.resize(k_len);
    uint32_t r_out = 0;
    for (const RawWeightRef& ref : refs) {
        for (uint32_t r = 0; r < ref.O; ++r, ++r_out) {
            float mn = 0.0f, mx = 0.0f;
            dequant_row_slice(ref, r, k_start, k_len, ws.row_f32.data(), mn, mx);
            if (is_f16) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(data.data()) + size_t(r_out) * k_len;
                for (uint32_t k = 0; k < k_len; ++k) dst[k] = f32_to_f16_bits(ws.row_f32[k]);
            } else {
                float amax = 0.0f;
                if (do_fwht) {
                    fwht_row_strided_f32(ws.row_f32.data(), k_len, fwht_blk, fh_scale);
                    for (uint32_t k = 0; k < k_len; ++k) amax = std::max(amax, std::fabs(ws.row_f32[k]));
                } else {
                    amax = std::max(std::fabs(mn), std::fabs(mx));
                }
                const uint16_t sh = scale_to_f16_bits(amax > 0.0f ? amax / 127.0f : 6.103515625e-5f);
                const float inv = 1.0f / f16_bits_to_scale(sh);
                scale[r_out] = sh;
                int8_t* dst = reinterpret_cast<int8_t*>(data.data()) + size_t(r_out) * k_len;
                for (uint32_t k = 0; k < k_len; ++k)
                    dst[k] = static_cast<int8_t>(std::clamp(std::nearbyintf(ws.row_f32[k] * inv), -127.0f, 127.0f));
            }
        }
    }
    if (r_out != O) {
        err = "row count mismatch";
        return false;
    }
    constexpr uint32_t kDTypeInt8 = 4u;   // MIL blob storage type
    d_off = bw.add_blob(is_f16 ? BlobWriter::kDTypeFP16 : kDTypeInt8, data.data(), data.size());
    if (!is_f16 && emit_zero_offset) {
        std::vector<int8_t> zeros(O, 0);
        o_off = bw.add_blob(kDTypeInt8, zeros.data(), zeros.size());
    } else {
        o_off = 0u;
    }
    s_off = is_f16 ? 0u : bw.add_blob(BlobWriter::kDTypeFP16, scale.data(), scale.size() * 2u);
    return true;
}

// Writes one pack bundle: model.mil, weights/weight.bin and coremldata.bin, installed by an atomic rename.
bool build_one_linear_pack(const ShardPool& pool, const std::unordered_map<std::string, std::string>& wmap,
                           const AneLinearPack& pk, const std::string& out_dir, const std::string& fmt, int rows,
                           WorkerScratch& ws, std::string& err) {
    const uint32_t K = pk.in, O = pk.out;
    const bool is_f16  = (fmt == "f16");
    const bool is_w8a8 = (fmt == "w8a8");
    auto sh4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        return "[" + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + ", " + std::to_string(d) + "]";
    };
    auto blob = [](uint64_t off) {
        return "BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(off) + "))";
    };
    auto emit_w = [&](std::ostringstream& mil, const std::string& var, uint32_t rows_o, uint32_t cols_k,
                      uint64_t doff, uint64_t ooff, uint64_t soff) {
        const std::string ws_sh = sh4(rows_o, cols_k, 1, 1), ps_sh = sh4(rows_o, 1, 1, 1);
        if (is_f16) {
            mil << "            tensor<fp16, " << ws_sh << "> " << var << " = const()[name = string(\"" << var << "\"), val = tensor<fp16, " << ws_sh
                << ">(" << blob(doff) << ")];\n";
        } else if (is_w8a8) {
            // CoreML requires an explicit int8 zero-point offset tensor to dispatch onto the M4 h16g 28-TOPS INT8 MAC pipe.
            mil << "            tensor<fp16, " << ws_sh << "> " << var << " = constexpr_blockwise_shift_scale(data = tensor<int8, " << ws_sh
                << ">(" << blob(doff) << "), offset = tensor<int8, " << ps_sh << ">(" << blob(ooff)
                << "), scale = tensor<fp16, " << ps_sh << ">(" << blob(soff) << "))[name = string(\"" << var << "\")];\n";
        } else {
            mil << "            tensor<fp16, " << ws_sh << "> " << var << " = constexpr_blockwise_shift_scale(data = tensor<int8, " << ws_sh
                << ">(" << blob(doff) << "), scale = tensor<fp16, " << ps_sh << ">(" << blob(soff) << "))[name = string(\"" << var << "\")];\n";
        }
    };
    auto emit_dyn_q8 = [&](std::ostringstream& mil, const std::string& pfx, const std::string& in_var,
                           const std::string& t_sh, const std::string& r_sh) {
        mil << "            tensor<fp16, " << t_sh << "> " << pfx << "_hi = minimum(x = " << in_var << ", y = f16_max_c)[name = string(\"" << pfx << "_hi\")];\n"
            << "            tensor<fp16, " << t_sh << "> " << pfx << "_cl = maximum(x = " << pfx << "_hi, y = f16_min_c)[name = string(\"" << pfx << "_cl\")];\n"
            << "            tensor<fp16, " << t_sh << "> " << pfx << "_abs = abs(x = " << pfx << "_cl)[name = string(\"" << pfx << "_abs\")];\n"
            << "            tensor<fp16, " << r_sh << "> " << pfx << "_max0 = reduce_max(axes = ax_c, keep_dims = kd_t, x = " << pfx << "_abs)[name = string(\"" << pfx << "_max0\")];\n"
            << "            tensor<fp16, " << r_sh << "> " << pfx << "_max = maximum(x = " << pfx << "_max0, y = eps_c)[name = string(\"" << pfx << "_max\")];\n"
            << "            tensor<fp16, " << t_sh << "> " << pfx << "_unit = real_div(x = " << pfx << "_cl, y = " << pfx << "_max)[name = string(\"" << pfx << "_unit\")];\n"
            << "            tensor<int8, " << t_sh << "> " << pfx << "q = quantize(input = " << pfx << "_unit, output_dtype = q8_dt, scale = q8_sc)[name = string(\"" << pfx << "q\")];\n"
            << "            tensor<fp16, " << t_sh << "> " << pfx << "dq = dequantize(input = " << pfx << "q, scale = q8_sc)[name = string(\"" << pfx << "dq\")];\n";
    };

    auto emit_hadamard_rot = [&](std::ostringstream& mil, const std::string& pfx, const std::string& in_var,
                                 const std::string& out_var, uint32_t dim, uint32_t B,
                                 const std::string& hw_var, const std::string& sh_s_var, const std::string& sh_d_var) {
        const std::string s_sh = sh4(1, B, dim / B, uint32_t(rows));
        const std::string d_sh = sh4(1, dim, 1, uint32_t(rows));
        mil << "            tensor<fp16, " << s_sh << "> " << pfx << "_r0 = reshape(shape = " << sh_s_var << ", x = " << in_var << ")[name = string(\"" << pfx << "_r0\")];\n"
            << "            tensor<fp16, " << s_sh << "> " << pfx << "_r1 = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
            << "pad_type = conv_pad_type, strides = conv_strides, weight = " << hw_var << ", x = " << pfx << "_r0)[name = string(\"" << pfx << "_r1\")];\n"
            << "            tensor<fp16, " << d_sh << "> " << out_var << " = reshape(shape = " << sh_d_var << ", x = " << pfx << "_r1)[name = string(\"" << out_var << "\")];\n";
    };

    const std::string x_sh = sh4(1, K, 1, uint32_t(rows));
    const std::string o_sh = sh4(1, O, 1, uint32_t(rows));
    const std::string r_sh = sh4(1, 1, 1, uint32_t(rows));

    ws.bw.reset();
    std::ostringstream mil;
    mil << "program(1.3)\n"
        << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3600.16.1\"}, {\"coremlc-version\", \"3600.25.2\"}})]\n"
        << "{\n"
        << "    func main<ios18>(tensor<fp16, " << x_sh << "> x) {\n"
        << "            tensor<int32, [2]> conv_strides = const()[name = string(\"conv_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
        << "            tensor<int32, [2]> conv_dilations = const()[name = string(\"conv_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
        << "            tensor<int32, [4]> conv_pad = const()[name = string(\"conv_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        << "            string conv_pad_type = const()[name = string(\"conv_pad_type\"), val = string(\"valid\")];\n"
        << "            int32 conv_groups = const()[name = string(\"conv_groups\"), val = int32(1)];\n";
    if (is_w8a8) {
        mil << "            fp16 q8_sc = const()[name = string(\"q8_sc\"), val = fp16(0x1.02p-7)];\n"
            << "            string q8_dt = const()[name = string(\"q8_dt\"), val = string(\"int8\")];\n"
            << "            tensor<int32, [1]> ax_c = const()[name = string(\"ax_c\"), val = tensor<int32, [1]>([1])];\n"
            << "            bool kd_t = const()[name = string(\"kd_t\"), val = bool(true)];\n"
            << "            fp16 eps_c = const()[name = string(\"eps_c\"), val = fp16(0x1.0p-14)];\n"
            << "            fp16 f16_max_c = const()[name = string(\"f16_max_c\"), val = fp16(65504.0)];\n"
            << "            fp16 f16_min_c = const()[name = string(\"f16_min_c\"), val = fp16(-65504.0)];\n";
    }

    if (pk.kind == AnePackKind::SwigluMlp) {
        const uint32_t M = pk.mid;
        const uint32_t Bx = is_w8a8 ? ane_hadamard_block_for(K) : 0u;
        const uint32_t Bm = is_w8a8 ? ane_hadamard_block_for(M) : 0u;
        uint64_t gd = 0, go = 0, gs = 0, ud = 0, uo = 0, us = 0, dd = 0, do_ = 0, ds = 0;
        if (!encode_linear_blobs(pool, wmap, {pk.tensors[0]}, M, K, is_f16, is_w8a8, ws, ws.bw, gd, go, gs, err, 0u, 0u, Bx) ||
            !encode_linear_blobs(pool, wmap, {pk.tensors[1]}, M, K, is_f16, is_w8a8, ws, ws.bw, ud, uo, us, err, 0u, 0u, Bx) ||
            !encode_linear_blobs(pool, wmap, {pk.tensors[2]}, O, M, is_f16, is_w8a8, ws, ws.bw, dd, do_, ds, err, 0u, 0u, Bm)) {
            err = "pack " + pk.name + ": " + err;
            return false;
        }
        uint64_t hx_off = 0, hm_off = 0;
        if (Bx > 0u) {
            const auto hx = make_hadamard_fp16_blob(Bx);
            hx_off = ws.bw.add_blob(BlobWriter::kDTypeFP16, hx.data(), hx.size() * 2u);
            mil << "            tensor<int32, [4]> sh_xs = const()[name = string(\"sh_xs\"), val = tensor<int32, [4]>([1, " << Bx << ", " << (K / Bx) << ", " << rows << "])];\n"
                << "            tensor<int32, [4]> sh_xd = const()[name = string(\"sh_xd\"), val = tensor<int32, [4]>([1, " << K << ", 1, " << rows << "])];\n"
                << "            tensor<fp16, " << sh4(Bx, Bx, 1, 1) << "> h_wx = const()[name = string(\"h_wx\"), val = tensor<fp16, " << sh4(Bx, Bx, 1, 1) << ">(" << blob(hx_off) << ")];\n";
        }
        if (Bm > 0u) {
            mil << "            tensor<int32, [4]> sh_ms = const()[name = string(\"sh_ms\"), val = tensor<int32, [4]>([1, " << Bm << ", " << (M / Bm) << ", " << rows << "])];\n"
                << "            tensor<int32, [4]> sh_md = const()[name = string(\"sh_md\"), val = tensor<int32, [4]>([1, " << M << ", 1, " << rows << "])];\n";
            if (Bm != Bx) {
                const auto hm = make_hadamard_fp16_blob(Bm);
                hm_off = ws.bw.add_blob(BlobWriter::kDTypeFP16, hm.data(), hm.size() * 2u);
                mil << "            tensor<fp16, " << sh4(Bm, Bm, 1, 1) << "> h_wm = const()[name = string(\"h_wm\"), val = tensor<fp16, " << sh4(Bm, Bm, 1, 1) << ">(" << blob(hm_off) << ")];\n";
            }
        }
        emit_w(mil, "w_gate", M, K, gd, go, gs);
        emit_w(mil, "w_up", M, K, ud, uo, us);
        emit_w(mil, "w_down", O, M, dd, do_, ds);
        const std::string m_sh = sh4(1, M, 1, uint32_t(rows));
        if (is_w8a8) {
            mil << "            fp16 neg1_c = const()[name = string(\"neg1_c\"), val = fp16(-1.0)];\n"
                << "            fp16 one_c = const()[name = string(\"one_c\"), val = fp16(1.0)];\n"
                << "            fp16 neg11_c = const()[name = string(\"neg11_c\"), val = fp16(-11.0)];\n";
            std::string x_in = "x";
            if (Bx > 0u) {
                emit_hadamard_rot(mil, "xh", "x", "xh", K, Bx, "h_wx", "sh_xs", "sh_xd");
                x_in = "xh";
            }
            emit_dyn_q8(mil, "x", x_in, x_sh, r_sh);
            mil << "            tensor<fp16, " << m_sh << "> g0 = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
                << "pad_type = conv_pad_type, strides = conv_strides, weight = w_gate, x = xdq)[name = string(\"g0\")];\n"
                << "            tensor<fp16, " << m_sh << "> u0 = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
                << "pad_type = conv_pad_type, strides = conv_strides, weight = w_up, x = xdq)[name = string(\"u0\")];\n"
                << "            tensor<fp16, " << m_sh << "> g = mul(x = g0, y = x_max)[name = string(\"g\")];\n"
                << "            tensor<fp16, " << m_sh << "> ghi = minimum(x = g, y = f16_max_c)[name = string(\"ghi\")];\n"
                << "            tensor<fp16, " << m_sh << "> gcl = maximum(x = ghi, y = neg11_c)[name = string(\"gcl\")];\n"
                << "            tensor<fp16, " << m_sh << "> ng = mul(x = gcl, y = neg1_c)[name = string(\"ng\")];\n"
                << "            tensor<fp16, " << m_sh << "> eg = exp(x = ng)[name = string(\"eg\")];\n"
                << "            tensor<fp16, " << m_sh << "> dn = add(x = eg, y = one_c)[name = string(\"dn\")];\n"
                << "            tensor<fp16, " << m_sh << "> s = real_div(x = gcl, y = dn)[name = string(\"s\")];\n"
                << "            tensor<fp16, " << m_sh << "> uhi = minimum(x = u0, y = f16_max_c)[name = string(\"uhi\")];\n"
                << "            tensor<fp16, " << m_sh << "> ucl = maximum(x = uhi, y = f16_min_c)[name = string(\"ucl\")];\n"
                << "            tensor<fp16, " << m_sh << "> act0 = mul(x = s, y = ucl)[name = string(\"act0\")];\n";
            std::string act_in = "act0";
            if (Bm > 0u) {
                mil << "            tensor<fp16, " << m_sh << "> act0_hi = minimum(x = act0, y = f16_max_c)[name = string(\"act0_hi\")];\n"
                    << "            tensor<fp16, " << m_sh << "> act0_cl = maximum(x = act0_hi, y = f16_min_c)[name = string(\"act0_cl\")];\n";
                emit_hadamard_rot(mil, "ah", "act0_cl", "acth", M, Bm, (Bm == Bx) ? "h_wx" : "h_wm", "sh_ms", "sh_md");
                act_in = "acth";
            }
            emit_dyn_q8(mil, "a", act_in, m_sh, r_sh);
            mil << "            tensor<fp16, " << o_sh << "> y0 = conv(dilations = conv_dilations, groups = conv_groups, "
                << "pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = w_down, x = adq)[name = string(\"y0\")];\n"
                << "            tensor<fp16, " << o_sh << "> y1 = mul(x = y0, y = a_max)[name = string(\"y1\")];\n"
                << "            tensor<fp16, " << o_sh << "> y = mul(x = y1, y = x_max)[name = string(\"y\")];\n"
                << "        } -> (y);\n"
                << "}\n";
        } else {
            mil << "            tensor<fp16, " << m_sh << "> g = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
                << "pad_type = conv_pad_type, strides = conv_strides, weight = w_gate, x = x)[name = string(\"g\")];\n"
                << "            tensor<fp16, " << m_sh << "> u = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
                << "pad_type = conv_pad_type, strides = conv_strides, weight = w_up, x = x)[name = string(\"u\")];\n"
                << "            tensor<fp16, " << m_sh << "> s = silu(x = g)[name = string(\"s\")];\n"
                << "            tensor<fp16, " << m_sh << "> act = mul(x = s, y = u)[name = string(\"act\")];\n"
                << "            tensor<fp16, " << o_sh << "> y = conv(dilations = conv_dilations, groups = conv_groups, "
                << "pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = w_down, x = act)[name = string(\"y\")];\n"
                << "        } -> (y);\n"
                << "}\n";
        }
    } else if (!is_w8a8 && K == 4096u) {
        // Split K=4096 into two 2048-channel convs to avoid the M4 ANE power-of-2 SRAM bank-conflict cliff for f16/i8.
        uint64_t d0 = 0, o0 = 0, s0 = 0, d1 = 0, o1 = 0, s1 = 0;
        if (!encode_linear_blobs(pool, wmap, pk.tensors, O, K, is_f16, false, ws, ws.bw, d0, o0, s0, err, 0u, 2048u) ||
            !encode_linear_blobs(pool, wmap, pk.tensors, O, K, is_f16, false, ws, ws.bw, d1, o1, s1, err, 2048u, 2048u)) {
            err = "pack " + pk.name + ": " + err;
            return false;
        }
        emit_w(mil, "w0", O, 2048u, d0, o0, s0);
        emit_w(mil, "w1", O, 2048u, d1, o1, s1);
        const std::string h_sh = sh4(1, 2048u, 1, uint32_t(rows));
        mil << "            tensor<int32, [4]> b0 = const()[name = string(\"b0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            << "            tensor<int32, [4]> b1 = const()[name = string(\"b1\"), val = tensor<int32, [4]>([0, 2048, 0, 0])];\n"
            << "            tensor<int32, [4]> sz = const()[name = string(\"sz\"), val = tensor<int32, [4]>([1, 2048, 1, " << rows << "])];\n"
            << "            tensor<fp16, " << h_sh << "> x0 = slice_by_size(x = x, begin = b0, size = sz)[name = string(\"x0\")];\n"
            << "            tensor<fp16, " << h_sh << "> x1 = slice_by_size(x = x, begin = b1, size = sz)[name = string(\"x1\")];\n"
            << "            tensor<fp16, " << o_sh << "> y0 = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
            << "pad_type = conv_pad_type, strides = conv_strides, weight = w0, x = x0)[name = string(\"y0\")];\n"
            << "            tensor<fp16, " << o_sh << "> y1 = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
            << "pad_type = conv_pad_type, strides = conv_strides, weight = w1, x = x1)[name = string(\"y1\")];\n"
            << "            tensor<fp16, " << o_sh << "> y = add(x = y0, y = y1)[name = string(\"y\")];\n"
            << "        } -> (y);\n"
            << "}\n";
    } else {
        const uint32_t Bx = is_w8a8 ? ane_hadamard_block_for(K) : 0u;
        uint64_t d_off = 0, o_off = 0, s_off = 0;
        if (!encode_linear_blobs(pool, wmap, pk.tensors, O, K, is_f16, is_w8a8, ws, ws.bw, d_off, o_off, s_off, err, 0u, 0u, Bx)) {
            err = "pack " + pk.name + ": " + err;
            return false;
        }
        if (Bx > 0u) {
            const auto hx = make_hadamard_fp16_blob(Bx);
            const uint64_t hx_off = ws.bw.add_blob(BlobWriter::kDTypeFP16, hx.data(), hx.size() * 2u);
            mil << "            tensor<int32, [4]> sh_xs = const()[name = string(\"sh_xs\"), val = tensor<int32, [4]>([1, " << Bx << ", " << (K / Bx) << ", " << rows << "])];\n"
                << "            tensor<int32, [4]> sh_xd = const()[name = string(\"sh_xd\"), val = tensor<int32, [4]>([1, " << K << ", 1, " << rows << "])];\n"
                << "            tensor<fp16, " << sh4(Bx, Bx, 1, 1) << "> h_wx = const()[name = string(\"h_wx\"), val = tensor<fp16, " << sh4(Bx, Bx, 1, 1) << ">(" << blob(hx_off) << ")];\n";
        }
        emit_w(mil, "linear_0_weight", O, K, d_off, o_off, s_off);
        if (is_w8a8) {
            // ANE-native H_128/H_64 1x1 conv (32KB/8KB SRAM) before dynamic INT8 quant keeps 28-TOPS INT8 MAC fusion intact.
            std::string x_in = "x";
            if (Bx > 0u) {
                emit_hadamard_rot(mil, "xh", "x", "xh", K, Bx, "h_wx", "sh_xs", "sh_xd");
                x_in = "xh";
            }
            emit_dyn_q8(mil, "x", x_in, x_sh, r_sh);
            mil << "            tensor<fp16, " << o_sh << "> y0 = conv(dilations = conv_dilations, groups = conv_groups, "
                << "pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = linear_0_weight, x = xdq)[name = string(\"y0\")];\n"
                << "            tensor<fp16, " << o_sh << "> y = mul(x = y0, y = x_max)[name = string(\"y\")];\n"
                << "        } -> (y);\n"
                << "}\n";
        } else {
            mil << "            tensor<fp16, " << o_sh << "> y = conv(dilations = conv_dilations, groups = conv_groups, "
                << "pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = linear_0_weight, x = x)[name = string(\"y\")];\n"
                << "        } -> (y);\n"
                << "}\n";
        }
    }

    // coremldata.bin: input x [1, K, 1, rows], output y [1, O, 1, rows].
    const std::vector<uint8_t> cmd = make_coremldata_bin_io("x", {1, K, 1, rows}, "y", {1, O, 1, rows});

    const std::string mlc = out_dir + "/" + pk.name + "_" + fmt + ".mlmodelc";
    const std::string uniq = std::to_string(static_cast<long long>(::getpid())) + "." +
                             std::to_string(g_tmp_seq.fetch_add(1, std::memory_order_relaxed));
    const std::string tmp = mlc + ".tmp." + uniq, bak = mlc + ".bak." + uniq;
    struct LinearTmpGuard {
        std::string tmp_dir;
        bool armed = true;
        ~LinearTmpGuard() {
            if (!armed) return;
            std::error_code ec_g;
            fs::remove_all(tmp_dir, ec_g);
        }
    } tmp_guard{tmp, true};
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp + "/weights", ec);
    if (ec) { err = "cannot create " + tmp; return false; }
    const std::string ms = mil.str();
    std::string sum;
    if (!write_bytes_fd(tmp + "/coremldata.bin", cmd.data(), cmd.size()) || !write_bytes_fd(tmp + "/model.mil", ms.data(), ms.size()) ||
        !ws.bw.write_to(tmp + "/weights/weight.bin") || !linear_bundle_sum(tmp, sum) ||
        !write_bytes_fd(tmp + "/mometal.sum", sum.data(), sum.size())) {
        err = "cannot write " + tmp;
        return false;
    }
    bool had_old = false;
    if (fs::exists(mlc, ec)) {
        fs::rename(mlc, bak, ec);
        if (ec) { err = "cannot move " + mlc + " aside"; return false; }
        had_old = true;
    }
    fs::rename(tmp, mlc, ec);
    if (ec) {
        std::error_code ec2;
        if (had_old) fs::rename(bak, mlc, ec2);
        err = "cannot install " + mlc;
        return false;
    }
    tmp_guard.armed = false;
    if (had_old) fs::remove_all(bak, ec);
    return true;
}

// why (optional): what is wrong when it returns false.
bool linear_bundle_present(const std::string& dir, const AneLinearPack& p, const std::string& fmt, std::string* why = nullptr) {
    const std::string mlc = dir + "/" + p.name + "_" + fmt + ".mlmodelc";
    std::error_code ec;
    const uint64_t bpe = (fmt == "f16" ? 2u : 1u);
    const uint64_t min_w = (p.kind == AnePackKind::SwigluMlp)
                               ? (2ull * p.mid * p.in + uint64_t(p.out) * p.mid) * bpe
                               : uint64_t(p.out) * p.in * bpe;
    auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    if (!fs::is_regular_file(mlc + "/model.mil", ec) || !fs::is_regular_file(mlc + "/coremldata.bin", ec))
        return no("missing bundle files in " + mlc);
    const auto sz = fs::file_size(mlc + "/weights/weight.bin", ec);
    if (ec || sz < min_w) return no("missing or truncated " + mlc + "/weights/weight.bin");
    return ane_linear_bundle_check(mlc, why);
}

// Fills in each pack's `out` (and `mid` for SwigluMlp) from the weight shapes.
bool resolve_pack_shapes(const std::string& model_dir, std::vector<AneLinearPack>& packs, ShardPool& pool,
                         const std::unordered_map<std::string, std::string>& wmap, std::string& err) {
    std::vector<std::string> all;
    for (const auto& p : packs) all.insert(all.end(), p.tensors.begin(), p.tensors.end());
    if (!pool.load_tensors(model_dir, wmap, all)) { err = "cannot open the safetensors shards"; return false; }
    for (auto& p : packs) {
        if (p.kind == AnePackKind::SwigluMlp) {
            if (p.tensors.size() != 3) { err = "pack " + p.name + ": SwigluMlp needs 3 tensors"; return false; }
            uint32_t go = 0, gk = 0, uo = 0, uk = 0, do_ = 0, dk = 0;
            if (!weight_shape(pool, wmap, p.tensors[0], go, gk) || !weight_shape(pool, wmap, p.tensors[1], uo, uk) ||
                !weight_shape(pool, wmap, p.tensors[2], do_, dk)) {
                err = "pack " + p.name + ": missing SwigluMlp weight";
                return false;
            }
            if (gk != uk || go != uo || dk != go || gk % 64u != 0u || go % 64u != 0u || do_ == 0) {
                err = "pack " + p.name + ": unsupported SwigluMlp shape";
                return false;
            }
            p.in = gk;
            p.mid = go;
            p.out = do_;
            continue;
        }
        uint64_t total_out = 0;
        for (const auto& t : p.tensors) {
            uint32_t o = 0, k = 0;
            if (!weight_shape(pool, wmap, t, o, k)) { err = "missing weight " + t; return false; }
            if (p.in == 0) p.in = k;
            if (k != p.in) { err = "pack " + p.name + ": " + t + " has " + std::to_string(k) + " inputs, expected " + std::to_string(p.in); return false; }
            total_out += o;
            if (total_out > std::numeric_limits<uint32_t>::max()) {
                err = "pack " + p.name + ": stacked output channels overflow uint32";
                return false;
            }
        }
        p.out = static_cast<uint32_t>(total_out);
        if (p.out == 0 || p.in % 64u != 0u) { err = "pack " + p.name + ": unsupported shape"; return false; }
    }
    return true;
}

}  // namespace

bool is_ane_linear_format(const std::string& f) { return f == "f16" || f == "i8" || f == "w8a8"; }

std::vector<AneLinearPack> qwen4_ane_linear_packs(const std::string& model_dir) {
    std::vector<AneLinearPack> packs;
    Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const std::string mt = cfg["model_type"].is_string() ? cfg["model_type"].as_string() : "";
    if (mt != "qwen4_moe" && mt != "qwen4_moe_text") return packs;
    const auto wmap = read_weight_map(model_dir);
    const std::string lp = (wmap.count("language_model.model.layers.0.linear_attn.in_proj_qkv.weight") ||
                            wmap.count("language_model.model.layers.0.self_attn.q_proj.weight"))
                               ? "language_model."
                               : "";
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    const int n = static_cast<int>(tc["num_hidden_layers"].as_int(0));
    const Json::Array& lt = tc["layer_types"].as_array();
    const int interval = static_cast<int>(tc.contains("full_attention_interval") ? tc["full_attention_interval"].as_int(4) : 4);
    for (int i = 0; i < n; ++i) {
        bool attn = ((i + 1) % std::max(1, interval)) == 0;
        if (static_cast<int>(lt.size()) == n) {
            const std::string& t = lt[static_cast<size_t>(i)].as_string();
            attn = (t == "full_attention" || t == "indexed_attention");
        }
        const std::string p = lp + "model.layers." + std::to_string(i);
        AneLinearPack in;
        in.name = "L" + std::to_string(i) + "_in";
        if (attn) {
            in.tensors = {p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"};
            const std::string idx_t = p + ".self_attn.indexer.index_qk_proj";
            if (wmap.count(idx_t + ".weight")) in.tensors.push_back(idx_t);
        } else {
            in.tensors = {p + ".linear_attn.in_proj_qkv", p + ".linear_attn.in_proj_z"};
        }
        packs.push_back(std::move(in));

        const std::string out_t = attn ? (p + ".self_attn.o_proj") : (p + ".linear_attn.out_proj");
        if (wmap.count(out_t + ".weight")) {
            AneLinearPack op;
            op.name = "L" + std::to_string(i) + "_out";
            op.tensors = {out_t};
            packs.push_back(std::move(op));
        }

        const std::string sh_g = p + ".mlp.shared_expert.gate_proj";
        if (wmap.count(sh_g + ".weight")) {
            AneLinearPack sh;
            sh.name = "L" + std::to_string(i) + "_sh";
            sh.kind = AnePackKind::SwigluMlp;
            sh.tensors = {sh_g, p + ".mlp.shared_expert.up_proj", p + ".mlp.shared_expert.down_proj"};
            packs.push_back(std::move(sh));
        }
    }
    return packs;
}

uint64_t qwen4_ane_linear_pack_bytes(const std::string& model_dir, const std::string& format) {
    try {
        std::vector<AneLinearPack> packs = qwen4_ane_linear_packs(model_dir);
        if (packs.empty() || !is_ane_linear_format(format)) return 0;
        const auto wmap = read_weight_map(model_dir);
        ShardPool pool;
        std::string err;
        if (!resolve_pack_shapes(model_dir, packs, pool, wmap, err)) return 0;
        uint64_t n = 0;
        const bool is_f16  = (format == "f16");
        const bool is_w8a8 = (format == "w8a8");
        const uint64_t meta_bpr = is_f16 ? 0u : (is_w8a8 ? 3u : 2u); // fp16 scale (2B) [+ int8 zero-point offset (1B)]
        for (const auto& p : packs) {
            if (p.kind == AnePackKind::SwigluMlp) {
                n += (2ull * p.mid * p.in + uint64_t(p.out) * p.mid) * (is_f16 ? 2u : 1u)
                   + (2ull * p.mid + p.out) * meta_bpr;
                if (is_w8a8) {
                    const uint64_t bx = ane_hadamard_block_for(p.in);
                    const uint64_t bm = ane_hadamard_block_for(p.mid);
                    n += bx * bx * 2ull;
                    if (bm != bx) n += bm * bm * 2ull;
                }
            } else {
                n += uint64_t(p.out) * p.in * (is_f16 ? 2u : 1u) + uint64_t(p.out) * meta_bpr;
                if (is_w8a8) {
                    const uint64_t bx = ane_hadamard_block_for(p.in);
                    n += bx * bx * 2ull;
                }
            }
        }
        return n;
    } catch (const std::exception&) {
        return 0;
    }
}

uint64_t qwen4_wired_weight_bytes(const std::string& model_dir) {
    try {
        const Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
        const std::string mt = cfg["model_type"].is_string() ? cfg["model_type"].as_string() : "";
        if (mt != "qwen4_moe" && mt != "qwen4_moe_text") return 0;
        const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
        std::vector<std::string> skip = {
            "model.vision_tower.", "model.visual.", "vision_tower.", "visual.",
            "language_model.model.vision_tower.", "language_model.model.visual.",
            "mtp.", "model.mtp.", "language_model.mtp.", "language_model.model.mtp.",
            "model.embed_tokens.", "language_model.model.embed_tokens.",
        };
        if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
            for (const Json& v : tc["ple_layer_ids"].as_array()) {
                const int l = static_cast<int>(v.as_int(0)) - 1;
                if (l >= 0) {
                    skip.push_back("model.layers." + std::to_string(l) + ".ple.ple_embedding.");
                    skip.push_back("language_model.model.layers." + std::to_string(l) + ".ple.ple_embedding.");
                }
            }
        }
        auto is_skipped = [&](const std::string& k) -> bool {
            for (const std::string& p : skip)
                if (k.size() >= p.size() && k.compare(0, p.size(), p) == 0) return true;
            return false;
        };
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
            if (ec) break;
            if (entry.path().extension() != ".safetensors") continue;
            std::error_code file_ec;
            if (!fs::is_regular_file(entry.path(), file_ec) || file_ec) continue;
            std::ifstream sf(entry.path(), std::ios::binary);
            if (!sf) continue;
            uint64_t hlen = 0;
            sf.read(reinterpret_cast<char*>(&hlen), 8);
            if (!sf || hlen == 0 || hlen > (64ull << 20)) continue;
            std::string hdr_s(static_cast<size_t>(hlen), '\0');
            sf.read(hdr_s.data(), static_cast<std::streamsize>(hlen));
            if (!sf) continue;
            const Json hdr = parse_json(hdr_s);
            if (!hdr.is_object()) continue;
            for (const auto& [k, info] : hdr.as_object()) {
                if (k == "__metadata__" || is_skipped(k)) continue;
                if (!info.is_object() || !info.contains("data_offsets")) continue;
                const Json& offs = info["data_offsets"];
                if (!offs.is_array() || offs.as_array().size() != 2) continue;
                const int64_t a = offs[0].as_int(-1), b = offs[1].as_int(-1);
                if (a >= 0 && b > a) total += static_cast<uint64_t>(b - a);
            }
        }
        const fs::path qtip_p = fs::path(model_dir) / "qtip_moe.bin";
        std::error_code qec;
        if (fs::is_regular_file(qtip_p, qec) && !qec) {
            const auto qsz = fs::file_size(qtip_p, qec);
            if (!qec) total += static_cast<uint64_t>(qsz);
        }
        return total;
    } catch (const std::exception&) {
        return 0;
    }
}

std::string default_ane_linear_dir(const std::string& model_dir, const std::string& format, int rows) {
    // The MLP cache path with a "lin-<format>" tag: <root>/<basename>-lin-<format>-r<rows>
    std::string d = default_ane_cache_dir(model_dir, "lin-" + format, rows);
    if (rows == 256) d += "-r256";
    return d;
}

bool verify_ane_linear_packs(const AneLinearBuildOptions& opts, const std::string& dir, std::string* out_reason) {
    auto fail = [&](const std::string& r) { if (out_reason) *out_reason = r; return false; };
    try {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return fail("pack directory missing");
        if (!is_ane_linear_format(opts.format)) return fail("unknown pack format " + opts.format);
        const auto wmap = read_weight_map(opts.model_dir);
        std::vector<AneLinearPack> packs = opts.packs;
        ShardPool pool;
        std::string err;
        if (!resolve_pack_shapes(opts.model_dir, packs, pool, wmap, err)) return fail(err);
        const std::string meta_path = dir + "/.ane_linear_meta_" + opts.format;
        std::ifstream mf(meta_path, std::ios::binary);
        if (!mf) return fail("missing .ane_linear_meta_" + opts.format);
        std::ostringstream ss;
        ss << mf.rdbuf();
        std::error_code ec_c;
        fs::path canon = fs::weakly_canonical(fs::path(opts.model_dir), ec_c);
        const std::string want = linear_meta_string(ec_c ? opts.model_dir : canon.string(), compute_model_fingerprint(opts.model_dir, wmap),
                                                    opts.format, opts.rows, packs);
        if (ss.str() != want) return fail("build metadata does not match the model, format or rows");
        const size_t np = packs.size();
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, np));
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::string first_why;
        std::vector<std::thread> th;
        th.reserve(nw);
        {
            ThreadJoinGuard guard{th, failed, true};
            for (size_t w = 0; w < nw; ++w) {
                th.emplace_back([&]() {
                    try {
                        for (size_t i; !failed.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < np;) {
                            std::string why;
                            if (!linear_bundle_present(dir, packs[i], opts.format, &why)) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (first_why.empty()) first_why = std::move(why);
                                return;
                            }
                        }
                    } catch (const std::exception& e) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (first_why.empty()) first_why = e.what();
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (first_why.empty()) first_why = "unknown exception verifying ANE linear pack";
                    }
                });
            }
            for (auto& t : th) t.join();
            th.clear();
            guard.dismiss();
        }
        if (failed.load()) return fail(first_why);
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

AneBuildResult build_ane_linear_packs(const AneLinearBuildOptions& opts_in) {
    const auto t0 = std::chrono::steady_clock::now();
    AneBuildResult res;
    try {
        AneLinearBuildOptions opts = opts_in;
        if (!is_ane_linear_format(opts.format)) {
            res.error = "Invalid linear pack format \"" + opts.format + "\" (expected f16, i8, or w8a8)";
            return res;
        }
        if (opts.rows < 64 || opts.rows > 512 || (opts.rows % 16) != 0) {
            res.error = "Invalid ANE rows for linear packs (expected a multiple of 16 in 64..512): " + std::to_string(opts.rows);
            return res;
        }
        if (opts.packs.empty()) {
            res.error = "No linear packs to build";
            return res;
        }
        const std::string out_dir = opts.out_dir.empty() ? default_ane_linear_dir(opts.model_dir, opts.format, opts.rows) : opts.out_dir;
        res.out_dir = out_dir;
        res.format = opts.format;
        res.tag = opts.format;
        res.total_layers = static_cast<int>(opts.packs.size());

        const auto wmap = read_weight_map(opts.model_dir);
        ShardPool pool;
        std::string err;
        if (!resolve_pack_shapes(opts.model_dir, opts.packs, pool, wmap, err)) {
            res.error = err;
            return res;
        }
        std::error_code ec;
        fs::create_directories(out_dir, ec);
        if (!fs::is_directory(out_dir)) {
            res.error = "Failed to create output directory: " + out_dir;
            return res;
        }
        AdvisoryFileLock lock;
        if (!lock.acquire(out_dir + "/.ane_build_lock_linear_" + opts.format)) {
            res.error = "Failed acquiring build lock in " + out_dir;
            return res;
        }
        cleanup_stale_tmp_entries(out_dir);

        std::error_code ec_c;
        fs::path canon = fs::weakly_canonical(fs::path(opts.model_dir), ec_c);
        const std::string meta = linear_meta_string(ec_c ? opts.model_dir : canon.string(), compute_model_fingerprint(opts.model_dir, wmap),
                                                    opts.format, opts.rows, opts.packs);
        const std::string meta_path = out_dir + "/.ane_linear_meta_" + opts.format;
        bool meta_match = false;
        {
            std::ifstream mf(meta_path, std::ios::binary);
            if (mf) {
                std::ostringstream ss;
                ss << mf.rdbuf();
                meta_match = (ss.str() == meta);
            }
        }
        std::vector<size_t> todo;
        for (size_t i = 0; i < opts.packs.size(); ++i)
            if (!meta_match || !linear_bundle_present(out_dir, opts.packs[i], opts.format)) todo.push_back(i);
        res.cached_layers = static_cast<int>(opts.packs.size() - todo.size());
        if (todo.empty()) {
            res.ok = true;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        fs::remove(meta_path, ec);

        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        const int n_workers = std::max(1, std::min<int>(opts.workers > 0 ? opts.workers : std::min(12, std::max(4, hw)),
                                                        static_cast<int>(todo.size())));
        std::fprintf(stderr, "[ane-build] linear packs | format=%s | rows=%d | workers=%d | building %zu/%zu packs -> %s\n",
                     opts.format.c_str(), opts.rows, n_workers, todo.size(), opts.packs.size(), out_dir.c_str());
        std::atomic<size_t> next{0};
        std::atomic<int> done{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::string err_msg;
        std::vector<std::thread> threads;
        {
            ThreadJoinGuard guard{threads, failed, true};
            for (int w = 0; w < n_workers; ++w) {
                threads.emplace_back([&]() {
                    try {
                        WorkerScratch ws;
                        while (!failed.load(std::memory_order_relaxed) &&
                               !(opts.cancel && opts.cancel->load(std::memory_order_relaxed))) {
                            const size_t ti = next.fetch_add(1);
                            if (ti >= todo.size()) break;
                            std::string e;
                            if (!build_one_linear_pack(pool, wmap, opts.packs[todo[ti]], out_dir, opts.format, opts.rows, ws, e)) {
                                failed.store(true);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (err_msg.empty()) err_msg = e;
                                break;
                            }
                            done.fetch_add(1);
                        }
                    } catch (const std::exception& e) {
                        failed.store(true);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = e.what();
                    } catch (...) {
                        failed.store(true);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = "unknown exception building ANE linear pack";
                    }
                });
            }
            for (auto& th : threads) th.join();
            threads.clear();
            guard.dismiss();
        }
        res.built_layers = done.load();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (opts.cancel && opts.cancel->load(std::memory_order_relaxed)) {
            cleanup_stale_tmp_entries(out_dir, /*include_self=*/true);
            res.error = "cancelled";
            return res;
        }
        if (failed.load()) {
            cleanup_stale_tmp_entries(out_dir, /*include_self=*/true);
            res.error = err_msg.empty() ? "linear pack build failed" : err_msg;
            return res;
        }
        const std::string tmp_meta = meta_path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
        bool meta_ok = write_bytes_fd(tmp_meta, meta.data(), meta.size());
        if (meta_ok) {
            std::error_code ec_rn;
            fs::rename(tmp_meta, meta_path, ec_rn);
            if (ec_rn) meta_ok = false;
        }
        if (!meta_ok) {
            std::error_code ec_rm;
            fs::remove(tmp_meta, ec_rm);
            res.error = "Failed to write linear pack metadata: " + meta_path;
            return res;
        }
        std::fprintf(stderr, "[ane-build] Built %d linear packs (+%d cached) in %.2fs -> %s\n", res.built_layers, res.cached_layers,
                     res.elapsed_sec, out_dir.c_str());
        res.ok = true;
        return res;
    } catch (const std::exception& e) {
        res.error = e.what();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
}

} // namespace mi
