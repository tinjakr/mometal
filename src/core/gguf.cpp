// Pure-C++20 GGUF v2/v3 parser, GGML block dequantizers, Q4_g64 row quantizer, and model-source prober.

#include "gguf.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" LE
constexpr uint64_t kMaxGgufStrBytes = 64ull * 1024ull * 1024ull;
constexpr uint64_t kMaxGgufArrayLen = 16ull * 1024ull * 1024ull;
constexpr uint64_t kMaxGgufTensors  = 1000000ull;
constexpr uint64_t kMaxGgufKv       = 1000000ull;

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) noexcept : fd(f) {}
    ~ScopedFd() { if (fd >= 0) ::close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    if (a <= 1u) return v;
    return (v + a - 1u) / a * a;
}

bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t off) noexcept {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        const ssize_t r = ::pread(fd, p + done, chunk, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

class BufReader {
public:
    BufReader(int fd, uint64_t file_size) : fd_(fd), file_size_(file_size) {
        buf_.resize(64u * 1024u);
    }

    uint64_t pos() const noexcept { return abs_pos_; }
    uint64_t remaining() const noexcept { return (abs_pos_ <= file_size_) ? (file_size_ - abs_pos_) : 0u; }

    void read_bytes(void* dst, size_t n) {
        if (n == 0u) return;
        if (n > file_size_ - abs_pos_) {
            throw std::runtime_error("gguf: unexpected EOF");
        }
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0u) {
            const size_t avail = buf_end_ - buf_cur_;
            if (avail > 0u) {
                const size_t take = std::min(n, avail);
                std::memcpy(out, buf_.data() + buf_cur_, take);
                buf_cur_ += take;
                abs_pos_ += take;
                out += take;
                n -= take;
            } else if (n >= buf_.size()) {
                if (!pread_exact(fd_, out, n, abs_pos_)) {
                    throw std::runtime_error("gguf: pread failed");
                }
                abs_pos_ += n;
                out += n;
                n = 0u;
            } else {
                const size_t to_read = static_cast<size_t>(
                    std::min<uint64_t>(buf_.size(), file_size_ - abs_pos_));
                if (!pread_exact(fd_, buf_.data(), to_read, abs_pos_)) {
                    throw std::runtime_error("gguf: pread refill failed");
                }
                buf_cur_ = 0u;
                buf_end_ = to_read;
            }
        }
    }

    template <typename T>
    T read_le() {
        T v{};
        read_bytes(&v, sizeof(T));
        return v;
    }

    std::string read_str() {
        const uint64_t len = read_le<uint64_t>();
        if (len > kMaxGgufStrBytes || len > file_size_ - abs_pos_) {
            throw std::runtime_error("gguf: invalid string length");
        }
        std::string s(static_cast<size_t>(len), '\0');
        read_bytes(s.data(), static_cast<size_t>(len));
        return s;
    }

    void skip_bytes(uint64_t n) {
        if (n > file_size_ - abs_pos_) {
            throw std::runtime_error("gguf: unexpected EOF while skipping");
        }
        const uint64_t avail = buf_end_ - buf_cur_;
        if (n <= avail) {
            buf_cur_ += static_cast<size_t>(n);
            abs_pos_ += n;
        } else {
            abs_pos_ += n;
            buf_cur_ = 0u;
            buf_end_ = 0u;
        }
    }

private:
    int fd_ = -1;
    uint64_t file_size_ = 0u;
    uint64_t abs_pos_ = 0u;
    std::vector<uint8_t> buf_;
    size_t buf_cur_ = 0u;
    size_t buf_end_ = 0u;
};

constexpr uint32_t kMaxGgufArrayDepth = 16u;

void read_gguf_value(BufReader& rd, GgufValType t, GgufValue& out, bool store_payload, uint32_t depth = 0u) {
    out = GgufValue{};
    out.type = t;
    switch (t) {
        case GgufValType::UINT8:   out.u64 = rd.read_le<uint8_t>();  break;
        case GgufValType::INT8:    out.i64 = rd.read_le<int8_t>();   break;
        case GgufValType::UINT16:  out.u64 = rd.read_le<uint16_t>(); break;
        case GgufValType::INT16:   out.i64 = rd.read_le<int16_t>();  break;
        case GgufValType::UINT32:  out.u64 = rd.read_le<uint32_t>(); break;
        case GgufValType::INT32:   out.i64 = rd.read_le<int32_t>();  break;
        case GgufValType::UINT64:  out.u64 = rd.read_le<uint64_t>(); break;
        case GgufValType::INT64:   out.i64 = rd.read_le<int64_t>();  break;
        case GgufValType::FLOAT32: out.f64 = static_cast<double>(rd.read_le<float>()); break;
        case GgufValType::FLOAT64: out.f64 = rd.read_le<double>(); break;
        case GgufValType::BOOL:    out.b   = (rd.read_le<uint8_t>() != 0u); break;
        case GgufValType::STRING: {
            if (store_payload) {
                out.str = rd.read_str();
            } else {
                const uint64_t len = rd.read_le<uint64_t>();
                if (len > kMaxGgufStrBytes) throw std::runtime_error("gguf: oversized string");
                rd.skip_bytes(len);
            }
            break;
        }
        case GgufValType::ARRAY: {
            if (depth >= kMaxGgufArrayDepth) {
                throw std::runtime_error("gguf: nested array depth exceeds limit (" +
                                         std::to_string(kMaxGgufArrayDepth) + ")");
            }
            const auto et = static_cast<GgufValType>(rd.read_le<uint32_t>());
            const uint64_t n = rd.read_le<uint64_t>();
            if (n > kMaxGgufArrayLen) {
                throw std::runtime_error("gguf: array length out of range");
            }
            uint64_t min_elem_bytes = 0u;
            switch (et) {
                case GgufValType::UINT8:
                case GgufValType::INT8:
                case GgufValType::BOOL:    min_elem_bytes = 1u; break;
                case GgufValType::UINT16:
                case GgufValType::INT16:   min_elem_bytes = 2u; break;
                case GgufValType::UINT32:
                case GgufValType::INT32:
                case GgufValType::FLOAT32: min_elem_bytes = 4u; break;
                case GgufValType::UINT64:
                case GgufValType::INT64:
                case GgufValType::FLOAT64:
                case GgufValType::STRING:  min_elem_bytes = 8u; break;
                case GgufValType::ARRAY:   min_elem_bytes = 12u; break;
                default:
                    throw std::runtime_error("gguf: unknown array element type");
            }
            if (n > rd.remaining() / min_elem_bytes) {
                throw std::runtime_error("gguf: array length exceeds remaining file size");
            }
            out.elem_type = et;
            const size_t cnt = static_cast<size_t>(n);
            if (!store_payload) {
                switch (et) {
                    case GgufValType::UINT8:
                    case GgufValType::INT8:
                    case GgufValType::BOOL:    rd.skip_bytes(n); break;
                    case GgufValType::UINT16:
                    case GgufValType::INT16:   rd.skip_bytes(n * 2u); break;
                    case GgufValType::UINT32:
                    case GgufValType::INT32:
                    case GgufValType::FLOAT32: rd.skip_bytes(n * 4u); break;
                    case GgufValType::UINT64:
                    case GgufValType::INT64:
                    case GgufValType::FLOAT64: rd.skip_bytes(n * 8u); break;
                    case GgufValType::STRING:
                        for (size_t i = 0; i < cnt; ++i) {
                            const uint64_t sl = rd.read_le<uint64_t>();
                            if (sl > kMaxGgufStrBytes) throw std::runtime_error("gguf: oversized array string");
                            rd.skip_bytes(sl);
                        }
                        break;
                    case GgufValType::ARRAY: {
                        GgufValue dummy;
                        for (size_t i = 0; i < cnt; ++i) read_gguf_value(rd, GgufValType::ARRAY, dummy, false, depth + 1u);
                        break;
                    }
                    default:
                        throw std::runtime_error("gguf: unknown array element type");
                }
                break;
            }
            switch (et) {
                case GgufValType::STRING:
                    out.arr_str.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_str[i] = rd.read_str();
                    break;
                case GgufValType::UINT8:
                    out.arr_u64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_u64[i] = rd.read_le<uint8_t>();
                    break;
                case GgufValType::UINT16:
                    out.arr_u64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_u64[i] = rd.read_le<uint16_t>();
                    break;
                case GgufValType::UINT32:
                    out.arr_u64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_u64[i] = rd.read_le<uint32_t>();
                    break;
                case GgufValType::UINT64:
                    out.arr_u64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_u64[i] = rd.read_le<uint64_t>();
                    break;
                case GgufValType::INT8:
                    out.arr_i64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_i64[i] = rd.read_le<int8_t>();
                    break;
                case GgufValType::INT16:
                    out.arr_i64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_i64[i] = rd.read_le<int16_t>();
                    break;
                case GgufValType::INT32:
                    out.arr_i64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_i64[i] = rd.read_le<int32_t>();
                    break;
                case GgufValType::INT64:
                    out.arr_i64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_i64[i] = rd.read_le<int64_t>();
                    break;
                case GgufValType::BOOL:
                    out.arr_u64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_u64[i] = rd.read_le<uint8_t>() ? 1u : 0u;
                    break;
                case GgufValType::FLOAT32:
                    out.arr_f64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_f64[i] = static_cast<double>(rd.read_le<float>());
                    break;
                case GgufValType::FLOAT64:
                    out.arr_f64.resize(cnt);
                    for (size_t i = 0; i < cnt; ++i) out.arr_f64[i] = rd.read_le<double>();
                    break;
                case GgufValType::ARRAY: {
                    GgufValue dummy;
                    for (size_t i = 0; i < cnt; ++i) read_gguf_value(rd, GgufValType::ARRAY, dummy, false, depth + 1u);
                    break;
                }
                default:
                    throw std::runtime_error("gguf: unsupported array element type");
            }
            break;
        }
        default:
            throw std::runtime_error("gguf: unknown metadata value type " + std::to_string(static_cast<uint32_t>(t)));
    }
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u));
        m = static_cast<uint8_t>((q[j + 4] >> 4u)   | ((q[j]     >> 6u) << 4u));
    }
}

constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

bool has_gguf_ext(const std::string& p) noexcept {
    if (p.size() < 5u) return false;
    std::string tail = p.substr(p.size() - 5u);
    for (char& c : tail) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return tail == ".gguf";
}

// Detects llama.cpp split suffix "-NNNNN-of-MMMMM.gguf" and extracts stem, 1-based index, + shard count.
bool parse_split_suffix(const std::string& filename, std::string& out_stem, int& out_total, int* out_index = nullptr) {
    // Expected tail: "-00001-of-00002.gguf" (20 chars)
    if (filename.size() <= 20u || !has_gguf_ext(filename)) return false;
    const size_t base = filename.size() - 20u;
    if (filename[base] != '-' || filename.compare(base + 6u, 4u, "-of-") != 0) return false;
    for (size_t i = 0; i < 5u; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(filename[base + 1u + i]))) return false;
        if (!std::isdigit(static_cast<unsigned char>(filename[base + 10u + i]))) return false;
    }
    const int idx = std::stoi(filename.substr(base + 1u, 5u));
    const int tot = std::stoi(filename.substr(base + 10u, 5u));
    if (tot <= 1 || tot > 1024 || idx < 1 || idx > tot) return false;
    out_stem = filename.substr(0, base);
    out_total = tot;
    if (out_index) *out_index = idx;
    return true;
}

} // namespace

uint32_t ggml_block_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::I8:
        case GgmlType::I16:
        case GgmlType::I32:
        case GgmlType::I64:
        case GgmlType::F64:     return 1u;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:  return 32u;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ1_M:   return 256u;
    }
    return 0u;
}

uint32_t ggml_type_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:     return 4u;
        case GgmlType::F16:     return 2u;
        case GgmlType::BF16:    return 2u;
        case GgmlType::Q4_0:    return 18u;
        case GgmlType::Q4_1:    return 20u;
        case GgmlType::Q5_0:    return 22u;
        case GgmlType::Q5_1:    return 24u;
        case GgmlType::Q8_0:    return 34u;
        case GgmlType::Q8_1:    return 36u;
        case GgmlType::Q2_K:    return 84u;
        case GgmlType::Q3_K:    return 110u;
        case GgmlType::Q4_K:    return 144u;
        case GgmlType::Q5_K:    return 176u;
        case GgmlType::Q6_K:    return 210u;
        case GgmlType::Q8_K:    return 292u;
        case GgmlType::IQ2_XXS: return 66u;
        case GgmlType::IQ2_XS:  return 74u;
        case GgmlType::IQ3_XXS: return 98u;
        case GgmlType::IQ1_S:   return 50u;
        case GgmlType::IQ4_NL:  return 18u;
        case GgmlType::IQ3_S:   return 110u;
        case GgmlType::IQ2_S:   return 82u;
        case GgmlType::IQ4_XS:  return 136u;
        case GgmlType::I8:      return 1u;
        case GgmlType::I16:     return 2u;
        case GgmlType::I32:     return 4u;
        case GgmlType::I64:     return 8u;
        case GgmlType::F64:     return 8u;
        case GgmlType::IQ1_M:   return 56u;
    }
    return 0u;
}

bool ggml_type_supported_dequant(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ4_NL:
        case GgmlType::IQ4_XS:
            return true;
        default:
            return false;
    }
}

float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            // Subnormal IEEE-754 half -> normalized binary32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13u);
    } else {
        f = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

uint16_t f32_to_bf16_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16u);
}

float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

bool ggml_dequantize_row(GgmlType type, const uint8_t* src, uint32_t K, float* dst) noexcept {
    const uint32_t bs = ggml_block_size(type);
    const uint32_t ts = ggml_type_size(type);
    if (bs == 0u || ts == 0u || (K % bs) != 0u) return false;
    const uint32_t nb = K / bs;

    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(K) * sizeof(float));
            return true;

        case GgmlType::F16:
            for (uint32_t i = 0; i < K; ++i) {
                uint16_t h = 0u;
                std::memcpy(&h, src + static_cast<size_t>(i) * 2u, 2u);
                dst[i] = fp16_bits_to_f32(h);
            }
            return true;

        case GgmlType::BF16:
            for (uint32_t i = 0; i < K; ++i) {
                uint16_t b = 0u;
                std::memcpy(&b, src + static_cast<size_t>(i) * 2u, 2u);
                dst[i] = bf16_bits_to_f32(b);
            }
            return true;

        case GgmlType::Q4_0:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 18u;
                uint16_t dh = 0u;
                std::memcpy(&dh, blk, 2u);
                const float d = fp16_bits_to_f32(dh);
                const uint8_t* qs = blk + 2u;
                float* y = dst + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
                    const int x1 = static_cast<int>(qs[j] >> 4u)   - 8;
                    y[j]       = static_cast<float>(x0) * d;
                    y[j + 16u] = static_cast<float>(x1) * d;
                }
            }
            return true;

        case GgmlType::Q4_1:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 20u;
                uint16_t dh = 0u, mh = 0u;
                std::memcpy(&dh, blk + 0u, 2u);
                std::memcpy(&mh, blk + 2u, 2u);
                const float d = fp16_bits_to_f32(dh);
                const float m = fp16_bits_to_f32(mh);
                const uint8_t* qs = blk + 4u;
                float* y = dst + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    y[j]       = static_cast<float>(qs[j] & 0x0Fu) * d + m;
                    y[j + 16u] = static_cast<float>(qs[j] >> 4u)   * d + m;
                }
            }
            return true;

        case GgmlType::Q5_0:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 22u;
                uint16_t dh = 0u;
                uint32_t qh = 0u;
                std::memcpy(&dh, blk + 0u, 2u);
                std::memcpy(&qh, blk + 2u, 4u);
                const float d = fp16_bits_to_f32(dh);
                const uint8_t* qs = blk + 6u;
                float* y = dst + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t xh0 = ((qh >> j) << 4u) & 0x10u;
                    const uint32_t xh1 = (qh >> (j + 12u)) & 0x10u;
                    const int x0 = static_cast<int>((qs[j] & 0x0Fu) | xh0) - 16;
                    const int x1 = static_cast<int>((qs[j] >> 4u)   | xh1) - 16;
                    y[j]       = static_cast<float>(x0) * d;
                    y[j + 16u] = static_cast<float>(x1) * d;
                }
            }
            return true;

        case GgmlType::Q5_1:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 24u;
                uint16_t dh = 0u, mh = 0u;
                uint32_t qh = 0u;
                std::memcpy(&dh, blk + 0u, 2u);
                std::memcpy(&mh, blk + 2u, 2u);
                std::memcpy(&qh, blk + 4u, 4u);
                const float d = fp16_bits_to_f32(dh);
                const float m = fp16_bits_to_f32(mh);
                const uint8_t* qs = blk + 8u;
                float* y = dst + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t xh0 = ((qh >> j) << 4u) & 0x10u;
                    const uint32_t xh1 = (qh >> (j + 12u)) & 0x10u;
                    const uint32_t x0 = (qs[j] & 0x0Fu) | xh0;
                    const uint32_t x1 = (qs[j] >> 4u)   | xh1;
                    y[j]       = static_cast<float>(x0) * d + m;
                    y[j + 16u] = static_cast<float>(x1) * d + m;
                }
            }
            return true;

        case GgmlType::Q8_0:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 34u;
                uint16_t dh = 0u;
                std::memcpy(&dh, blk, 2u);
                const float d = fp16_bits_to_f32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2u);
                float* y = dst + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    y[j] = static_cast<float>(qs[j]) * d;
                }
            }
            return true;

        case GgmlType::Q2_K:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 84u;
                const uint8_t* sc  = blk + 0u;
                const uint8_t* q   = blk + 16u;
                uint16_t dh = 0u, dminh = 0u;
                std::memcpy(&dh,    blk + 80u, 2u);
                std::memcpy(&dminh, blk + 82u, 2u);
                const float d    = fp16_bits_to_f32(dh);
                const float dmin = fp16_bits_to_f32(dminh);
                float* y = dst + static_cast<size_t>(i) * 256u;
                uint32_t is = 0u;
                for (uint32_t n = 0u; n < 256u; n += 128u) {
                    uint32_t shift = 0u;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint8_t sc0 = sc[is++];
                        const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
                        const float ml0 = dmin * static_cast<float>(sc0 >> 4u);
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            *y++ = dl0 * static_cast<float>((q[l] >> shift) & 3u) - ml0;
                        }
                        const uint8_t sc1 = sc[is++];
                        const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
                        const float ml1 = dmin * static_cast<float>(sc1 >> 4u);
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            *y++ = dl1 * static_cast<float>((q[16u + l] >> shift) & 3u) - ml1;
                        }
                        shift += 2u;
                    }
                    q += 32u;
                }
            }
            return true;

        case GgmlType::Q3_K:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk   = src + static_cast<size_t>(i) * 110u;
                const uint8_t* hmask = blk + 0u;
                const uint8_t* q     = blk + 32u;
                uint32_t aux[4]{};
                std::memcpy(aux, blk + 96u, 12u);
                constexpr uint32_t kmask1 = 0x03030303u;
                constexpr uint32_t kmask2 = 0x0F0F0F0Fu;
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
                aux[3] = ((aux[1] >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
                uint8_t sc_bytes[16];
                std::memcpy(sc_bytes, aux, 16u);
                uint16_t dh = 0u;
                std::memcpy(&dh, blk + 108u, 2u);
                const float d_all = fp16_bits_to_f32(dh);
                float* y = dst + static_cast<size_t>(i) * 256u;
                uint32_t is = 0u;
                uint8_t m = 1u;
                for (uint32_t n = 0u; n < 256u; n += 128u) {
                    uint32_t shift = 0u;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float dl0 = d_all * static_cast<float>(static_cast<int>(sc_bytes[is++]) - 32);
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                            *y++ = dl0 * static_cast<float>(qv);
                        }
                        const float dl1 = d_all * static_cast<float>(static_cast<int>(sc_bytes[is++]) - 32);
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            const int qv = static_cast<int>((q[16u + l] >> shift) & 3u) - ((hmask[16u + l] & m) ? 0 : 4);
                            *y++ = dl1 * static_cast<float>(qv);
                        }
                        shift += 2u;
                        m = static_cast<uint8_t>(m << 1u);
                    }
                    q += 32u;
                }
            }
            return true;

        case GgmlType::Q4_K:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 144u;
                uint16_t dh = 0u, dminh = 0u;
                std::memcpy(&dh,    blk + 0u, 2u);
                std::memcpy(&dminh, blk + 2u, 2u);
                const float d    = fp16_bits_to_f32(dh);
                const float dmin = fp16_bits_to_f32(dminh);
                const uint8_t* scales = blk + 4u;
                const uint8_t* qs     = blk + 16u;
                float* y = dst + static_cast<size_t>(i) * 256u;
                int is = 0;
                for (uint32_t j = 0; j < 256u; j += 64u) {
                    uint8_t sc = 0u, m = 0u;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = dmin * static_cast<float>(m);
                    for (uint32_t l = 0; l < 32u; ++l) {
                        y[j + l]       = d1 * static_cast<float>(qs[l] & 0x0Fu) - m1;
                        y[j + 32u + l] = d2 * static_cast<float>(qs[l] >> 4u)   - m2;
                    }
                    qs += 32u;
                    is += 2;
                }
            }
            return true;

        case GgmlType::Q5_K:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 176u;
                uint16_t dh = 0u, dminh = 0u;
                std::memcpy(&dh,    blk + 0u, 2u);
                std::memcpy(&dminh, blk + 2u, 2u);
                const float d    = fp16_bits_to_f32(dh);
                const float dmin = fp16_bits_to_f32(dminh);
                const uint8_t* scales = blk + 4u;
                const uint8_t* qh     = blk + 16u;
                const uint8_t* ql     = blk + 48u;
                float* y = dst + static_cast<size_t>(i) * 256u;
                int is = 0;
                uint8_t u1 = 1u, u2 = 2u;
                for (uint32_t j = 0; j < 256u; j += 64u) {
                    uint8_t sc = 0u, m = 0u;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = dmin * static_cast<float>(m);
                    for (uint32_t l = 0; l < 32u; ++l) {
                        const uint32_t q0 = static_cast<uint32_t>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u);
                        const uint32_t q1 = static_cast<uint32_t>(ql[l] >> 4u)   + ((qh[l] & u2) ? 16u : 0u);
                        y[j + l]       = d1 * static_cast<float>(q0) - m1;
                        y[j + 32u + l] = d2 * static_cast<float>(q1) - m2;
                    }
                    ql += 32u;
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2u);
                    u2 = static_cast<uint8_t>(u2 << 2u);
                }
            }
            return true;

        case GgmlType::Q6_K:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 210u;
                const uint8_t* ql = blk + 0u;
                const uint8_t* qh = blk + 128u;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192u);
                uint16_t dh = 0u;
                std::memcpy(&dh, blk + 208u, 2u);
                const float d = fp16_bits_to_f32(dh);
                float* y = dst + static_cast<size_t>(i) * 256u;
                for (uint32_t n = 0; n < 256u; n += 128u) {
                    for (uint32_t l = 0; l < 32u; ++l) {
                        const uint32_t is = l / 16u;
                        const int q1 = static_cast<int>((ql[l]       & 0x0Fu) | (((qh[l] >> 0u) & 3u) << 4u)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2u) & 3u) << 4u)) - 32;
                        const int q3 = static_cast<int>((ql[l]       >> 4u)   | (((qh[l] >> 4u) & 3u) << 4u)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32u] >> 4u)   | (((qh[l] >> 6u) & 3u) << 4u)) - 32;
                        y[n + l +  0u] = d * static_cast<float>(sc[is + 0u]) * static_cast<float>(q1);
                        y[n + l + 32u] = d * static_cast<float>(sc[is + 2u]) * static_cast<float>(q2);
                        y[n + l + 64u] = d * static_cast<float>(sc[is + 4u]) * static_cast<float>(q3);
                        y[n + l + 96u] = d * static_cast<float>(sc[is + 6u]) * static_cast<float>(q4);
                    }
                    ql += 64u;
                    qh += 32u;
                    sc += 8u;
                }
            }
            return true;

        case GgmlType::IQ4_NL:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 18u;
                uint16_t dh = 0u;
                std::memcpy(&dh, blk, 2u);
                const float d = fp16_bits_to_f32(dh);
                const uint8_t* qs = blk + 2u;
                float* y = dst + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    y[j]       = d * static_cast<float>(kValuesIq4Nl[qs[j] & 0x0Fu]);
                    y[j + 16u] = d * static_cast<float>(kValuesIq4Nl[qs[j] >> 4u]);
                }
            }
            return true;

        case GgmlType::IQ4_XS:
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 136u;
                uint16_t dh = 0u, sh = 0u;
                std::memcpy(&dh, blk + 0u, 2u);
                std::memcpy(&sh, blk + 2u, 2u);
                const float d = fp16_bits_to_f32(dh);
                const uint8_t* sl = blk + 4u;
                const uint8_t* qs = blk + 8u;
                float* y = dst + static_cast<size_t>(i) * 256u;
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    const int ls = static_cast<int>(((sl[ib / 2u] >> (4u * (ib & 1u))) & 0x0Fu) |
                                                    (((sh >> (2u * ib)) & 3u) << 4u));
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = qs + ib * 16u;
                    float* yb = y + ib * 32u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        yb[j]       = dl * static_cast<float>(kValuesIq4Nl[q[j] & 0x0Fu]);
                        yb[j + 16u] = dl * static_cast<float>(kValuesIq4Nl[q[j] >> 4u]);
                    }
                }
            }
            return true;

        default:
            return false;
    }
}

void quantize_row_f32_to_q4_g64(const float* src, uint32_t K,
                                uint32_t* w_out, uint16_t* s_out, uint16_t* b_out) noexcept {
    const uint32_t n_grp = K >> 6u;
    for (uint32_t g = 0u; g < n_grp; ++g) {
        const float* x = src + static_cast<size_t>(g) * 64u;
        float wmin = x[0], wmax = x[0];
        for (uint32_t i = 1u; i < 64u; ++i) {
            if (x[i] < wmin) wmin = x[i];
            if (x[i] > wmax) wmax = x[i];
        }
        const uint16_t b_bf = f32_to_bf16_bits(wmin);
        const float b_f = bf16_bits_to_f32(b_bf);
        const float span = std::max(0.0f, wmax - b_f);
        const uint16_t s_bf = f32_to_bf16_bits(span / 15.0f);
        const float s_f = bf16_bits_to_f32(s_bf);
        const float inv_s = (s_f > 0.0f && std::isfinite(s_f)) ? (1.0f / s_f) : 0.0f;

        s_out[g] = s_bf;
        b_out[g] = b_bf;

        uint32_t* wd = w_out + static_cast<size_t>(g) * 8u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t packed = 0u;
            const float* xw = x + w * 8u;
            for (uint32_t nib = 0u; nib < 8u; ++nib) {
                float qf = std::nearbyint((xw[nib] - b_f) * inv_s);
                if (!(qf >= 0.0f)) qf = 0.0f;
                if (qf > 15.0f)    qf = 15.0f;
                packed |= (static_cast<uint32_t>(qf) & 0xFu) << (nib * 4u);
            }
            wd[w] = packed;
        }
    }
}

uint64_t GgufTensorInfo::numel() const noexcept {
    if (ne.empty()) return 0u;
    uint64_t n = 1u;
    for (uint64_t d : ne) {
        if (d == 0u) return 0u;
        if (n > std::numeric_limits<uint64_t>::max() / d) return 0u;
        n *= d;
    }
    return n;
}

std::vector<std::string> discover_gguf_shards(const std::string& path) {
    std::vector<std::string> out;
    std::error_code ec;
    fs::path p(path);
    if (fs::is_regular_file(p, ec) && !ec && has_gguf_ext(path)) {
        const std::string fname = p.filename().string();
        std::string stem;
        int total = 0;
        if (parse_split_suffix(fname, stem, total)) {
            const fs::path dir = p.parent_path();
            const std::string ext = fname.substr(fname.size() - 5u);
            char buf[32];
            for (int idx = 1; idx <= total; ++idx) {
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d", idx, total);
                fs::path cand = dir / (stem + buf + ext);
                if (fs::is_regular_file(cand, ec) && !ec) {
                    out.push_back(cand.string());
                } else {
                    throw std::runtime_error("gguf: missing split shard " + cand.string());
                }
            }
            return out;
        }
        out.push_back(path);
        return out;
    }
    if (fs::is_directory(p, ec) && !ec) {
        std::vector<std::string> found;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (ec) break;
            std::error_code fec;
            if (!entry.is_regular_file(fec) || fec) continue;
            const std::string fp = entry.path().string();
            const std::string fn = entry.path().filename().string();
            // Skip mmproj vision projector GGUFs when selecting primary LLM shards
            if (has_gguf_ext(fn) && fn.find("mmproj") == std::string::npos) {
                found.push_back(fp);
            }
        }
        std::sort(found.begin(), found.end());
        if (found.size() > 1u) {
            std::string common_stem;
            int expected_total = 0;
            std::vector<bool> seen;
            for (const std::string& fp : found) {
                const std::string fn = fs::path(fp).filename().string();
                std::string stem;
                int tot = 0, idx = 0;
                if (!parse_split_suffix(fn, stem, tot, &idx)) {
                    throw std::runtime_error(
                        "gguf: directory '" + path + "' contains multiple .gguf files (" +
                        std::to_string(found.size()) + ") that are not a single split-shard set (offending file: '" +
                        fn + "'); pass an explicit .gguf file path");
                }
                if (common_stem.empty()) {
                    common_stem = stem;
                    expected_total = tot;
                    seen.assign(static_cast<size_t>(expected_total), false);
                } else if (stem != common_stem || tot != expected_total) {
                    throw std::runtime_error(
                        "gguf: directory '" + path + "' mixes distinct GGUF shard sets ('" +
                        common_stem + "' vs '" + stem + "'); pass an explicit .gguf file path");
                }
                if (seen[static_cast<size_t>(idx - 1)]) {
                    throw std::runtime_error(
                        "gguf: duplicate split shard index " + std::to_string(idx) + " in directory '" + path + "'");
                }
                seen[static_cast<size_t>(idx - 1)] = true;
            }
            if (static_cast<int>(found.size()) != expected_total) {
                throw std::runtime_error(
                    "gguf: incomplete split-shard set in directory '" + path + "' (found " +
                    std::to_string(found.size()) + " of " + std::to_string(expected_total) + " shards)");
            }
        } else if (found.size() == 1u) {
            const std::string fn = fs::path(found[0]).filename().string();
            std::string stem;
            int tot = 0, idx = 0;
            if (parse_split_suffix(fn, stem, tot, &idx)) {
                throw std::runtime_error(
                    "gguf: incomplete split-shard set in directory '" + path + "' (found 1 of " +
                    std::to_string(tot) + " shards)");
            }
        }
        return found;
    }
    return out;
}

void GgufFile::open(const std::string& path) {
    shards_.clear();
    kv_.clear();
    tensors_.clear();
    tensor_index_.clear();

    const std::vector<std::string> shard_paths = discover_gguf_shards(path);
    if (shard_paths.empty()) {
        throw std::runtime_error("gguf: no .gguf file(s) found at '" + path + "'");
    }

    shards_.reserve(shard_paths.size());
    for (size_t si = 0; si < shard_paths.size(); ++si) {
        const std::string& sp = shard_paths[si];
        ScopedFd fd(::open(sp.c_str(), O_RDONLY));
        if (fd.fd < 0) {
            throw std::runtime_error("gguf: failed to open '" + sp + "'");
        }
        struct stat st{};
        if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            throw std::runtime_error("gguf: cannot stat '" + sp + "'");
        }
        const uint64_t fsz = static_cast<uint64_t>(st.st_size);
        BufReader rd(fd.fd, fsz);

        const uint32_t magic = rd.read_le<uint32_t>();
        if (magic != kGgufMagic) {
            throw std::runtime_error("gguf: invalid magic in '" + sp + "'");
        }
        const uint32_t version = rd.read_le<uint32_t>();
        if (version != 2u && version != 3u) {
            throw std::runtime_error("gguf: unsupported version " + std::to_string(version) + " in '" + sp + "'");
        }
        const uint64_t n_tensors = rd.read_le<uint64_t>();
        const uint64_t n_kv      = rd.read_le<uint64_t>();
        constexpr uint64_t kMinKvBytes = 12u;
        constexpr uint64_t kMinTensorDescBytes = 32u;
        if (n_tensors > kMaxGgufTensors || n_kv > kMaxGgufKv ||
            n_kv > rd.remaining() / kMinKvBytes ||
            n_tensors > rd.remaining() / kMinTensorDescBytes) {
            throw std::runtime_error("gguf: header counts out of range in '" + sp + "'");
        }

        uint64_t alignment = 32u;
        const bool store_kv = (si == 0u);
        for (uint64_t ki = 0; ki < n_kv; ++ki) {
            std::string key = rd.read_str();
            const auto vt = static_cast<GgufValType>(rd.read_le<uint32_t>());
            GgufValue val;
            const bool keep = store_kv || (key == "general.alignment");
            read_gguf_value(rd, vt, val, keep);
            if (key == "general.alignment") {
                const uint64_t a = val.as_u64(32u);
                if (a >= 1u && (a & (a - 1u)) == 0u) alignment = a;
            }
            if (store_kv) {
                kv_.emplace(std::move(key), std::move(val));
            }
        }

        if (n_tensors > rd.remaining() / kMinTensorDescBytes) {
            throw std::runtime_error("gguf: tensor count exceeds remaining file size in '" + sp + "'");
        }
        const size_t first_tensor_idx = tensors_.size();
        tensors_.reserve(first_tensor_idx + static_cast<size_t>(n_tensors));
        for (uint64_t ti = 0; ti < n_tensors; ++ti) {
            GgufTensorInfo info;
            info.name = rd.read_str();
            const uint32_t n_dims = rd.read_le<uint32_t>();
            if (n_dims == 0u || n_dims > 8u) {
                throw std::runtime_error("gguf: invalid tensor n_dims for '" + info.name + "'");
            }
            info.ne.resize(n_dims);
            uint64_t out_rows = 1u;
            for (uint32_t d = 0; d < n_dims; ++d) {
                const uint64_t dim = rd.read_le<uint64_t>();
                if (dim == 0u || dim > static_cast<uint64_t>(UINT32_MAX)) {
                    throw std::runtime_error("gguf: invalid tensor dimension for '" + info.name + "'");
                }
                info.ne[d] = dim;
                if (d >= 1u) {
                    if (out_rows > static_cast<uint64_t>(UINT32_MAX) / dim) {
                        throw std::runtime_error("gguf: tensor outer dimension overflow for '" + info.name + "'");
                    }
                    out_rows *= dim;
                }
            }
            info.type = static_cast<GgmlType>(rd.read_le<uint32_t>());
            info.rel_offset = rd.read_le<uint64_t>();
            info.shard_idx = si;

            const uint32_t bs = ggml_block_size(info.type);
            const uint32_t ts = ggml_type_size(info.type);
            const uint64_t ne_tot = info.numel();
            if (bs == 0u || ts == 0u || ne_tot == 0u || (info.ne[0] % bs) != 0u) {
                throw std::runtime_error("gguf: unsupported or malformed tensor type for '" + info.name + "'");
            }
            const uint64_t n_blocks = ne_tot / bs;
            if (n_blocks > std::numeric_limits<uint64_t>::max() / ts) {
                throw std::runtime_error("gguf: tensor byte-size overflow for '" + info.name + "'");
            }
            info.nbytes = n_blocks * ts;
            tensors_.push_back(std::move(info));
        }

        const uint64_t data_off = align_up_u64(rd.pos(), alignment);
        if (data_off > fsz) {
            throw std::runtime_error("gguf: tensor data offset past EOF in '" + sp + "'");
        }

        for (size_t idx = first_tensor_idx; idx < tensors_.size(); ++idx) {
            GgufTensorInfo& t = tensors_[idx];
            if (t.rel_offset > fsz - data_off || t.nbytes > (fsz - data_off) - t.rel_offset) {
                throw std::runtime_error("gguf: tensor '" + t.name + "' exceeds shard EOF");
            }
            t.abs_offset = data_off + t.rel_offset;
            tensor_index_[t.name] = idx;
        }

        GgufShardMeta sm;
        sm.path = sp;
        sm.file_size = fsz;
        sm.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
        sm.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
        sm.ino = static_cast<uint64_t>(st.st_ino);
        sm.version = version;
        sm.alignment = alignment;
        sm.tensor_data_offset = data_off;
        shards_.push_back(std::move(sm));
    }
}

std::string GgufFile::get_string(const std::string& key, const std::string& def) const {
    const GgufValue* v = find_kv(key);
    return (v && v->type == GgufValType::STRING) ? v->str : def;
}

int64_t GgufFile::get_i64(const std::string& key, int64_t def) const {
    const GgufValue* v = find_kv(key);
    return v ? v->as_i64(def) : def;
}

double GgufFile::get_f64(const std::string& key, double def) const {
    const GgufValue* v = find_kv(key);
    return v ? v->as_f64(def) : def;
}

const GgufTensorInfo& GgufFile::get_tensor(const std::string& name) const {
    const GgufTensorInfo* t = find_tensor(name);
    if (!t) throw std::runtime_error("gguf: missing tensor '" + name + "'");
    return *t;
}

std::vector<float> GgufFile::read_tensor_f32(const std::string& name) const {
    const GgufTensorInfo& t = get_tensor(name);
    if (!ggml_type_supported_dequant(t.type)) {
        throw std::runtime_error("gguf: unsupported dequant type for '" + name + "'");
    }
    const uint64_t ne_tot = t.numel();
    const uint32_t K = t.in_dim();
    const uint32_t rows = (t.ne.size() <= 1u) ? 1u : t.out_dim();
    const uint32_t bs = ggml_block_size(t.type);
    const uint32_t ts = ggml_type_size(t.type);
    const size_t row_bytes = static_cast<size_t>(K / bs) * ts;

    ScopedFd fd(::open(shards_[t.shard_idx].path.c_str(), O_RDONLY));
    if (fd.fd < 0) throw std::runtime_error("gguf: failed to open shard for '" + name + "'");

    std::vector<uint8_t> raw(static_cast<size_t>(t.nbytes));
    if (!pread_exact(fd.fd, raw.data(), raw.size(), t.abs_offset)) {
        throw std::runtime_error("gguf: pread failed for '" + name + "'");
    }
    std::vector<float> out(static_cast<size_t>(ne_tot));
    for (uint32_t r = 0; r < rows; ++r) {
        if (!ggml_dequantize_row(t.type, raw.data() + static_cast<size_t>(r) * row_bytes,
                                 K, out.data() + static_cast<size_t>(r) * K)) {
            throw std::runtime_error("gguf: dequantize failed for '" + name + "'");
        }
    }
    return out;
}

std::vector<uint16_t> GgufFile::read_tensor_bf16(const std::string& name) const {
    const std::vector<float> f32 = read_tensor_f32(name);
    std::vector<uint16_t> out(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) {
        out[i] = f32_to_bf16_bits(f32[i]);
    }
    return out;
}

// ============================================================================
// GgufEmbedTable: unwired mmap row gather for token_embd.weight
// ============================================================================

GgufEmbedTable::~GgufEmbedTable() {
    close();
}

void GgufEmbedTable::close() {
    if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED && mmap_size_ > 0u) {
        ::munmap(mmap_ptr_, mmap_size_);
    }
    mmap_ptr_  = nullptr;
    mmap_size_ = 0u;
    data_ptr_  = nullptr;
    row_bytes_ = 0u;
    out_dim_   = 0u;
    in_dim_    = 0u;
    type_      = GgmlType::F32;
}

bool GgufEmbedTable::open(const GgufFile& gguf, const std::string& tensor_name) {
    close();
    const GgufTensorInfo* t = gguf.find_tensor(tensor_name);
    if (!t || t->ne.size() != 2u || !ggml_type_supported_dequant(t->type)) return false;

    const uint32_t K = t->in_dim();
    const uint32_t V = t->out_dim();
    const uint32_t bs = ggml_block_size(t->type);
    const uint32_t ts = ggml_type_size(t->type);
    if (K == 0u || V == 0u || bs == 0u || ts == 0u || (K % bs) != 0u) return false;
    const size_t row_bytes = static_cast<size_t>(K / bs) * ts;
    if (t->nbytes != static_cast<uint64_t>(V) * static_cast<uint64_t>(row_bytes)) return false;
    if (t->shard_idx >= gguf.shards().size()) return false;

    const auto& shard = gguf.shards()[t->shard_idx];
    ScopedFd fd(::open(shard.path.c_str(), O_RDONLY));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    const uint64_t actual_fsz = static_cast<uint64_t>(st.st_size);
    if (t->abs_offset > actual_fsz || t->nbytes > actual_fsz - t->abs_offset) return false;

    const size_t page_sz = static_cast<size_t>(::getpagesize());
    const size_t map_off = static_cast<size_t>(t->abs_offset) & ~(page_sz - 1u);
    const size_t delta   = static_cast<size_t>(t->abs_offset) - map_off;
    const size_t map_len = delta + static_cast<size_t>(t->nbytes);
    if (map_len == 0u) return false;

    void* ptr = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd.fd, static_cast<off_t>(map_off));
    if (ptr == MAP_FAILED) ptr = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd.fd, static_cast<off_t>(map_off));
    if (ptr == MAP_FAILED) return false;
    ::madvise(ptr, map_len, MADV_RANDOM);

    mmap_ptr_  = ptr;
    mmap_size_ = map_len;
    data_ptr_  = reinterpret_cast<const uint8_t*>(ptr) + delta;
    row_bytes_ = row_bytes;
    out_dim_   = V;
    in_dim_    = K;
    type_      = t->type;
    return true;
}

void GgufEmbedTable::gather_f32(const int* token_ids, int M, float* out_f32) const {
    if (!data_ptr_ || !token_ids || !out_f32 || M <= 0) return;
    for (int r = 0; r < M; ++r) {
        const uint32_t tid = (token_ids[r] >= 0 && static_cast<uint32_t>(token_ids[r]) < out_dim_)
            ? static_cast<uint32_t>(token_ids[r])
            : 0u;
        const uint8_t* src_row = data_ptr_ + static_cast<size_t>(tid) * row_bytes_;
        float* dst_row = out_f32 + static_cast<size_t>(r) * in_dim_;
        (void)ggml_dequantize_row(type_, src_row, in_dim_, dst_row);
    }
}

// ============================================================================
// probe_model_source: detects safetensors dir, single .gguf, or sharded .gguf dir
// ============================================================================

ModelSourceInfo probe_model_source(const std::string& path) {
    ModelSourceInfo info;
    info.root_path = path;
    std::error_code ec;
    fs::path p(path);

    // 1. Direct .gguf file or directory containing .gguf shards (without config.json).
    if (fs::is_regular_file(p, ec) && !ec && has_gguf_ext(path)) {
        info.format = ModelFormat::GGUF_FILE;
        info.shard_paths = discover_gguf_shards(path);
        GgufFile gg;
        gg.open(path);
        info.raw_model_type = gg.arch();
        info.arch = normalize_arch_name(info.raw_model_type);
        return info;
    }

    if (fs::is_directory(p, ec) && !ec) {
        const fs::path cfg_path = p / "config.json";
        if (fs::is_regular_file(cfg_path, ec) && !ec) {
            info.format = ModelFormat::SAFETENSORS_DIR;
            constexpr uint64_t kMaxConfigJsonBytes = 16ull * 1024ull * 1024ull;
            const uint64_t cfg_sz = fs::file_size(cfg_path, ec);
            if (ec || cfg_sz > kMaxConfigJsonBytes) {
                throw std::runtime_error("config.json exceeds 16 MiB limit or is unreadable: " + cfg_path.string());
            }
            std::ifstream ifs(cfg_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot open config.json: " + cfg_path.string());
            }
            std::string body;
            body.reserve(static_cast<size_t>(cfg_sz));
            char buf[8192];
            while (ifs) {
                ifs.read(buf, sizeof(buf));
                const std::streamsize got = ifs.gcount();
                if (got > 0) {
                    if (body.size() + static_cast<size_t>(got) > kMaxConfigJsonBytes) {
                        throw std::runtime_error("config.json exceeds 16 MiB limit: " + cfg_path.string());
                    }
                    body.append(buf, static_cast<size_t>(got));
                }
            }
            Json cfg = parse_json(body);
            std::string mtype;
            if (cfg.is_object() && cfg.contains("text_config") && cfg["text_config"].is_object() &&
                cfg["text_config"].contains("model_type") && cfg["text_config"]["model_type"].is_string()) {
                mtype = cfg["text_config"]["model_type"].as_string();
            } else if (cfg.is_object() && cfg.contains("model_type") && cfg["model_type"].is_string()) {
                mtype = cfg["model_type"].as_string();
            }
            info.raw_model_type = mtype;
            info.arch = normalize_arch_name(mtype);
            return info;
        }
        auto gg_shards = discover_gguf_shards(path);
        if (!gg_shards.empty()) {
            info.format = ModelFormat::GGUF_DIR;
            info.shard_paths = std::move(gg_shards);
            GgufFile gg;
            gg.open(path);
            info.raw_model_type = gg.arch();
            info.arch = normalize_arch_name(info.raw_model_type);
            return info;
        }
    }

    return info;
}

} // namespace mi
