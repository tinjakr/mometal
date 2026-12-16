#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "ane_split.hpp"
#include "../core/json.hpp"
#include "../core/options.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) ::close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

inline uint16_t f32_to_fp16_bits(float f) noexcept {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

inline float fp16_bits_to_f32(uint16_t u) noexcept {
    __fp16 h;
    std::memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

inline float ane_hadamard_inv_scale(uint32_t B) noexcept {
    const float raw = 1.0f / std::sqrt(static_cast<float>(B));
    const float h_ane = fp16_bits_to_f32(f32_to_fp16_bits(raw));
    return static_cast<float>(1.0 / (static_cast<double>(B) * static_cast<double>(h_ane)));
}

std::vector<uint16_t> make_ane_hadamard_fp16(uint32_t B) {
    const float raw = 1.0f / std::sqrt(static_cast<float>(B));
    const uint16_t pos = f32_to_fp16_bits( raw);
    const uint16_t neg = f32_to_fp16_bits(-raw);
    std::vector<uint16_t> w(static_cast<size_t>(B) * B);
    for (uint32_t r = 0u; r < B; ++r) {
        uint16_t* row = w.data() + static_cast<size_t>(r) * B;
        for (uint32_t c = 0u; c < B; ++c) {
            row[c] = (__builtin_popcount(r & c) & 1) ? neg : pos;
        }
    }
    return w;
}

struct ScopedFileLock {
    int fd = -1;
    ScopedFileLock() = default;
    ~ScopedFileLock() { release(); }
    ScopedFileLock(const ScopedFileLock&) = delete;
    ScopedFileLock& operator=(const ScopedFileLock&) = delete;
    bool acquire(const std::string& lock_path) {
        release();
        fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd < 0) return false;
        for (;;) {
            if (::flock(fd, LOCK_EX) == 0) return true;
            if (errno != EINTR) {
                ::close(fd);
                fd = -1;
                return false;
            }
        }
    }
    void release() noexcept {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
            fd = -1;
        }
    }
};

std::atomic<uint64_t> g_split_tmp_seq{0};

std::string unique_tmp_suffix() {
    return std::to_string(static_cast<long long>(::getpid())) + "." +
           std::to_string(g_split_tmp_seq.fetch_add(1u, std::memory_order_relaxed));
}

bool write_bytes_fd(const std::string& path, const void* data, size_t nbytes) {
    ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (fd.fd < 0) return false;
#ifdef F_NOCACHE
    (void)::fcntl(fd.fd, F_NOCACHE, 1);
#endif
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t n = ::write(fd.fd, p, std::min<size_t>(rem, 64ull << 20u));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd.fd) != 0) return false;
    const int raw_fd = fd.fd;
    fd.fd = -1;
    return ::close(raw_fd) == 0;
}

class SplitBlobWriter {
public:
    static constexpr uint32_t kFP16 = 1u;

    SplitBlobWriter() { reset(); }
    void reset() {
        buf_.assign(64u, 0u);
        count_ = 0u;
    }
    uint64_t add_blob(uint32_t dtype, const void* data, size_t nbytes) {
        align64();
        const uint64_t meta_off = buf_.size();
        const uint64_t data_off = meta_off + 64u;
        buf_.resize(meta_off + 64u, 0u);
        const uint32_t sentinel = 0xDEADBEEFu;
        const uint64_t sz64 = static_cast<uint64_t>(nbytes);
        std::memcpy(buf_.data() + meta_off + 0,  &sentinel, 4);
        std::memcpy(buf_.data() + meta_off + 4,  &dtype,    4);
        std::memcpy(buf_.data() + meta_off + 8,  &sz64,     8);
        std::memcpy(buf_.data() + meta_off + 16, &data_off, 8);
        if (nbytes > 0) {
            const size_t pos = buf_.size();
            buf_.resize(pos + nbytes);
            std::memcpy(buf_.data() + pos, data, nbytes);
        }
        align64();
        ++count_;
        return meta_off;
    }
    bool write_to(const std::string& path) {
        const uint32_t ver = 2u;
        std::memcpy(buf_.data() + 0, &count_, 4);
        std::memcpy(buf_.data() + 4, &ver,    4);
        return write_bytes_fd(path, buf_.data(), buf_.size());
    }

private:
    void align64() {
        const size_t rem = buf_.size() & 63u;
        if (rem != 0u) buf_.resize(buf_.size() + (64u - rem), 0u);
    }
    std::vector<uint8_t> buf_;
    uint32_t count_ = 0u;
};

void pb_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7u;
    }
    out.push_back(static_cast<uint8_t>(v));
}

void pb_bytes(std::vector<uint8_t>& out, uint32_t field, const void* data, size_t len) {
    pb_varint(out, (static_cast<uint64_t>(field) << 3u) | 2u);
    pb_varint(out, len);
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + len);
}

std::vector<uint8_t> pb_feature_dt(const std::string& name, const std::vector<int64_t>& dims, uint64_t dtype_code) {
    std::vector<uint8_t> shape_pb, arr_pb, ft_pb, fd_pb;
    for (int64_t d : dims) pb_varint(shape_pb, static_cast<uint64_t>(d));
    pb_bytes(arr_pb, 1u, shape_pb.data(), shape_pb.size());
    pb_varint(arr_pb, (2u << 3u) | 0u);
    pb_varint(arr_pb, dtype_code);
    pb_bytes(ft_pb, 5u, arr_pb.data(), arr_pb.size());
    pb_bytes(fd_pb, 1u, name.data(), name.size());
    pb_bytes(fd_pb, 3u, ft_pb.data(), ft_pb.size());
    return fd_pb;
}

struct CoreMLFeatSpec {
    std::string name;
    std::vector<int64_t> dims;
    uint64_t dtype_code; // 65552 = FLOAT16, 131080 = INT8
};

std::vector<uint8_t> make_coremldata_multi(const std::vector<CoreMLFeatSpec>& ins,
                                           const std::vector<CoreMLFeatSpec>& outs) {
    std::vector<uint8_t> proto, b;
    for (const auto& f : ins) {
        auto ff = pb_feature_dt(f.name, f.dims, f.dtype_code);
        pb_bytes(proto, 1u, ff.data(), ff.size());
    }
    for (const auto& f : outs) {
        auto ff = pb_feature_dt(f.name, f.dims, f.dtype_code);
        pb_bytes(proto, 10u, ff.data(), ff.size());
    }
    auto p32 = [&](uint32_t v) { uint8_t t[4]; std::memcpy(t, &v, 4); b.insert(b.end(), t, t + 4); };
    auto p64 = [&](uint64_t v) { uint8_t t[8]; std::memcpy(t, &v, 8); b.insert(b.end(), t, t + 8); };
    p32(502u); p32(9u); b.insert(b.end(), 20u, 0u);
    p64(7u); const char* g = "generic"; b.insert(b.end(), g, g + 7);
    p32(9u); b.insert(b.end(), 28u, 0u);
    p64(proto.size()); b.insert(b.end(), proto.begin(), proto.end());
    p32(502u); b.insert(b.end(), 12u, 0u);
    return b;
}

static bool ane_split_want_fwht() noexcept {
    // Default ON: calibration-free block FWHT (GPU H_64 on X + ANE H_64 matmul on act)
    // collapses outlier crest factors (~10x-196x lower MSE than unrotated INT8, KL ~1e-4).
    return !options::get_bool(options::OptionId::AneSplitNoFwht, false);
}

static bool ane_split_want_mono() noexcept {
    return options::is_set(options::OptionId::AneSplitMono) &&
           options::get_bool(options::OptionId::AneSplitMono, false);
}

std::string resolve_ane_cache_root() {
    if (auto custom = options::get_string(options::OptionId::AneCacheDir); custom.has_value() && !custom->empty()) {
        std::string c = *custom;
        while (c.size() > 1u && c.back() == '/') c.pop_back();
        return c;
    }
    if (auto home = options::get_string(options::OptionId::Home); home.has_value() && !home->empty()) {
        return *home + "/.cache/mometal/ane";
    }
    if (auto tmpd = options::get_string(options::OptionId::TmpDir); tmpd.has_value() && !tmpd->empty()) {
        std::string t = *tmpd;
        while (t.size() > 1u && t.back() == '/') t.pop_back();
        return t + "/mometal-ane";
    }
    std::string fallback = "/tmp/mometal-" + std::to_string(static_cast<unsigned long>(::geteuid())) + "-ane";
    ::mkdir(fallback.c_str(), 0700);
    return fallback;
}

std::string resolve_ane_dyn_bundle_path(uint32_t H, uint32_t I_ane, uint32_t rows,
                                        uint32_t n_branches, uint32_t fwht_act_blk,
                                        AneMlpAct act) {
    const char* act_tag = (act == AneMlpAct::GeGLU) ? "dyn-geglu-v5-h" : "dyn-swiglu-v5-h";
    return resolve_ane_cache_root() + "/" + act_tag + std::to_string(H) +
           "-i" + std::to_string(I_ane) +
           "-r" + std::to_string(rows) +
           "-" + std::to_string(n_branches) + "b" +
           "-fh" + std::to_string(fwht_act_blk) + ".mlmodelc";
}

bool dyn_bundle_complete(const std::string& dir, uint32_t act_blk) {
    auto nonempty = [](const std::string& p) -> bool {
        std::error_code ec;
        if (!fs::is_regular_file(p, ec) || ec) return false;
        const uint64_t sz = fs::file_size(p, ec);
        return !ec && sz > 0u;
    };
    if (!nonempty(dir + "/model.mil")) return false;
    if (!nonempty(dir + "/coremldata.bin")) return false;
    if (act_blk > 0u && !nonempty(dir + "/weights/weight.bin")) return false;
    return true;
}

std::string query_sysctl_string(const char* name, const char* fallback) {
    char buf[256] = {};
    size_t sz = sizeof(buf) - 1u;
    if (::sysctlbyname(name, buf, &sz, nullptr, 0) == 0 && sz > 0u) {
        buf[std::min(sz, sizeof(buf) - 1u)] = '\0';
        std::string s(buf);
        while (!s.empty() && (s.back() == '\0' || std::isspace(static_cast<unsigned char>(s.back())))) {
            s.pop_back();
        }
        if (!s.empty()) return s;
    }
    return std::string(fallback);
}

// Emits a single weight-free CoreML MIL SwiGLU/GeGLU program taking runtime INT8 weight IOSurfaces
// (1..4 internal SRAM-resident branches, batched [1, B, Rsub, H] row-major activations, optional H_64/H_128
// activation FWHT and native sigmoid SiLU or tanh-approx GeGLU). Disk footprint is <= 40 KiB total.
bool emit_dyn_mlp_bundle(const std::string& mlc_dir,
                         uint32_t H, uint32_t I_branch, uint32_t n_branches,
                         uint32_t B_batch, uint32_t R_sub, uint32_t fwht_act_blk,
                         AneMlpAct act) {
    const uint32_t R_total = B_batch * R_sub;
    const bool use_act_fh = (fwht_act_blk > 0u) && ((I_branch % fwht_act_blk) == 0u);
    SplitBlobWriter bw;
    uint64_t oh_a = 0ull;
    if (use_act_fh) {
        const auto hb = make_ane_hadamard_fp16(fwht_act_blk);
        oh_a = bw.add_blob(SplitBlobWriter::kFP16, hb.data(), hb.size() * 2u);
    }

    auto sh4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        return "[" + std::to_string(a) + ", " + std::to_string(b) + ", " +
               std::to_string(c) + ", " + std::to_string(d) + "]";
    };
    const std::string x_sh  = sh4(1u, B_batch, R_sub, H);
    const std::string xm_sh = sh4(1u, B_batch, R_sub, 1u);
    const std::string m_sh  = sh4(1u, B_batch, R_sub, I_branch);
    const std::string wgu_sh = sh4(1u, 1u, H, I_branch);
    const std::string wd_sh  = sh4(1u, 1u, I_branch, H);
    const std::string si_sh  = sh4(1u, 1u, 1u, I_branch);
    const std::string sh_sh  = sh4(1u, 1u, 1u, H);

    std::vector<CoreMLFeatSpec> ins;
    ins.push_back({"xq", {1, B_batch, R_sub, H}, 131080u});
    ins.push_back({"xm", {1, B_batch, R_sub, 1},  65552u});
    for (uint32_t b = 0u; b < n_branches; ++b) {
        const std::string bs = std::to_string(b);
        ins.push_back({"wg" + bs, {1, 1, H, I_branch}, 131080u});
        ins.push_back({"sg" + bs, {1, 1, 1, I_branch},  65552u});
        ins.push_back({"wu" + bs, {1, 1, H, I_branch}, 131080u});
        ins.push_back({"su" + bs, {1, 1, 1, I_branch},  65552u});
        ins.push_back({"wd" + bs, {1, 1, I_branch, H}, 131080u});
        ins.push_back({"sd" + bs, {1, 1, 1, H},         65552u});
    }

    std::ostringstream mil;
    mil << "program(1.3)\n"
        << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3600.16.1\"}, {\"coremlc-version\", \"3600.25.2\"}})]\n"
        << "{\n"
        << "    func main<ios18>(tensor<int8, " << x_sh << "> xq,\n"
        << "                     tensor<fp16, " << xm_sh << "> xm";
    for (uint32_t b = 0u; b < n_branches; ++b) {
        mil << ",\n"
            << "                     tensor<int8, " << wgu_sh << "> wg" << b << ",\n"
            << "                     tensor<fp16, " << si_sh  << "> sg" << b << ",\n"
            << "                     tensor<int8, " << wgu_sh << "> wu" << b << ",\n"
            << "                     tensor<fp16, " << si_sh  << "> su" << b << ",\n"
            << "                     tensor<int8, " << wd_sh  << "> wd" << b << ",\n"
            << "                     tensor<fp16, " << sh_sh  << "> sd" << b;
    }
    mil << ") {\n"
        << "            bool tx = const()[name = string(\"tx\"), val = bool(false)];\n"
        << "            bool ty = const()[name = string(\"ty\"), val = bool(false)];\n"
        << "            fp16 q8_sc = const()[name = string(\"q8_sc\"), val = fp16(0x1.02p-7)];\n"
        << "            string q8_dt = const()[name = string(\"q8_dt\"), val = string(\"int8\")];\n"
        << "            tensor<int32, [1]> ax3 = const()[name = string(\"ax3\"), val = tensor<int32, [1]>([3])];\n"
        << "            bool kd_t = const()[name = string(\"kd_t\"), val = bool(true)];\n"
        << "            fp16 eps_c = const()[name = string(\"eps_c\"), val = fp16(0x1.0p-14)];\n"
        << "            fp16 act_max_c = const()[name = string(\"act_max_c\"), val = fp16("
        << (use_act_fh ? "8184.0" : "65504.0") << ")];\n"
        << "            fp16 act_min_c = const()[name = string(\"act_min_c\"), val = fp16("
        << (use_act_fh ? "-8184.0" : "-65504.0") << ")];\n";
    if (act == AneMlpAct::GeGLU) {
        mil << "            string gelu_m = const()[name = string(\"gelu_m\"), val = string(\"TANH_APPROXIMATION\")];\n";
    } else {
        mil << "            fp16 neg1_c = const()[name = string(\"neg1_c\"), val = fp16(-1.0)];\n"
            << "            fp16 one_c = const()[name = string(\"one_c\"), val = fp16(1.0)];\n"
            << "            fp16 neg11_c = const()[name = string(\"neg11_c\"), val = fp16(-11.0)];\n";
    }
    if (use_act_fh) {
        mil << "            tensor<fp16, " << sh4(1u, 1u, fwht_act_blk, fwht_act_blk)
            << "> h_act = const()[name = string(\"h_act\"), val = tensor<fp16, "
            << sh4(1u, 1u, fwht_act_blk, fwht_act_blk)
            << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << oh_a << ")))];\n"
            << "            tensor<int32, [4]> sh_f0 = const()[name = string(\"sh_f0\"), val = tensor<int32, [4]>([1, "
            << R_total << ", " << (I_branch / fwht_act_blk) << ", " << fwht_act_blk << "])];\n"
            << "            tensor<int32, [4]> sh_f1 = const()[name = string(\"sh_f1\"), val = tensor<int32, [4]>([1, "
            << B_batch << ", " << R_sub << ", " << I_branch << "])];\n";
    }
    mil << "            tensor<fp16, " << x_sh << "> xdq = dequantize(input = xq, scale = q8_sc)[name = string(\"xdq\")];\n";

    for (uint32_t b = 0u; b < n_branches; ++b) {
        const std::string bs = std::to_string(b);
        mil << "            tensor<fp16, " << wgu_sh << "> wgdq" << bs << " = dequantize(input = wg" << bs << ", scale = q8_sc)[name = string(\"wgdq" << bs << "\")];\n"
            << "            tensor<fp16, " << wgu_sh << "> wudq" << bs << " = dequantize(input = wu" << bs << ", scale = q8_sc)[name = string(\"wudq" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> g0_" << bs << " = matmul(transpose_x = tx, transpose_y = ty, x = xdq, y = wgdq" << bs << ")[name = string(\"g0_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> u0_" << bs << " = matmul(transpose_x = tx, transpose_y = ty, x = xdq, y = wudq" << bs << ")[name = string(\"u0_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> g1_" << bs << " = mul(x = g0_" << bs << ", y = sg" << bs << ")[name = string(\"g1_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> g_" << bs << " = mul(x = g1_" << bs << ", y = xm)[name = string(\"g_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> u_" << bs << " = mul(x = u0_" << bs << ", y = su" << bs << ")[name = string(\"u_" << bs << "\")];\n";
        if (act == AneMlpAct::GeGLU) {
            mil << "            tensor<fp16, " << m_sh << "> s_" << bs << " = gelu(mode = gelu_m, x = g_" << bs << ")[name = string(\"s_" << bs << "\")];\n";
        } else {
            mil << "            tensor<fp16, " << m_sh << "> gcl_" << bs << " = maximum(x = g_" << bs << ", y = neg11_c)[name = string(\"gcl_" << bs << "\")];\n"
                << "            tensor<fp16, " << m_sh << "> ng_" << bs << " = mul(x = gcl_" << bs << ", y = neg1_c)[name = string(\"ng_" << bs << "\")];\n"
                << "            tensor<fp16, " << m_sh << "> eg_" << bs << " = exp(x = ng_" << bs << ")[name = string(\"eg_" << bs << "\")];\n"
                << "            tensor<fp16, " << m_sh << "> dn_" << bs << " = add(x = eg_" << bs << ", y = one_c)[name = string(\"dn_" << bs << "\")];\n"
                << "            tensor<fp16, " << m_sh << "> s_" << bs << " = real_div(x = gcl_" << bs << ", y = dn_" << bs << ")[name = string(\"s_" << bs << "\")];\n";
        }
        mil << "            tensor<fp16, " << m_sh << "> act0_" << bs << " = mul(x = s_" << bs << ", y = u_" << bs << ")[name = string(\"act0_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> ac0hi_" << bs << " = minimum(x = act0_" << bs << ", y = act_max_c)[name = string(\"ac0hi_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> ac0cl_" << bs << " = maximum(x = ac0hi_" << bs << ", y = act_min_c)[name = string(\"ac0cl_" << bs << "\")];\n";
        std::string act_nm = "ac0cl_" + bs;
        if (use_act_fh) {
            const std::string f_sh = sh4(1u, R_total, I_branch / fwht_act_blk, fwht_act_blk);
            mil << "            tensor<fp16, " << f_sh << "> af0_" << bs << " = reshape(shape = sh_f0, x = ac0cl_" << bs << ")[name = string(\"af0_" << bs << "\")];\n"
                << "            tensor<fp16, " << f_sh << "> af1_" << bs << " = matmul(transpose_x = tx, transpose_y = ty, x = af0_" << bs << ", y = h_act)[name = string(\"af1_" << bs << "\")];\n"
                << "            tensor<fp16, " << m_sh << "> acth_" << bs << " = reshape(shape = sh_f1, x = af1_" << bs << ")[name = string(\"acth_" << bs << "\")];\n";
            act_nm = "acth_" + bs;
        }
        mil << "            tensor<fp16, " << m_sh << "> aa_" << bs << " = abs(x = " << act_nm << ")[name = string(\"aa_" << bs << "\")];\n"
            << "            tensor<fp16, " << xm_sh << "> am0_" << bs << " = reduce_max(axes = ax3, keep_dims = kd_t, x = aa_" << bs << ")[name = string(\"am0_" << bs << "\")];\n"
            << "            tensor<fp16, " << xm_sh << "> am_" << bs << " = maximum(x = am0_" << bs << ", y = eps_c)[name = string(\"am_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> au_" << bs << " = real_div(x = " << act_nm << ", y = am_" << bs << ")[name = string(\"au_" << bs << "\")];\n"
            << "            tensor<int8, " << m_sh << "> aq_" << bs << " = quantize(input = au_" << bs << ", output_dtype = q8_dt, scale = q8_sc)[name = string(\"aq_" << bs << "\")];\n"
            << "            tensor<fp16, " << m_sh << "> adq_" << bs << " = dequantize(input = aq_" << bs << ", scale = q8_sc)[name = string(\"adq_" << bs << "\")];\n"
            << "            tensor<fp16, " << wd_sh << "> wddq" << bs << " = dequantize(input = wd" << bs << ", scale = q8_sc)[name = string(\"wddq" << bs << "\")];\n"
            << "            tensor<fp16, " << x_sh << "> y0_" << bs << " = matmul(transpose_x = tx, transpose_y = ty, x = adq_" << bs << ", y = wddq" << bs << ")[name = string(\"y0_" << bs << "\")];\n"
            << "            tensor<fp16, " << x_sh << "> y1_" << bs << " = mul(x = y0_" << bs << ", y = sd" << bs << ")[name = string(\"y1_" << bs << "\")];\n"
            << "            tensor<fp16, " << x_sh << "> y2_" << bs << " = mul(x = y1_" << bs << ", y = am_" << bs << ")[name = string(\"y2_" << bs << "\")];\n";
    }
    if (n_branches == 4u) {
        mil << "            tensor<fp16, " << x_sh << "> ys0 = add(x = y2_0, y = y2_1)[name = string(\"ys0\")];\n"
            << "            tensor<fp16, " << x_sh << "> ys1 = add(x = y2_2, y = y2_3)[name = string(\"ys1\")];\n"
            << "            tensor<fp16, " << x_sh << "> ys = add(x = ys0, y = ys1)[name = string(\"ys\")];\n"
            << "            tensor<fp16, " << x_sh << "> y = mul(x = ys, y = xm)[name = string(\"y\")];\n";
    } else if (n_branches == 3u) {
        mil << "            tensor<fp16, " << x_sh << "> ys0 = add(x = y2_0, y = y2_1)[name = string(\"ys0\")];\n"
            << "            tensor<fp16, " << x_sh << "> ys = add(x = ys0, y = y2_2)[name = string(\"ys\")];\n"
            << "            tensor<fp16, " << x_sh << "> y = mul(x = ys, y = xm)[name = string(\"y\")];\n";
    } else if (n_branches == 2u) {
        mil << "            tensor<fp16, " << x_sh << "> ys = add(x = y2_0, y = y2_1)[name = string(\"ys\")];\n"
            << "            tensor<fp16, " << x_sh << "> y = mul(x = ys, y = xm)[name = string(\"y\")];\n";
    } else {
        mil << "            tensor<fp16, " << x_sh << "> y = mul(x = y2_0, y = xm)[name = string(\"y\")];\n";
    }
    mil << "        } -> (y);\n"
        << "}\n";

    const std::string ms = mil.str();
    const std::vector<uint8_t> cmd = make_coremldata_multi(ins, {{"y", {1, B_batch, R_sub, H}, 65552u}});

    const std::string uniq = unique_tmp_suffix();
    const std::string tmp = mlc_dir + ".tmp." + uniq;
    const std::string bak = mlc_dir + ".bak." + uniq;
    std::error_code ec;
    fs::remove_all(tmp, ec);
    ec.clear();
    fs::create_directories(use_act_fh ? (tmp + "/weights") : tmp, ec);
    if (ec) return false;
    if (!write_bytes_fd(tmp + "/model.mil", ms.data(), ms.size()) ||
        !write_bytes_fd(tmp + "/coremldata.bin", cmd.data(), cmd.size()) ||
        (use_act_fh && !bw.write_to(tmp + "/weights/weight.bin"))) {
        fs::remove_all(tmp, ec);
        return false;
    }
    bool had_old = false;
    ec.clear();
    if (fs::exists(mlc_dir, ec) && !ec) {
        fs::rename(mlc_dir, bak, ec);
        if (ec) {
            std::error_code ec2;
            fs::remove_all(tmp, ec2);
            return false;
        }
        had_old = true;
    }
    ec.clear();
    fs::rename(tmp, mlc_dir, ec);
    if (ec) {
        std::error_code ec2;
        if (had_old) fs::rename(bak, mlc_dir, ec2);
        fs::remove_all(tmp, ec2);
        return false;
    }
    if (had_old) {
        std::error_code ec2;
        fs::remove_all(bak, ec2);
    }
    return true;
}

} // namespace

void fwht_block_contig_f32(float* x, uint32_t n, uint32_t blk, float scale) noexcept {
    if (!x || blk == 0u || (blk & (blk - 1u)) != 0u || (n % blk) != 0u) return;
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(blk)));
    for (uint32_t off = 0u; off < n; off += blk) {
        float* v = x + off;
        for (uint32_t h = 1u; h < blk; h <<= 1u) {
            const uint32_t step = h << 1u;
            for (uint32_t i = 0u; i < blk; i += step) {
                for (uint32_t j = 0u; j < h; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + h];
                    v[i + j]     = a + b;
                    v[i + j + h] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) v[i] *= sc;
    }
}

void fwht_block_strided_f32(float* x, uint32_t n, uint32_t blk, float scale) noexcept {
    if (!x || blk == 0u || (blk & (blk - 1u)) != 0u || (n % blk) != 0u) return;
    const uint32_t G = n / blk;
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(blk)));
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
    for (uint32_t i = 0u; i < n; ++i) x[i] *= sc;
}

uint64_t AneSplitEngine::estimated_wired_bytes() const noexcept {
    return ready_ ? dyn_wired_bytes_ : 0ull;
}

AneSplitEngine::AneSplitEngine(MetalContext& ctx,
                               int num_layers,
                               int hidden_size,
                               int intermediate_size,
                               int ane_inter,
                               int block_rows,
                               AneMlpAct act)
    : ctx_(ctx),
      num_layers_(num_layers),
      hidden_size_(hidden_size),
      intermediate_size_(intermediate_size),
      ane_inter_(ane_inter),
      block_rows_(block_rows),
      act_(act) {
    if (num_layers_ <= 0 ||
        hidden_size_ < 64 || (hidden_size_ % 64) != 0 || hidden_size_ > 8192 ||
        intermediate_size_ <= 0 ||
        ane_inter_ <= 0 || ane_inter_ > intermediate_size_ ||
        (ane_inter_ % 64) != 0 || (intermediate_size_ % 64) != 0 ||
        block_rows_ <= 0 || (block_rows_ % 16) != 0) {
        return;
    }
    if (ane_split_want_mono()) {
        num_branches_ = 1;
    } else if (ane_inter_ > 12288 && (ane_inter_ % 256) == 0) {
        num_branches_ = 4;
    } else if (ane_inter_ > 8192 && (ane_inter_ % 192) == 0) {
        num_branches_ = 3;
    } else if (ane_inter_ > 4096 && (ane_inter_ % 128) == 0) {
        num_branches_ = 2;
    } else {
        num_branches_ = 1;
    }
    const int br_i  = ane_inter_ / num_branches_;
    const int cand_in_blk  = (hidden_size_ % 64 == 0) ? 64 : 0;
    const int cand_act_blk = (br_i % 64 == 0) ? 64 : 0;
    if (ane_split_want_fwht() && cand_in_blk > 0 && cand_act_blk > 0) {
        use_fwht_       = true;
        fwht_in_block_  = cand_in_blk;
        fwht_act_block_ = cand_act_blk;
        act_inv_scale_  = ane_hadamard_inv_scale(static_cast<uint32_t>(fwht_act_block_));
    } else {
        use_fwht_       = false;
        fwht_in_block_  = 0;
        fwht_act_block_ = 0;
        act_inv_scale_  = 1.0f;
    }
    init_dynamic();
}

bool AneSplitEngine::init_dynamic() {
    const uint32_t H = static_cast<uint32_t>(hidden_size_);
    const uint32_t n_br = static_cast<uint32_t>(num_branches_);
    const uint32_t I_br = static_cast<uint32_t>(branch_inter());
    const uint32_t rows = static_cast<uint32_t>(block_rows_);
    const uint32_t B_batch = (rows > 256u && (rows % 256u) == 0u) ? (rows / 256u) : 1u;
    const uint32_t R_sub = rows / B_batch;
    const uint32_t act_blk = static_cast<uint32_t>(fwht_act_block_);
    const bool want_wide = (block_rows_ == 256 && hidden_size_ >= 2048);
    const uint32_t wide_rows = want_wide ? 512u : 0u;

    auto ensure_dyn_bundle = [&](uint32_t b_rows, uint32_t b_batch, uint32_t r_sub,
                                 bool force_emit, std::string& out_path, bool& was_cached) -> bool {
        out_path = resolve_ane_dyn_bundle_path(H, static_cast<uint32_t>(ane_inter_), b_rows, n_br, act_blk, act_);
        was_cached = false;
        std::error_code ec;
        fs::create_directories(fs::path(out_path).parent_path(), ec);
        if (ec) return false;
        ScopedFileLock lock;
        if (!lock.acquire(out_path + ".lock")) return false;
        const bool complete = dyn_bundle_complete(out_path, act_blk);
        const bool need_emit = force_emit || !complete;
        bool ok = true;
        if (need_emit) {
            ok = emit_dyn_mlp_bundle(out_path, H, I_br, n_br, b_batch, r_sub, act_blk, act_);
        } else {
            was_cached = true;
        }
        lock.release();
        return ok;
    };

    bool primary_was_cached = false;
    if (!ensure_dyn_bundle(rows, B_batch, R_sub, /*force_emit=*/false, cache_dir_, primary_was_cached)) return false;
    std::string wide_bundle_path;
    bool wide_was_cached = false;
    const bool have_wide_bundle = want_wide &&
        ensure_dyn_bundle(wide_rows, 2u, 256u, /*force_emit=*/false, wide_bundle_path, wide_was_cached);

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        const auto t_load0 = std::chrono::steady_clock::now();
        try {
            uint64_t total_b = 0ull;
            for (int s = 0; s < 2; ++s) {
                in_io_[s]  = create_ane_io_plane_shaped(dev, block_rows_, hidden_size_,
                                                        {1, B_batch, R_sub, H}, /*is_int8=*/true, true);
                xm_io_[s]  = create_ane_io_plane_shaped(dev, block_rows_, 1,
                                                        {1, B_batch, R_sub, 1}, /*is_int8=*/false, true);
                out_io_[s] = create_ane_io_plane_shaped(dev, block_rows_, hidden_size_,
                                                        {1, B_batch, R_sub, H}, /*is_int8=*/false, true);
                total_b += in_io_[s].buffer_bytes + xm_io_[s].buffer_bytes + out_io_[s].buffer_bytes;
                if (have_wide_bundle) {
                    in_io_wide_[s]  = create_ane_io_plane_shaped(dev, static_cast<int>(wide_rows), hidden_size_,
                                                                 {1, 2u, 256u, H}, /*is_int8=*/true, true);
                    xm_io_wide_[s]  = create_ane_io_plane_shaped(dev, static_cast<int>(wide_rows), 1,
                                                                 {1, 2u, 256u, 1}, /*is_int8=*/false, true);
                    out_io_wide_[s] = create_ane_io_plane_shaped(dev, static_cast<int>(wide_rows), hidden_size_,
                                                                 {1, 2u, 256u, H}, /*is_int8=*/false, true);
                    total_b += in_io_wide_[s].buffer_bytes + xm_io_wide_[s].buffer_bytes + out_io_wide_[s].buffer_bytes;
                }
            }
            for (int ws = 0; ws < 2; ++ws) {
                for (uint32_t b = 0u; b < n_br; ++b) {
                    auto& br = w_slots_[ws].br[b];
                    br.wg = create_ane_io_plane_shaped(dev, hidden_size_, static_cast<int>(I_br),
                                                       {1, 1, H, I_br}, /*is_int8=*/true, true);
                    br.sg = create_ane_io_plane_shaped(dev, 1, static_cast<int>(I_br),
                                                       {1, 1, 1, I_br}, /*is_int8=*/false, true);
                    br.wu = create_ane_io_plane_shaped(dev, hidden_size_, static_cast<int>(I_br),
                                                       {1, 1, H, I_br}, /*is_int8=*/true, true);
                    br.su = create_ane_io_plane_shaped(dev, 1, static_cast<int>(I_br),
                                                       {1, 1, 1, I_br}, /*is_int8=*/false, true);
                    br.wd = create_ane_io_plane_shaped(dev, static_cast<int>(I_br), hidden_size_,
                                                       {1, 1, I_br, H}, /*is_int8=*/true, true);
                    br.sd = create_ane_io_plane_shaped(dev, 1, hidden_size_,
                                                       {1, 1, 1, H},    /*is_int8=*/false, true);
                    total_b += br.wg.buffer_bytes + br.sg.buffer_bytes +
                               br.wu.buffer_bytes + br.su.buffer_bytes +
                               br.wd.buffer_bytes + br.sd.buffer_bytes;
                }
            }
            dyn_wired_bytes_ = total_b;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ane-split] Dynamic IOSurface init failed: %s\n", e.what());
            return false;
        }

        auto make_prov = [&](const AneIoPlane& x_p, const AneIoPlane& xm_p, int ws) -> id {
            NSMutableDictionary<NSString*, id>* d = [NSMutableDictionary dictionaryWithCapacity:2u + 6u * n_br];
            d[@"xq"] = (MLMultiArray*)x_p.multi_array;
            d[@"xm"] = (MLMultiArray*)xm_p.multi_array;
            for (uint32_t b = 0u; b < n_br; ++b) {
                NSString* bs = [NSString stringWithFormat:@"%u", b];
                const auto& br = w_slots_[ws].br[b];
                d[[@"wg" stringByAppendingString:bs]] = (MLMultiArray*)br.wg.multi_array;
                d[[@"sg" stringByAppendingString:bs]] = (MLMultiArray*)br.sg.multi_array;
                d[[@"wu" stringByAppendingString:bs]] = (MLMultiArray*)br.wu.multi_array;
                d[[@"su" stringByAppendingString:bs]] = (MLMultiArray*)br.su.multi_array;
                d[[@"wd" stringByAppendingString:bs]] = (MLMultiArray*)br.wd.multi_array;
                d[[@"sd" stringByAppendingString:bs]] = (MLMultiArray*)br.sd.multi_array;
            }
            NSError* err = nil;
            MLDictionaryFeatureProvider* prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:d error:&err];
            if (!prov) {
                std::fprintf(stderr, "[ane-split] Dynamic FeatureProvider init failed: %s\n", ane_ns_err_str(err).c_str());
                return nil;
            }
            return prov;
        };

        for (int s = 0; s < 2; ++s) {
            for (int ws = 0; ws < 2; ++ws) {
                dyn_provider_[s][ws] = make_prov(in_io_[s], xm_io_[s], ws);
                if (!dyn_provider_[s][ws]) return false;
                if (have_wide_bundle) {
                    dyn_provider_wide_[s][ws] = make_prov(in_io_wide_[s], xm_io_wide_[s], ws);
                    if (!dyn_provider_wide_[s][ws]) return false;
                }
            }
            MLPredictionOptions* popts = [[MLPredictionOptions alloc] init];
            popts.outputBackings = @{@"y": (MLMultiArray*)out_io_[s].multi_array};
            pred_opts_[s] = popts;
            if (have_wide_bundle) {
                MLPredictionOptions* popts_w = [[MLPredictionOptions alloc] init];
                popts_w.outputBackings = @{@"y": (MLMultiArray*)out_io_wide_[s].multi_array};
                pred_opts_wide_[s] = popts_w;
            }
            shared_ev_[s] = [dev newSharedEvent];
        }
        dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_queue_t dq = dispatch_queue_create("com.mometal.ane_split.ev", qa);
        ev_queue_ = dq;
        ev_listener_ = [[MTLSharedEventListener alloc] initWithDispatchQueue:dq];

        MLModelConfiguration* mc = [[MLModelConfiguration alloc] init];
        mc.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        auto load_mlc = [&](const std::string& p, std::string& err_out) -> MLModel* {
            NSError* e = nil;
            NSURL* u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
            MLModel* mdl = [MLModel modelWithContentsOfURL:u configuration:mc error:&e];
            if (!mdl) err_out = ane_ns_err_str(e);
            return mdl;
        };
        auto load_mlc_with_repair = [&](const std::string& p, uint32_t b_rows, uint32_t b_batch, uint32_t r_sub,
                                        bool was_cached, std::string& err_out) -> MLModel* {
            MLModel* mdl = load_mlc(p, err_out);
            if (!mdl && was_cached) {
                std::fprintf(stderr, "[ane-split] Cached dynamic ANE bundle failed to load (%s); re-emitting and retrying once.\n",
                             err_out.c_str());
                std::string repaired_path;
                bool ignored_cached = false;
                if (ensure_dyn_bundle(b_rows, b_batch, r_sub, /*force_emit=*/true, repaired_path, ignored_cached)) {
                    err_out.clear();
                    mdl = load_mlc(repaired_path, err_out);
                }
            }
            return mdl;
        };
        std::string le_str;
        MLModel* m = load_mlc_with_repair(cache_dir_, rows, B_batch, R_sub, primary_was_cached, le_str);
        if (!m) {
            std::fprintf(stderr, "[ane-split] Failed loading stateless dynamic ANE model: %s\n", le_str.c_str());
            return false;
        }
        dyn_model_ = m;
        if (have_wide_bundle) {
            std::string le_w_str;
            MLModel* mw = load_mlc_with_repair(wide_bundle_path, wide_rows, 2u, 256u, wide_was_cached, le_w_str);
            if (mw) {
                dyn_model_wide_ = mw;
                wide_block_rows_ = static_cast<int>(wide_rows);
                wide_ready_.store(wide_block_rows_ > block_rows_, std::memory_order_release);
            } else {
                std::fprintf(stderr, "[ane-split] Optional wide-512 dynamic ANE model failed to load (%s); using rows=%d only.\n",
                             le_w_str.c_str(), block_rows_);
                for (int s = 0; s < 2; ++s) {
                    pred_opts_wide_[s] = nil;
                    for (int ws = 0; ws < 2; ++ws) {
                        dyn_provider_wide_[s][ws] = nil;
                    }
                    const uint64_t wb = in_io_wide_[s].buffer_bytes +
                                        xm_io_wide_[s].buffer_bytes +
                                        out_io_wide_[s].buffer_bytes;
                    dyn_wired_bytes_ = (dyn_wired_bytes_ >= wb) ? (dyn_wired_bytes_ - wb) : 0ull;
                    destroy_ane_io_plane(in_io_wide_[s]);
                    destroy_ane_io_plane(xm_io_wide_[s]);
                    destroy_ane_io_plane(out_io_wide_[s]);
                }
            }
        }
        const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        ready_ = true;
        if (has_wide_prefill()) {
            std::fprintf(stderr,
                         "[ane-split] Loaded dual-shape (%d+%d) stateless %s dynamic-INT8 models (I_ane=%d + I_gpu=%d, staging=%.1f MiB, 0B weight cache) in %.1f ms\n",
                         block_rows_, wide_block_rows_, format_name(), ane_inter_, intermediate_size_ - ane_inter_,
                         double(dyn_wired_bytes_) / (1024.0 * 1024.0), load_ms);
        } else {
            std::fprintf(stderr,
                         "[ane-split] Loaded 1 stateless %s dynamic-INT8 model (I_ane=%d + I_gpu=%d, rows=%d, staging=%.1f MiB, 0B weight cache) in %.1f ms\n",
                         format_name(), ane_inter_, intermediate_size_ - ane_inter_, block_rows_,
                         double(dyn_wired_bytes_) / (1024.0 * 1024.0), load_ms);
        }
    }
    return true;
}

void AneSplitEngine::abandon() noexcept {
    if (!sync_) return;
    sync_->generation.fetch_add(1u, std::memory_order_acq_rel);
    sync_->faulted.store(true, std::memory_order_release);
    for (int s = 0; s < 2; ++s) {
        if (shared_ev_[s] != nil && ev_counter_[s] > 0u) {
            monotonic_signal_shared_event(shared_ev_[s], ev_counter_[s], sync_->ev_sig_mtx[s]);
        }
    }
    if (ev_queue_ != nil) {
        dispatch_sync((dispatch_queue_t)ev_queue_, ^{});
    }
}

AneSplitEngine::~AneSplitEngine() {
    if (sync_) {
        sync_->cancelled.store(true, std::memory_order_release);
        sync_->generation.fetch_add(1u, std::memory_order_acq_rel);
        sync_->faulted.store(true, std::memory_order_release);
        for (int s = 0; s < 2; ++s) {
            if (shared_ev_[s] != nil && ev_counter_[s] > 0u) {
                monotonic_signal_shared_event(shared_ev_[s], ev_counter_[s], sync_->ev_sig_mtx[s]);
            }
        }
    }
    wait_warmup();
    @autoreleasepool {
        if (ev_queue_ != nil) {
            dispatch_sync((dispatch_queue_t)ev_queue_, ^{});
        }
        dyn_model_ = nil;
        dyn_model_wide_ = nil;
        ev_listener_ = nil;
        ev_queue_ = nil;
        for (int s = 0; s < 2; ++s) {
            shared_ev_[s] = nil;
            pred_opts_[s] = nil;
            pred_opts_wide_[s] = nil;
            for (int ws = 0; ws < 2; ++ws) {
                dyn_provider_[s][ws] = nil;
                dyn_provider_wide_[s][ws] = nil;
            }
            destroy_ane_io_plane(in_io_[s]);
            destroy_ane_io_plane(xm_io_[s]);
            destroy_ane_io_plane(out_io_[s]);
            destroy_ane_io_plane(in_io_wide_[s]);
            destroy_ane_io_plane(xm_io_wide_[s]);
            destroy_ane_io_plane(out_io_wide_[s]);
            for (int b = 0; b < 4; ++b) {
                destroy_ane_io_plane(w_slots_[s].br[b].wg);
                destroy_ane_io_plane(w_slots_[s].br[b].sg);
                destroy_ane_io_plane(w_slots_[s].br[b].wu);
                destroy_ane_io_plane(w_slots_[s].br[b].su);
                destroy_ane_io_plane(w_slots_[s].br[b].wd);
                destroy_ane_io_plane(w_slots_[s].br[b].sd);
            }
        }
    }
}

AneSplitWideSchedule AneSplitEngine::choose_wide_schedule(uint32_t m, bool has_alt_buf) const noexcept {
    if (!ready() || m < 16u || block_rows_ <= 0) return AneSplitWideSchedule::GpuOnly;
    const uint32_t blk = static_cast<uint32_t>(block_rows_);
    // Fixed-shape ANE conv4d bundles ([1, H, 1, block_rows]) always execute all `block_rows` rows
    // regardless of active `m` (~425 ms for 1H and ~848 ms for 2H at rows=256 on M4 Max).
    // 1-Half beats GPU only when m >= 0.45 * block_rows (floor 32 for blk>=64, 16 otherwise):
    // e.g. m >= 115 for rows=256, m >= 57 for rows=128, m >= 32 for rows=64.
    // 2-Half executes 2 * block_rows ANE rows, so it ONLY wins over 1-Half when m > block_rows.
    const uint32_t min_1h_m = std::max<uint32_t>((blk >= 64u) ? 32u : 16u, (blk * 45u) / 100u);
    if (m <= blk) {
        return (m >= min_1h_m) ? AneSplitWideSchedule::OneHalf : AneSplitWideSchedule::GpuOnly;
    }
    if (has_alt_buf && m <= 2u * blk) {
        return AneSplitWideSchedule::TwoHalf;
    }
    return AneSplitWideSchedule::GpuOnly;
}

uint32_t AneSplitEngine::split_wide_half_a(uint32_t m, uint32_t block_rows) noexcept {
    if (m <= 1u || block_rows == 0u) return 0u;
    uint32_t mA = ((m / 2u) + 4u) & ~7u; // 8-row aligned split nearest to M/2
    if (mA < 8u) mA = (m >= 16u) ? 8u : (m / 2u);
    if (mA > block_rows) mA = block_rows;
    if (m > block_rows && (m - mA) > block_rows) {
        const uint32_t min_a = m - block_rows;
        const uint32_t min_a8 = (min_a + 7u) & ~7u;
        mA = (min_a8 <= block_rows && min_a8 < m) ? min_a8 : min_a;
    }
    if (mA >= m) mA = m / 2u;
    return mA;
}

int AneSplitEngine::balanced_ane_inter_for_rows(int m, int intermediate_size) noexcept {
    if (intermediate_size < 64 || (intermediate_size % 64) != 0) return 0;
    if (intermediate_size == 17408) {
        if (m <= 24) return 6144;
        if (m <= 48) return 10240;
        return 16384;
    }
    const double frac = (m <= 24) ? 0.353 : ((m <= 48) ? 0.588 : 0.941);
    int w = static_cast<int>(std::lround((static_cast<double>(intermediate_size) * frac) / 64.0)) * 64;
    return std::clamp(w, 64, intermediate_size);
}

AneSplitCalResult AneSplitEngine::calibrate_optimal_ane_inter(
    MetalContext& ctx,
    int hidden_size,
    int intermediate_size,
    int block_rows,
    const std::string& quant_key,
    double gpu_full_mlp_ms,
    const std::string& cache_file_override,
    double gpu_non_mlp_ms,
    double gpu_stage_full_ms,
    AneMlpAct act) {
    const auto t_cal0 = std::chrono::steady_clock::now();
    AneSplitCalResult res{};
    res.gpu_full_ms  = gpu_full_mlp_ms;
    res.gpu_stage_ms = (gpu_stage_full_ms > 0.0 && std::isfinite(gpu_stage_full_ms)) ? gpu_stage_full_ms : 0.0;
    auto finish = [&]() -> AneSplitCalResult {
        res.cal_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_cal0).count();
        return res;
    };

    if (hidden_size < 128 || (hidden_size % 64) != 0 || hidden_size > 8192 ||
        intermediate_size < 128 || (intermediate_size % 64) != 0 ||
        block_rows < 16 || (block_rows % 16) != 0 ||
        !(gpu_full_mlp_ms > 0.0) || !std::isfinite(gpu_full_mlp_ms)) {
        return finish();
    }

    (void)quant_key;
    const bool two_half = (gpu_non_mlp_ms > 0.0 && std::isfinite(gpu_non_mlp_ms));
    const double non_mlp_ms = two_half ? gpu_non_mlp_ms : 0.0;
    const bool mono = ane_split_want_mono();
    const bool fwht = ane_split_want_fwht();

    auto target_branches_for = [mono](double inter_f) -> uint32_t {
        if (mono) return 1u;
        if (inter_f > 12288.0) return 4u;
        if (inter_f > 8192.0)  return 3u;
        if (inter_f > 4096.0)  return 2u;
        return 1u;
    };

    const double f0 = (intermediate_size >= 512) ? (two_half ? 0.75 : 0.70) : 0.50;
    const double raw_probe = static_cast<double>(intermediate_size) * f0;
    const int probe_step = 64 * static_cast<int>(target_branches_for(raw_probe));
    int probe_i = static_cast<int>(std::lround(raw_probe / static_cast<double>(probe_step))) * probe_step;
    const int max_probe = (intermediate_size / probe_step) * probe_step;
    probe_i = std::clamp(probe_i, 64, (max_probe >= 64) ? max_probe : intermediate_size);

    uint32_t n_br = 1u;
    if (!mono) {
        if (probe_i > 12288 && (probe_i % 256) == 0)      n_br = 4u;
        else if (probe_i > 8192 && (probe_i % 192) == 0)  n_br = 3u;
        else if (probe_i > 4096 && (probe_i % 128) == 0)  n_br = 2u;
    }
    const uint32_t H = static_cast<uint32_t>(hidden_size);
    const uint32_t I_br = static_cast<uint32_t>(probe_i) / n_br;
    const uint32_t rows = static_cast<uint32_t>(block_rows);
    const uint32_t B_batch = (rows > 256u && (rows % 256u) == 0u) ? (rows / 256u) : 1u;
    const uint32_t R_sub = rows / B_batch;
    const uint32_t act_blk = (fwht && (H % 64u) == 0u && (I_br % 64u) == 0u) ? 64u : 0u;

    const std::string chip  = query_sysctl_string("machdep.cpu.brand_string", "AppleSilicon");
    const std::string osver = query_sysctl_string("kern.osversion", "unknown");
    const std::string cal_key = "v5|" + chip + "|" + osver +
                                "|h" + std::to_string(H) +
                                "|pi" + std::to_string(probe_i) +
                                "|r" + std::to_string(block_rows) +
                                "|b" + std::to_string(n_br) +
                                "|fh" + std::to_string(act_blk) +
                                "|m" + (mono ? "1" : "0") +
                                "|f" + (fwht ? "1" : "0") +
                                ((act == AneMlpAct::GeGLU) ? "|a1" : "");
    const std::string cache_path = cache_file_override.empty()
        ? (resolve_ane_cache_root() + "/split_cal_v1.json")
        : cache_file_override;

    // 1. Check persistent hardware-intrinsic ANE probe cache (<0.5 ms warm hit).
    //    Only `ane_probe_ms` is cached; the O(1) roofline balance solver always runs live below.
    double probe_ms = 0.0;
    bool probe_ok = false;
    {
        std::error_code ec;
        if (fs::is_regular_file(cache_path, ec) && !ec) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (ifs) {
                std::string raw((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
                try {
                    const Json root = parse_json(raw);
                    if (root.is_object() && root.contains(cal_key)) {
                        const Json& e = root[cal_key];
                        if (e.is_object() && e.contains("ane_probe_ms")) {
                            const double cached_probe = e["ane_probe_ms"].as_double(0.0);
                            if (cached_probe > 0.0 && std::isfinite(cached_probe)) {
                                probe_ms = cached_probe;
                                probe_ok = true;
                                res.from_cache = true;
                            }
                        }
                    }
                } catch (...) {
                    // Corrupt or truncated cache file: re-calibrate below.
                }
            }
        }
    }

    // 2. Single-point cold ANE probe on a stateless dynamic-INT8 bundle when not cached.
    if (!probe_ok) {
        const std::string bundle_path = resolve_ane_dyn_bundle_path(
            H, static_cast<uint32_t>(probe_i), rows, n_br, act_blk, act);
        bool probe_bundle_cached = false;
        {
            std::error_code ec;
            fs::create_directories(fs::path(bundle_path).parent_path(), ec);
            if (ec) return finish();
            ScopedFileLock lock;
            if (!lock.acquire(bundle_path + ".lock")) return finish();
            bool ok = true;
            if (!dyn_bundle_complete(bundle_path, act_blk)) {
                ok = emit_dyn_mlp_bundle(bundle_path, H, I_br, n_br, B_batch, R_sub, act_blk, act);
            } else {
                probe_bundle_cached = true;
            }
            lock.release();
            if (!ok) return finish();
        }

        @autoreleasepool {
            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
            AneIoPlane in_io{}, xm_io{}, out_io{};
            AneDynWeightBranch brs[4]{};
            struct PlaneCleanup {
                AneIoPlane* in_p;
                AneIoPlane* xm_p;
                AneIoPlane* out_p;
                AneDynWeightBranch* b;
                ~PlaneCleanup() {
                    destroy_ane_io_plane(*in_p);
                    destroy_ane_io_plane(*xm_p);
                    destroy_ane_io_plane(*out_p);
                    for (int i = 0; i < 4; ++i) {
                        destroy_ane_io_plane(b[i].wg);
                        destroy_ane_io_plane(b[i].sg);
                        destroy_ane_io_plane(b[i].wu);
                        destroy_ane_io_plane(b[i].su);
                        destroy_ane_io_plane(b[i].wd);
                        destroy_ane_io_plane(b[i].sd);
                    }
                }
            } cleanup{&in_io, &xm_io, &out_io, brs};

            try {
                @try {
                    in_io  = create_ane_io_plane_shaped(dev, block_rows, hidden_size,
                                                        {1, B_batch, R_sub, H}, /*is_int8=*/true, true);
                    xm_io  = create_ane_io_plane_shaped(dev, block_rows, 1,
                                                        {1, B_batch, R_sub, 1}, /*is_int8=*/false, true);
                    out_io = create_ane_io_plane_shaped(dev, block_rows, hidden_size,
                                                        {1, B_batch, R_sub, H}, /*is_int8=*/false, true);
                    auto fill_f16_one = [](const AneIoPlane& p) {
                        if (p.mtl_buffer == nil) return;
                        uint16_t* ptr = static_cast<uint16_t*>([(id<MTLBuffer>)p.mtl_buffer contents]);
                        const size_t n = p.buffer_bytes / sizeof(uint16_t);
                        for (size_t k = 0; k < n; ++k) ptr[k] = 0x3C00u; // 1.0h
                    };
                    auto fill_i8_pattern = [](const AneIoPlane& p) {
                        if (p.mtl_buffer == nil) return;
                        std::memset([(id<MTLBuffer>)p.mtl_buffer contents], 1, p.buffer_bytes);
                    };
                    fill_i8_pattern(in_io);
                    fill_f16_one(xm_io);
                    for (uint32_t b = 0u; b < n_br; ++b) {
                        brs[b].wg = create_ane_io_plane_shaped(dev, hidden_size, static_cast<int>(I_br),
                                                               {1, 1, H, I_br}, /*is_int8=*/true, true);
                        brs[b].sg = create_ane_io_plane_shaped(dev, 1, static_cast<int>(I_br),
                                                               {1, 1, 1, I_br}, /*is_int8=*/false, true);
                        brs[b].wu = create_ane_io_plane_shaped(dev, hidden_size, static_cast<int>(I_br),
                                                               {1, 1, H, I_br}, /*is_int8=*/true, true);
                        brs[b].su = create_ane_io_plane_shaped(dev, 1, static_cast<int>(I_br),
                                                               {1, 1, 1, I_br}, /*is_int8=*/false, true);
                        brs[b].wd = create_ane_io_plane_shaped(dev, static_cast<int>(I_br), hidden_size,
                                                               {1, 1, I_br, H}, /*is_int8=*/true, true);
                        brs[b].sd = create_ane_io_plane_shaped(dev, 1, hidden_size,
                                                               {1, 1, 1, H}, /*is_int8=*/false, true);
                        fill_i8_pattern(brs[b].wg); fill_f16_one(brs[b].sg);
                        fill_i8_pattern(brs[b].wu); fill_f16_one(brs[b].su);
                        fill_i8_pattern(brs[b].wd); fill_f16_one(brs[b].sd);
                    }

                    NSMutableDictionary<NSString*, id>* d = [NSMutableDictionary dictionaryWithCapacity:2u + 6u * n_br];
                    d[@"xq"] = (MLMultiArray*)in_io.multi_array;
                    d[@"xm"] = (MLMultiArray*)xm_io.multi_array;
                    for (uint32_t b = 0u; b < n_br; ++b) {
                        NSString* bs = [NSString stringWithFormat:@"%u", b];
                        d[[@"wg" stringByAppendingString:bs]] = (MLMultiArray*)brs[b].wg.multi_array;
                        d[[@"sg" stringByAppendingString:bs]] = (MLMultiArray*)brs[b].sg.multi_array;
                        d[[@"wu" stringByAppendingString:bs]] = (MLMultiArray*)brs[b].wu.multi_array;
                        d[[@"su" stringByAppendingString:bs]] = (MLMultiArray*)brs[b].su.multi_array;
                        d[[@"wd" stringByAppendingString:bs]] = (MLMultiArray*)brs[b].wd.multi_array;
                        d[[@"sd" stringByAppendingString:bs]] = (MLMultiArray*)brs[b].sd.multi_array;
                    }
                    NSError* err = nil;
                    MLDictionaryFeatureProvider* prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:d error:&err];
                    if (prov == nil) {
                        std::fprintf(stderr, "[ane-split] Calibration feature provider failed: %s\n", ane_ns_err_str(err).c_str());
                    } else {
                        MLPredictionOptions* popts = [[MLPredictionOptions alloc] init];
                        popts.outputBackings = @{@"y": (MLMultiArray*)out_io.multi_array};
                        MLModelConfiguration* mc = [[MLModelConfiguration alloc] init];
                        mc.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bundle_path.c_str()]];
                        MLModel* model = [MLModel modelWithContentsOfURL:url configuration:mc error:&err];
                        if (model == nil && probe_bundle_cached) {
                            ScopedFileLock lock;
                            if (lock.acquire(bundle_path + ".lock")) {
                                const bool reemit_ok = emit_dyn_mlp_bundle(bundle_path, H, I_br, n_br, B_batch, R_sub, act_blk, act);
                                lock.release();
                                if (reemit_ok) {
                                    err = nil;
                                    model = [MLModel modelWithContentsOfURL:url configuration:mc error:&err];
                                }
                            }
                        }
                        if (model == nil) {
                            std::fprintf(stderr, "[ane-split] Calibration MLModel load failed (%s): %s\n",
                                         bundle_path.c_str(), ane_ns_err_str(err).c_str());
                        } else {
                            // 1 warmup + 3 timed runs -> median ms
                            id<MLFeatureProvider> wout = [model predictionFromFeatures:prov options:popts error:&err];
                            if (wout == nil || err != nil) {
                                std::fprintf(stderr, "[ane-split] Calibration warmup prediction failed: %s\n",
                                             ane_ns_err_str(err).c_str());
                            } else {
                                std::array<double, 3> samples{};
                                bool all_ok = true;
                                for (size_t it = 0; it < samples.size(); ++it) {
                                    const auto tp0 = std::chrono::steady_clock::now();
                                    id<MLFeatureProvider> pout = [model predictionFromFeatures:prov options:popts error:&err];
                                    const auto tp1 = std::chrono::steady_clock::now();
                                    if (pout == nil || err != nil) {
                                        std::fprintf(stderr, "[ane-split] Calibration timed prediction %zu failed: %s\n",
                                                     it, ane_ns_err_str(err).c_str());
                                        all_ok = false;
                                        break;
                                    }
                                    samples[it] = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                                }
                                if (all_ok) {
                                    std::sort(samples.begin(), samples.end());
                                    probe_ms = samples[1];
                                    probe_ok = (probe_ms > 0.0 && std::isfinite(probe_ms));
                                }
                            }
                        }
                    }
                } @catch (NSException* ex) {
                    std::fprintf(stderr, "[ane-split] Calibration NSException: %s (%s)\n",
                                 ex.name ? ex.name.UTF8String : "unknown",
                                 ex.reason ? ex.reason.UTF8String : "");
                    probe_ok = false;
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[ane-split] Calibration exception: %s\n", ex.what());
                probe_ok = false;
            } catch (...) {
                std::fprintf(stderr, "[ane-split] Calibration unknown exception\n");
                probe_ok = false;
            }
        }
    }

    if (!probe_ok) return finish();
    res.ane_probe_ms = probe_ms;

    // 3. Staging-aware closed-form roofline balance solver (always evaluated live against caller's GPU timings):
    //    - 2-Half (overlapped): staging of layer L+1 runs once per 2 halves on GPU (0.5 * f * T_stage per half):
    //        t_gpu(f) = (1 - f) * T_gpu + T_non_mlp + 0.5 * f * T_stage
    //        t_ane(f) = t_ovh + f * k_ane
    //      Balance: f* = (T_gpu + T_non_mlp - t_ovh) / (T_gpu - 0.5 * T_stage + k_ane)   (if 0.5 * T_stage < T_gpu)
    //    - 1-Half (serial staging before fork):
    //        t_layer(f) = f * T_stage + max((1 - f) * T_gpu, t_ovh + f * k_ane)
    //      Exact global minimizer (for T_stage < T_gpu): f* = (T_gpu - t_ovh) / (T_gpu + k_ane)
    constexpr double t_ovh = 0.25;
    const double f0_eff = static_cast<double>(probe_i) / static_cast<double>(intermediate_size);
    const double k_ane  = std::max(0.05, probe_ms - t_ovh) / std::max(0.05, f0_eff);
    const double t_st   = res.gpu_stage_ms;
    const double gpu_tot_ms = gpu_full_mlp_ms + non_mlp_ms;

    auto eval_par_ms = [&](double f) -> double {
        if (two_half) {
            return std::max((1.0 - f) * gpu_full_mlp_ms + non_mlp_ms + 0.5 * f * t_st,
                            t_ovh + f * k_ane) + 0.15;
        }
        return f * t_st + std::max((1.0 - f) * gpu_full_mlp_ms, t_ovh + f * k_ane) + 0.15;
    };

    const bool stage_beats_gpu = two_half ? (0.5 * t_st >= gpu_full_mlp_ms) : (t_st >= gpu_full_mlp_ms);
    const double denom = two_half
        ? (gpu_full_mlp_ms - 0.5 * t_st + k_ane)
        : (gpu_full_mlp_ms + k_ane);
    const double f_star = (!stage_beats_gpu && denom > 0.05)
        ? ((gpu_tot_ms - t_ovh) / denom)
        : 0.0;
    const double t_par = eval_par_ms(std::clamp(f_star, 0.0, 1.0));

    if (stage_beats_gpu || gpu_full_mlp_ms <= t_ovh || f_star <= 0.15 || t_par >= 0.94 * gpu_tot_ms) {
        res.ane_inter = 0;
    } else {
        const double f_clamped = std::clamp(f_star, 0.25, 0.85);
        const double raw_cand = static_cast<double>(intermediate_size) * f_clamped;
        const int cand_step = 64 * static_cast<int>(target_branches_for(raw_cand));
        const int cand = static_cast<int>(std::lround(raw_cand / static_cast<double>(cand_step))) * cand_step;
        const int max_cand = std::max(64, intermediate_size - 64);
        const int max_cand_aligned = (max_cand / cand_step) * cand_step;
        const int upper_cand = (max_cand_aligned >= 64) ? max_cand_aligned : max_cand;
        const int chosen = std::clamp(cand, 64, upper_cand);
        const double f_actual = static_cast<double>(chosen) / static_cast<double>(intermediate_size);
        res.ane_inter = (eval_par_ms(f_actual) < 0.96 * gpu_tot_ms) ? chosen : 0;
    }

    // 4. Atomically persist hardware-intrinsic probe measurement on cold miss (skip if lock cannot be acquired).
    if (!res.from_cache) {
        std::error_code ec;
        const fs::path cp(cache_path);
        if (!cp.parent_path().empty()) {
            fs::create_directories(cp.parent_path(), ec);
        }
        ScopedFileLock lock;
        if (lock.acquire(cache_path + ".lock")) {
            Json::Object root_obj;
            ec.clear();
            if (fs::is_regular_file(cache_path, ec) && !ec) {
                std::ifstream ifs(cache_path, std::ios::binary);
                if (ifs) {
                    std::string raw((std::istreambuf_iterator<char>(ifs)),
                                    std::istreambuf_iterator<char>());
                    try {
                        const Json parsed = parse_json(raw);
                        if (parsed.is_object()) root_obj = parsed.as_object();
                    } catch (...) {}
                }
            }
            Json::Object entry;
            entry.insert_or_assign("ane_probe_ms", Json(probe_ms));
            root_obj.insert_or_assign(cal_key, Json(std::move(entry)));
            std::string serialized;
            Json(std::move(root_obj)).dump_into(serialized, /*sort_keys=*/true, /*spaced=*/false);
            serialized.push_back('\n');

            const std::string tmp = cache_path + ".tmp." + unique_tmp_suffix();
            if (write_bytes_fd(tmp, serialized.data(), serialized.size())) {
                ec.clear();
                fs::rename(tmp, cache_path, ec);
                if (ec) fs::remove(tmp, ec);
            } else {
                fs::remove(tmp, ec);
            }
            lock.release();
        }
    }

    return finish();
}

void AneSplitEngine::start_warmup_async() {
    std::lock_guard<std::mutex> lk(warmup_mtx_);
    if (!ready_ || warmup_started_) return;
    warmup_started_ = true;
    warmup_thread_ = std::thread([this]() { run_warmup(); });
}

void AneSplitEngine::wait_warmup() {
    std::lock_guard<std::mutex> lk(warmup_mtx_);
    if (warmup_thread_.joinable()) {
        warmup_thread_.join();
    }
}

void AneSplitEngine::run_warmup() {
    try {
        @autoreleasepool {
            @try {
                const auto t0 = std::chrono::steady_clock::now();
                auto warm_one = [&](MLModel* m, id<MLFeatureProvider> prov, MLPredictionOptions* popts,
                                    void* expect_pb, const char* tag) -> bool {
                    if (sync_->cancelled.load(std::memory_order_acquire)) return false;
                    NSError* e = nil;
                    id<MLFeatureProvider> res = [m predictionFromFeatures:prov options:popts error:&e];
                    if (!res || e) {
                        std::fprintf(stderr, "[ane-split] Dynamic ANE warmup (%s) failed: %s\n", tag, ane_ns_err_str(e).c_str());
                        return false;
                    }
                    MLFeatureValue* fv = [res featureValueForName:@"y"];
                    MLMultiArray* arr = fv ? fv.multiArrayValue : nil;
                    if (!arr || !same_backing_iosurface(arr.pixelBuffer, expect_pb)) {
                        std::fprintf(stderr, "[ane-split] CoreML declined zero-copy IOSurface outputBackings (dynamic %s); disabling.\n", tag);
                        return false;
                    }
                    return true;
                };
                for (int s = 0; s < 2; ++s) {
                    if (sync_->cancelled.load(std::memory_order_acquire)) return;
                    const char* tag = (s == 0) ? "primary/slot0" : "primary/slot1";
                    if (!warm_one((MLModel*)dyn_model_, (id<MLFeatureProvider>)dyn_provider_[s][0],
                                  (MLPredictionOptions*)pred_opts_[s], out_io_[s].pixel_buffer, tag)) {
                        if (!sync_->cancelled.load(std::memory_order_acquire)) {
                            sync_->faulted.store(true, std::memory_order_release);
                        }
                        return;
                    }
                }
                if (dyn_model_wide_ != nil) {
                    bool wide_ok = true;
                    try {
                        @try {
                            for (int s = 0; s < 2; ++s) {
                                if (sync_->cancelled.load(std::memory_order_acquire)) return;
                                const char* tag = (s == 0) ? "wide512/slot0" : "wide512/slot1";
                                if (!warm_one((MLModel*)dyn_model_wide_, (id<MLFeatureProvider>)dyn_provider_wide_[s][0],
                                              (MLPredictionOptions*)pred_opts_wide_[s], out_io_wide_[s].pixel_buffer, tag)) {
                                    wide_ok = false;
                                    break;
                                }
                            }
                        } @catch (NSException* ex) {
                            std::fprintf(stderr, "[ane-split] Dynamic ANE warmup (wide512) threw NSException: %s\n",
                                         ane_ns_ex_str(ex).c_str());
                            wide_ok = false;
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[ane-split] Dynamic ANE warmup (wide512) threw exception: %s\n", e.what());
                        wide_ok = false;
                    } catch (...) {
                        std::fprintf(stderr, "[ane-split] Dynamic ANE warmup (wide512) threw unknown exception\n");
                        wide_ok = false;
                    }
                    if (!wide_ok) {
                        wide_ready_.store(false, std::memory_order_release);
                    }
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[ane-split] Warmed up stateless dynamic ANE model%s in %.1f ms\n",
                             wide_ready_.load(std::memory_order_acquire) ? "s (256+512)" : "", ms);
            } @catch (NSException* ex) {
                std::fprintf(stderr, "[ane-split] Dynamic ANE warmup threw NSException: %s\n", ane_ns_ex_str(ex).c_str());
                sync_->faulted.store(true, std::memory_order_release);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ane-split] Dynamic ANE warmup threw exception: %s\n", e.what());
        sync_->faulted.store(true, std::memory_order_release);
    } catch (...) {
        std::fprintf(stderr, "[ane-split] Dynamic ANE warmup threw unknown exception\n");
        sync_->faulted.store(true, std::memory_order_release);
    }
}

void AneSplitEngine::schedule_layer_event(int /*layer*/, uint64_t wait_val, uint64_t signal_val, int active_tokens,
                                          int slot, int w_slot, bool wide) {
    const int s = slot & 1;
    const int ws = w_slot & 1;
    std::shared_ptr<SyncState> sync = sync_;
    id<MTLSharedEvent> ev = (id<MTLSharedEvent>)shared_ev_[s];
    MTLSharedEventListener* lis = (MTLSharedEventListener*)ev_listener_;

    if (wait_val > ev_counter_[s])   ev_counter_[s] = wait_val;
    if (signal_val > ev_counter_[s]) ev_counter_[s] = signal_val;

    if (ev == nil) {
        if (sync) sync->faulted.store(true, std::memory_order_release);
        return;
    }

    if (wide && !has_wide_prefill()) {
        sync->faulted.store(true, std::memory_order_release);
        if (!sync->cancelled.load(std::memory_order_acquire)) {
            monotonic_signal_shared_event(ev, signal_val, sync->ev_sig_mtx[s]);
        }
        return;
    }

    const bool use_w = wide;
    MLModel* m = (MLModel*)(use_w ? dyn_model_wide_ : dyn_model_);
    id<MLFeatureProvider> prov = (id<MLFeatureProvider>)(use_w ? dyn_provider_wide_[s][ws] : dyn_provider_[s][ws]);
    MLPredictionOptions* popts = (MLPredictionOptions*)(use_w ? pred_opts_wide_[s] : pred_opts_[s]);
    MLMultiArray* expect_arr = (MLMultiArray*)(use_w ? out_io_wide_[s] : out_io_[s]).multi_array;
    void* expect_pb = (use_w ? out_io_wide_[s] : out_io_[s]).pixel_buffer;

    if (lis == nil || m == nil || prov == nil || popts == nil || expect_arr == nil || expect_pb == nullptr ||
        sync->cancelled.load(std::memory_order_acquire) ||
        sync->faulted.load(std::memory_order_acquire)) {
        sync->faulted.store(true, std::memory_order_release);
        if (!sync->cancelled.load(std::memory_order_acquire)) {
            monotonic_signal_shared_event(ev, signal_val, sync->ev_sig_mtx[s]);
        }
        return;
    }

    const uint64_t gen = sync->generation.load(std::memory_order_acquire);

    @try {
        [ev notifyListener:lis atValue:wait_val block:^(id<MTLSharedEvent> ecb, uint64_t) {
            if (sync->cancelled.load(std::memory_order_acquire)) {
                return;
            }
            if (gen != sync->generation.load(std::memory_order_acquire) ||
                sync->faulted.load(std::memory_order_acquire)) {
                monotonic_signal_shared_event(ecb, signal_val, sync->ev_sig_mtx[s]);
                return;
            }
            @autoreleasepool {
                try {
                    @try {
                        NSError* err = nil;
                        id<MLFeatureProvider> res = [m predictionFromFeatures:prov options:popts error:&err];
                        if (!res || err) {
                            sync->faulted.store(true, std::memory_order_release);
                        } else {
                            MLFeatureValue* fv = [res featureValueForName:@"y"];
                            MLMultiArray* arr = fv ? fv.multiArrayValue : nil;
                            void* want_pb = expect_arr.pixelBuffer ? static_cast<void*>(expect_arr.pixelBuffer) : expect_pb;
                            if (!arr || !same_backing_iosurface(arr.pixelBuffer, want_pb)) {
                                sync->faulted.store(true, std::memory_order_release);
                            } else {
                                sync->offload_calls.fetch_add(1u, std::memory_order_relaxed);
                                sync->offload_tokens.fetch_add(
                                    static_cast<uint64_t>(std::max(0, active_tokens)),
                                    std::memory_order_relaxed);
                            }
                        }
                    } @catch (NSException*) {
                        sync->faulted.store(true, std::memory_order_release);
                    }
                } catch (...) {
                    sync->faulted.store(true, std::memory_order_release);
                }
            }
            monotonic_signal_shared_event(ecb, signal_val, sync->ev_sig_mtx[s]);
        }];
    } @catch (NSException*) {
        sync->faulted.store(true, std::memory_order_release);
        if (!sync->cancelled.load(std::memory_order_acquire)) {
            monotonic_signal_shared_event(ev, signal_val, sync->ev_sig_mtx[s]);
        }
    }
}

} // namespace mi
