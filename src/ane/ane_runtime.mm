#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "ane_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sys/sysctl.h>
#include <unistd.h>
#include <vector>

namespace mi {

namespace {

constexpr OSType kOneComponent16Half = 0x4C303068; // 'L00h': one FP16 component

struct CvPbHolder {
    CVPixelBufferRef pb = nullptr;
    explicit CvPbHolder(CVPixelBufferRef p) : pb(p) {
        if (pb) CVPixelBufferRetain(pb);
    }
    ~CvPbHolder() {
        if (pb) {
            CVPixelBufferRelease(pb);
            pb = nullptr;
        }
    }
    CvPbHolder(const CvPbHolder&) = delete;
    CvPbHolder& operator=(const CvPbHolder&) = delete;
};

} // namespace

std::string ane_ns_err_str(id err, const char* fallback) {
    NSError* e = (NSError*)err;
    if (e) {
        const char* s = [[e localizedDescription] UTF8String];
        if (s && s[0] != '\0') return std::string(s);
    }
    return std::string(fallback ? fallback : "unknown error");
}

std::string ane_ns_ex_str(id ex) {
    NSException* e = (NSException*)ex;
    if (e) {
        NSString* reason = e.reason ?: e.name;
        if (reason) {
            const char* s = [reason UTF8String];
            if (s && s[0] != '\0') return std::string(s);
        }
    }
    return "NSException";
}

std::string detect_ane_arch() {
    static const std::string cached = []() -> std::string {
        // Defect 57 (M0): derive ANE generation solely from public sysctl brand string
        // (zero PrivateFrameworks dlopen or private Objective-C class lookups).
        char brand[128] = {};
        size_t bsz = sizeof(brand) - 1u;
        if (::sysctlbyname("machdep.cpu.brand_string", brand, &bsz, nullptr, 0) == 0 && bsz > 0u) {
            brand[std::min(bsz, sizeof(brand) - 1u)] = '\0';
            std::string lo(brand);
            for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            size_t pos = 0u;
            while ((pos = lo.find("apple m", pos)) != std::string::npos) {
                size_t i = pos + 7u;
                int m_gen = 0;
                bool any = false;
                while (i < lo.size() && std::isdigit(static_cast<unsigned char>(lo[i]))) {
                    if (m_gen > 1000) {
                        any = false;
                        break;
                    }
                    m_gen = m_gen * 10 + (lo[i] - '0');
                    any = true;
                    ++i;
                }
                if (any && m_gen >= 1 && m_gen <= 99 &&
                    (i == lo.size() || !std::isalnum(static_cast<unsigned char>(lo[i])))) {
                    return "h" + std::to_string(12 + m_gen);
                }
                ++pos;
            }
        }
        return "";
    }();
    return cached;
}

AneIoPlane create_ane_io_plane(id device, int seq_rows, int channels, bool conv4d,
                               bool require_mtl_buffer) {
    if (seq_rows <= 0 || channels <= 0 || device == nil) {
        throw std::invalid_argument("create_ane_io_plane: invalid device or dimensions");
    }
    const int width  = conv4d ? seq_rows : channels;
    const int height = conv4d ? channels : seq_rows;
    const std::vector<int64_t> shape = conv4d
        ? std::vector<int64_t>{1, channels, 1, seq_rows}
        : std::vector<int64_t>{seq_rows, channels};
    return create_ane_io_plane_shaped(device, height, width, shape, /*is_int8=*/false, require_mtl_buffer);
}

AneIoPlane create_ane_io_plane_shaped(id device, int height, int width,
                                      const std::vector<int64_t>& shape,
                                      bool is_int8, bool require_mtl_buffer) {
    AneIoPlane b{};
    if (width <= 0 || height <= 0 || shape.empty() || device == nil) {
        throw std::invalid_argument("create_ane_io_plane_shaped: invalid device, shape, or dimensions");
    }
    int64_t lead_prod = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        const int64_t d = shape[i];
        if (d <= 0) {
            throw std::invalid_argument("create_ane_io_plane_shaped: shape dimensions must be positive");
        }
        if (i + 1u < shape.size()) {
            if (d > static_cast<int64_t>(height) || lead_prod > static_cast<int64_t>(height) / d) {
                throw std::invalid_argument("create_ane_io_plane_shaped: leading shape product does not match height");
            }
            lead_prod *= d;
        }
    }
    if (shape.back() != static_cast<int64_t>(width) || lead_prod != static_cast<int64_t>(height)) {
        throw std::invalid_argument("create_ane_io_plane_shaped: shape does not match (height, width)");
    }

    CVPixelBufferRef pb = nullptr;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey  : @YES
    };
    const OSType pix_fmt = is_int8 ? kCVPixelFormatType_OneComponent8 : kOneComponent16Half;
    const size_t elem_sz = is_int8 ? sizeof(int8_t) : sizeof(uint16_t);
    const CVReturn st = CVPixelBufferCreate(
        kCFAllocatorDefault,
        static_cast<size_t>(width),
        static_cast<size_t>(height),
        pix_fmt,
        (__bridge CFDictionaryRef)attrs,
        &pb
    );
    if (st != kCVReturnSuccess || !pb) {
        throw std::runtime_error("CVPixelBufferCreate failed for shaped ANE IOSurface (status=" + std::to_string(st) + ")");
    }
    struct PbReleaseGuard {
        CVPixelBufferRef ref = nullptr;
        ~PbReleaseGuard() { if (ref) CVPixelBufferRelease(ref); }
    } pb_guard{pb};
    b.pixel_buffer = pb;

    const CVReturn lock_st = CVPixelBufferLockBaseAddress(pb, 0);
    if (lock_st != kCVReturnSuccess) {
        throw std::runtime_error("CVPixelBufferLockBaseAddress failed (status=" + std::to_string(lock_st) + ")");
    }
    void* pb_base = CVPixelBufferGetBaseAddress(pb);
    const size_t pb_bpr = CVPixelBufferGetBytesPerRow(pb);
    IOSurfaceRef surf = CVPixelBufferGetIOSurface(pb);
    void* sf_base = surf ? IOSurfaceGetBaseAddress(surf) : nullptr;
    if (!pb_base || pb_bpr < static_cast<size_t>(width) * elem_sz) {
        CVPixelBufferUnlockBaseAddress(pb, 0);
        throw std::runtime_error("CVPixelBufferGetBaseAddress/BytesPerRow invalid");
    }
    std::memset(pb_base, 0, pb_bpr * static_cast<size_t>(height));
    CVPixelBufferUnlockBaseAddress(pb, 0);

    if (!surf) {
        throw std::runtime_error("CVPixelBufferGetIOSurface returned null");
    }

    NSMutableArray<NSNumber*>* ns_shape = [NSMutableArray arrayWithCapacity:shape.size()];
    for (int64_t d : shape) [ns_shape addObject:@(d)];
    b.multi_array = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:ns_shape];
    if (!b.multi_array) {
        throw std::runtime_error("MLMultiArray initWithPixelBuffer failed for shaped ANE IOSurface");
    }

    id<MTLDevice> dev = (id<MTLDevice>)device;
    const size_t plane_cnt = IOSurfaceGetPlaneCount(surf);
    const size_t sf_bpr    = IOSurfaceGetBytesPerRow(surf);
    const size_t alloc_sz  = IOSurfaceGetAllocSize(surf);
    const size_t page_sz   = static_cast<size_t>(::getpagesize());
    const size_t min_bytes = sf_bpr * static_cast<size_t>(height);
    b.bytes_per_row        = sf_bpr;

    if (plane_cnt <= 1u &&
        sf_base != nullptr && sf_base == pb_base &&
        sf_bpr == pb_bpr &&
        sf_bpr >= static_cast<size_t>(width) * elem_sz &&
        (sf_bpr % elem_sz) == 0u &&
        alloc_sz >= min_bytes &&
        page_sz > 0u &&
        (reinterpret_cast<uintptr_t>(sf_base) % page_sz) == 0u &&
        alloc_sz <= std::numeric_limits<size_t>::max() - (page_sz - 1u)) {
        const size_t aligned_sz = ((alloc_sz + page_sz - 1u) / page_sz) * page_sz;
        auto pb_holder = std::make_shared<CvPbHolder>(pb);
        __block std::shared_ptr<CvPbHolder> block_holder = pb_holder;
        id<MTLBuffer> mbuf = [dev newBufferWithBytesNoCopy:sf_base
                                                    length:aligned_sz
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void*, NSUInteger) {
                                                   block_holder.reset();
                                               }];
        if (mbuf) {
            b.mtl_buffer = mbuf;
            b.buffer_bytes = aligned_sz;
        }
    }

    if (require_mtl_buffer && b.mtl_buffer == nil) {
        throw std::runtime_error("Shaped ANE IOSurface is not page-aligned single-plane memory or no-copy MTLBuffer failed");
    }

    pb_guard.ref = nullptr;
    return b;
}

void destroy_ane_io_plane(AneIoPlane& p) noexcept {
    p.mtl_buffer = nil;
    p.multi_array = nil;
    p.bytes_per_row = 0;
    p.buffer_bytes = 0;
    if (p.pixel_buffer) {
        CVPixelBufferRelease(static_cast<CVPixelBufferRef>(p.pixel_buffer));
        p.pixel_buffer = nullptr;
    }
}

bool same_backing_iosurface(void* got_pb, void* want_pb) noexcept {
    if (got_pb == want_pb) return true;
    if (!got_pb || !want_pb) return false;
    IOSurfaceRef gs = CVPixelBufferGetIOSurface(static_cast<CVPixelBufferRef>(got_pb));
    IOSurfaceRef ws = CVPixelBufferGetIOSurface(static_cast<CVPixelBufferRef>(want_pb));
    return gs != nullptr && ws != nullptr && IOSurfaceGetID(gs) == IOSurfaceGetID(ws);
}

bool detect_mil_layout(const std::string& mlmodelc_dir,
                       int& out_rows,
                       bool& out_conv4d,
                       uint32_t* out_out_channels) {
    if (out_out_channels) *out_out_channels = 0u;
    std::ifstream ifs(mlmodelc_dir + "/model.mil", std::ios::binary);
    if (!ifs) return false;
    std::string head(8192, '\0');
    ifs.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(ifs.gcount()));

    const size_t fm = head.find("func main<");
    if (fm == std::string::npos) return false;
    const size_t tp = head.find("tensor<fp16, [", fm);
    if (tp == std::string::npos) return false;
    size_t p = tp + 14u;
    const size_t rb = head.find(']', p);
    if (rb == std::string::npos) return false;

    std::vector<int> dims;
    while (p < rb) {
        while (p < rb && (head[p] == ' ' || head[p] == ',')) ++p;
        if (p >= rb) break;
        int val = 0;
        bool any = false;
        while (p < rb && std::isdigit(static_cast<unsigned char>(head[p]))) {
            val = val * 10 + (head[p] - '0');
            any = true;
            ++p;
            if (val > 1000000) return false;
        }
        if (!any) return false;
        dims.push_back(val);
    }

    bool parsed = false;
    if (dims.size() == 4u && dims[0] == 1 && dims[2] == 1 &&
        dims[3] >= 16 && dims[3] <= 1024 && (dims[3] % 16) == 0) {
        out_conv4d = true;
        out_rows = dims[3];
        parsed = true;
    } else if (dims.size() == 2u &&
               dims[0] >= 16 && dims[0] <= 1024 && (dims[0] % 16) == 0) {
        out_conv4d = false;
        out_rows = dims[0];
        parsed = true;
    }

    if (out_out_channels) {
        size_t yp = head.find("> y = conv(");
        if (yp == std::string::npos) yp = head.find("> y = add(");
        if (yp == std::string::npos) yp = head.find("> y = ");
        if (yp != std::string::npos) {
            const size_t ytp = head.rfind("tensor<fp16, [", yp);
            if (ytp != std::string::npos) {
                int ydims[4] = {0, 0, 0, 0};
                if (std::sscanf(head.c_str() + ytp, "tensor<fp16, [%d, %d, %d, %d]>",
                                &ydims[0], &ydims[1], &ydims[2], &ydims[3]) == 4 &&
                    ydims[1] > 0) {
                    *out_out_channels = static_cast<uint32_t>(ydims[1]);
                }
            }
        }
    }
    return parsed;
}

void monotonic_signal_shared_event(id shared_event, uint64_t val, std::mutex& mtx) noexcept {
    if (shared_event == nil || val == 0u) return;
    try {
        std::lock_guard<std::mutex> lk(mtx);
        @try {
            id<MTLSharedEvent> ev = (id<MTLSharedEvent>)shared_event;
            if (ev.signaledValue < val) {
                ev.signaledValue = val;
            }
        } @catch (NSException*) {
        }
    } catch (...) {
    }
}

namespace {

bool validate_protobuf_framing(const uint8_t* data, size_t len, std::string& reason) {
    if (len < 2u) {
        reason = "coremldata.bin is empty or truncated";
        return false;
    }
    size_t pos = 0u;
    size_t fields = 0u;
    auto read_varint = [&](uint64_t& out) -> bool {
        out = 0u;
        for (int shift = 0; shift < 64; shift += 7) {
            if (pos >= len) return false;
            const uint8_t b = data[pos++];
            out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0u) return true;
        }
        return false;
    };
    while (pos < len) {
        uint64_t tag = 0u;
        if (!read_varint(tag)) {
            reason = "coremldata.bin has truncated protobuf tag varint";
            return false;
        }
        const uint64_t field_num = tag >> 3u;
        const uint32_t wire = static_cast<uint32_t>(tag & 7u);
        if (field_num == 0u || field_num > (1ull << 29)) {
            reason = "coremldata.bin has invalid protobuf field number";
            return false;
        }
        switch (wire) {
            case 0u: {
                uint64_t v = 0u;
                if (!read_varint(v)) {
                    reason = "coremldata.bin has truncated varint value";
                    return false;
                }
                break;
            }
            case 1u:
                if (len - pos < 8u) {
                    reason = "coremldata.bin has truncated 64-bit field";
                    return false;
                }
                pos += 8u;
                break;
            case 2u: {
                uint64_t flen = 0u;
                if (!read_varint(flen) || flen > len - pos) {
                    reason = "coremldata.bin has out-of-bounds length-delimited field";
                    return false;
                }
                pos += static_cast<size_t>(flen);
                break;
            }
            case 5u:
                if (len - pos < 4u) {
                    reason = "coremldata.bin has truncated 32-bit field";
                    return false;
                }
                pos += 4u;
                break;
            default:
                reason = "coremldata.bin has unsupported/corrupt protobuf wire type " + std::to_string(wire);
                return false;
        }
        ++fields;
    }
    if (fields == 0u) {
        reason = "coremldata.bin has zero protobuf fields";
        return false;
    }
    return true;
}

bool validate_coremldata_archive(const uint8_t* data, size_t len, std::string& reason) {
    // CoreML::Archive binary layout: u32 model_type, u32 spec_ver, 20B meta, u64 name_len, name[name_len],
    // 32B section meta, u64 proto_len, ModelDescription protobuf[proto_len], trailing footer.
    if (len < 84u) {
        reason = "coremldata.bin is truncated (< 84 bytes)";
        return false;
    }
    uint32_t model_type = 0u, spec_ver = 0u;
    std::memcpy(&model_type, data + 0u, 4u);
    std::memcpy(&spec_ver, data + 4u, 4u);
    if (model_type == 0u || model_type > 100000u || spec_ver == 0u || spec_ver > 100u) {
        reason = "coremldata.bin has invalid CoreML archive header";
        return false;
    }
    uint64_t name_len = 0u;
    std::memcpy(&name_len, data + 28u, 8u);
    if (name_len > 1024u || 36u + name_len + 40u > len) {
        reason = "coremldata.bin has out-of-bounds archive name length";
        return false;
    }
    const size_t proto_len_off = static_cast<size_t>(36u + name_len + 32u);
    uint64_t proto_len = 0u;
    std::memcpy(&proto_len, data + proto_len_off, 8u);
    const size_t proto_off = proto_len_off + 8u;
    if (proto_len < 2u || proto_len > len - proto_off) {
        reason = "coremldata.bin has invalid or truncated ModelDescription protobuf length";
        return false;
    }
    return validate_protobuf_framing(data + proto_off, static_cast<size_t>(proto_len), reason);
}

} // namespace

bool validate_mlmodelc_bundle(const std::string& mlc_dir, std::string* out_reason) {
    namespace fs = std::filesystem;
    auto fail = [&](const std::string& why) -> bool {
        if (out_reason) *out_reason = mlc_dir + ": " + why;
        return false;
    };

    std::error_code ec;
    if (!fs::is_directory(mlc_dir, ec) || ec) {
        return fail("bundle directory does not exist");
    }

    // 1. Validate coremldata.bin (must exist, non-empty, valid CoreML archive + embedded protobuf).
    const std::string coreml_path = mlc_dir + "/coremldata.bin";
    if (!fs::is_regular_file(coreml_path, ec) || ec) {
        return fail("missing coremldata.bin");
    }
    const uint64_t coreml_sz = fs::file_size(coreml_path, ec);
    if (ec || coreml_sz < 4u || coreml_sz > 64ull * 1024ull * 1024ull) {
        return fail("invalid coremldata.bin size");
    }
    {
        std::ifstream cf(coreml_path, std::ios::binary);
        std::vector<uint8_t> buf(static_cast<size_t>(coreml_sz));
        if (!cf || !cf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
            return fail("failed to read coremldata.bin");
        }
        std::string pb_why;
        if (!validate_coremldata_archive(buf.data(), buf.size(), pb_why)) {
            return fail(pb_why);
        }
    }

    // 2. Validate model.mil (required for MIL-based ANE packs).
    const std::string mil_path = mlc_dir + "/model.mil";
    if (!fs::is_regular_file(mil_path, ec) || ec) {
        return fail("missing model.mil");
    }
    const uint64_t mil_sz = fs::file_size(mil_path, ec);
    if (ec || mil_sz < 16u || mil_sz > 64ull * 1024ull * 1024ull) {
        return fail("invalid model.mil size");
    }
    std::string mil(static_cast<size_t>(mil_sz), '\0');
    {
        std::ifstream mf(mil_path, std::ios::binary);
        if (!mf || !mf.read(mil.data(), static_cast<std::streamsize>(mil.size()))) {
            return fail("failed to read model.mil");
        }
    }

    // Reject NUL bytes or illegal control characters; verify balanced brackets outside strings/comments.
    bool in_str = false;
    bool escaped = false;
    bool in_line_comment = false;
    std::vector<char> delim_stack;
    delim_stack.reserve(64);
    for (size_t i = 0; i < mil.size(); ++i) {
        const unsigned char uc = static_cast<unsigned char>(mil[i]);
        if (uc == 0u || (uc < 0x09u) || (uc == 0x0Bu) || (uc == 0x0Cu) || (uc >= 0x0Eu && uc < 0x20u)) {
            return fail("model.mil contains invalid binary/control byte at offset " + std::to_string(i));
        }
        const char c = static_cast<char>(uc);
        if (in_line_comment) {
            if (c == '\n') in_line_comment = false;
            continue;
        }
        if (in_str) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '/' && i + 1 < mil.size() && mil[i + 1] == '/') {
            in_line_comment = true;
            ++i;
            continue;
        }
        if (c == '"') {
            in_str = true;
            continue;
        }
        if (c == '(' || c == '{' || c == '[') {
            delim_stack.push_back(c);
        } else if (c == ')' || c == '}' || c == ']') {
            if (delim_stack.empty()) {
                return fail("model.mil has unmatched closing delimiter");
            }
            const char open = delim_stack.back();
            delim_stack.pop_back();
            if ((open == '(' && c != ')') || (open == '{' && c != '}') || (open == '[' && c != ']')) {
                return fail("model.mil has mismatched delimiter pair");
            }
        }
    }
    if (in_str || !delim_stack.empty()) {
        return fail("model.mil has unterminated string or unclosed delimiter");
    }

    // Verify top-level program(...) header and func main<...>(...) -> (...) structure.
    size_t p0 = 0u;
    while (p0 < mil.size() && (std::isspace(static_cast<unsigned char>(mil[p0])) ||
           (mil[p0] == '/' && p0 + 1 < mil.size() && mil[p0 + 1] == '/'))) {
        if (mil[p0] == '/') {
            const size_t nl = mil.find('\n', p0);
            if (nl == std::string::npos) break;
            p0 = nl + 1u;
        } else {
            ++p0;
        }
    }
    if (mil.compare(p0, 8u, "program(") != 0) {
        return fail("model.mil does not start with program(...)");
    }
    if (mil.find("func main<") == std::string::npos || mil.find("-> (") == std::string::npos) {
        return fail("model.mil is missing func main<...> or return tuple");
    }
    int tmp_rows = 0;
    bool tmp_c4d = false;
    if (!detect_mil_layout(mlc_dir, tmp_rows, tmp_c4d)) {
        return fail("model.mil has unreadable or invalid input tensor shape");
    }

    // 3. Validate weights/weight.bin when referenced by BLOBFILE(...).
    const std::string wpath = mlc_dir + "/weights/weight.bin";
    const bool refs_blob = (mil.find("BLOBFILE(") != std::string::npos);
    if (refs_blob || fs::exists(wpath, ec)) {
        if (!fs::is_regular_file(wpath, ec) || ec) {
            return fail("model.mil references BLOBFILE but weights/weight.bin is missing");
        }
        const uint64_t wsz = fs::file_size(wpath, ec);
        if (ec || wsz < 128u) {
            return fail("weights/weight.bin is truncated (< 128 bytes)");
        }
        // Validate MIL blob storage header (64-byte header: u32 count, u32 version == 2).
        uint32_t hdr[2] = {0u, 0u};
        std::ifstream wf(wpath, std::ios::binary);
        if (!wf || !wf.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
            return fail("failed to read weights/weight.bin header");
        }
        if (hdr[0] == 0u || hdr[1] != 2u) {
            return fail("weights/weight.bin has invalid MIL blob header");
        }
        // Check every BLOBFILE offset (= uint64(...)) literal in model.mil lies strictly inside weight.bin.
        size_t pos = 0u;
        while ((pos = mil.find("BLOBFILE(", pos)) != std::string::npos) {
            const size_t close_b = mil.find(')', pos);
            const size_t u64 = mil.find("uint64(", pos);
            if (u64 == std::string::npos || (close_b != std::string::npos && u64 > close_b + 64u)) {
                return fail("model.mil has BLOBFILE missing uint64(...) offset");
            }
            const size_t num_beg = u64 + 7u;
            const size_t num_end = mil.find(')', num_beg);
            if (num_end == std::string::npos || num_end == num_beg) {
                return fail("model.mil has malformed BLOBFILE offset");
            }
            const char* beg = mil.data() + num_beg;
            const char* end = mil.data() + num_end;
            for (const char* p = beg; p < end; ++p) {
                if (*p < '0' || *p > '9') {
                    return fail("model.mil has non-numeric BLOBFILE offset");
                }
            }
            uint64_t off = 0u;
            const auto [ptr, ferr] = std::from_chars(beg, end, off, 10);
            if (ferr != std::errc{} || ptr != end) {
                return fail("model.mil has non-numeric or overflowing BLOBFILE offset");
            }
            if (off > wsz - 64u) {
                return fail("model.mil BLOBFILE offset " + std::to_string(off) + " exceeds weights/weight.bin size");
            }
            pos = num_end + 1u;
        }
    }

    return true;
}

} // namespace mi
