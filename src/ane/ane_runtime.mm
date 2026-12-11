#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "ane_runtime.hpp"

#include <cctype>
#include <cstdio>
#include <cstring>
#ifndef MOMETAL_PUBLIC_FRAMEWORKS_ONLY
#include <dlfcn.h>
#include <objc/message.h>
#endif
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
#ifdef MOMETAL_PUBLIC_FRAMEWORKS_ONLY
    // Public-frameworks-only build (Mac App Store safe): exclude all PrivateFrameworks/ANE probing
    // so callers treat ANE as unavailable and fall back cleanly to GPU-only execution.
    return "";
#else
    static const std::string cached = []() -> std::string {
        std::string arch;
        @autoreleasepool {
            void* handle = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_LAZY);
            if (handle) {
                Class cls = NSClassFromString(@"_ANEDeviceInfo");
                SEL sel = NSSelectorFromString(@"aneArchitectureType");
                if (cls && [cls respondsToSelector:sel]) {
                    using Fn = NSString* (*)(id, SEL);
                    NSString* ns_arch = reinterpret_cast<Fn>(objc_msgSend)(cls, sel);
                    if (ns_arch && [ns_arch isKindOfClass:[NSString class]]) {
                        const char* utf8 = [ns_arch UTF8String];
                        if (utf8 && utf8[0] != '\0') {
                            arch = utf8;
                        }
                    }
                }
            }
        }
        if (!arch.empty()) return arch;

        char brand[128] = {};
        size_t bsz = sizeof(brand);
        if (::sysctlbyname("machdep.cpu.brand_string", brand, &bsz, nullptr, 0) == 0 && bsz > 0) {
            std::string lo(brand);
            for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (lo.find("apple m1") != std::string::npos) return "h13";
            if (lo.find("apple m2") != std::string::npos) return "h14";
            if (lo.find("apple m3") != std::string::npos) return "h15";
            if (lo.find("apple m4") != std::string::npos) return "h16";
            if (lo.find("apple m5") != std::string::npos) return "h17";
        }
        return "";
    }();
    return cached;
#endif
}

AneIoPlane create_ane_io_plane(id device, int seq_rows, int channels, bool conv4d,
                               bool want_texture, bool require_mtl_buffer) {
    AneIoPlane b{};
    const int width  = conv4d ? seq_rows : channels;
    const int height = conv4d ? channels : seq_rows;
    if (width <= 0 || height <= 0 || device == nil) {
        throw std::invalid_argument("create_ane_io_plane: invalid device or dimensions");
    }

    CVPixelBufferRef pb = nullptr;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey  : @YES
    };
    const CVReturn st = CVPixelBufferCreate(
        kCFAllocatorDefault,
        static_cast<size_t>(width),
        static_cast<size_t>(height),
        kOneComponent16Half,
        (__bridge CFDictionaryRef)attrs,
        &pb
    );
    if (st != kCVReturnSuccess || !pb) {
        throw std::runtime_error("CVPixelBufferCreate failed for ANE IOSurface (status=" + std::to_string(st) + ")");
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
    if (!pb_base || pb_bpr < static_cast<size_t>(width) * sizeof(uint16_t)) {
        CVPixelBufferUnlockBaseAddress(pb, 0);
        throw std::runtime_error("CVPixelBufferGetBaseAddress/BytesPerRow invalid");
    }
    std::memset(pb_base, 0, pb_bpr * static_cast<size_t>(height));
    CVPixelBufferUnlockBaseAddress(pb, 0);

    if (!surf) {
        throw std::runtime_error("CVPixelBufferGetIOSurface returned null");
    }

    NSArray<NSNumber*>* shape = conv4d
        ? @[@1, @(channels), @1, @(seq_rows)]
        : @[@(seq_rows), @(channels)];
    b.multi_array = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
    if (!b.multi_array) {
        throw std::runtime_error("MLMultiArray initWithPixelBuffer failed");
    }

    id<MTLDevice> dev = (id<MTLDevice>)device;
    if (want_texture) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                      width:static_cast<NSUInteger>(width)
                                                                                     height:static_cast<NSUInteger>(height)
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        if (!tex) {
            throw std::runtime_error("newTextureWithDescriptor:iosurface: failed");
        }
        b.mtl_texture = tex;
    }

    const size_t plane_cnt = IOSurfaceGetPlaneCount(surf);
    const size_t sf_bpr    = IOSurfaceGetBytesPerRow(surf);
    const size_t alloc_sz  = IOSurfaceGetAllocSize(surf);
    const size_t page_sz   = static_cast<size_t>(::getpagesize());
    const size_t min_bytes = sf_bpr * static_cast<size_t>(height);
    b.bytes_per_row        = sf_bpr;

    if (plane_cnt <= 1u &&
        sf_base != nullptr && sf_base == pb_base &&
        sf_bpr == pb_bpr &&
        sf_bpr >= static_cast<size_t>(width) * sizeof(uint16_t) &&
        (sf_bpr % sizeof(uint16_t)) == 0u &&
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
        throw std::runtime_error("ANE IOSurface is not page-aligned single-plane memory or no-copy MTLBuffer failed");
    }

    pb_guard.ref = nullptr;
    return b;
}

void destroy_ane_io_plane(AneIoPlane& p) noexcept {
    p.mtl_buffer = nil;
    p.mtl_texture = nil;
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

} // namespace mi
