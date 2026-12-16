#pragma once

// Shared CoreML / IOSurface / MIL / MTLSharedEvent runtime primitives used by ANE backends:
//   - AneSplitEngine (Move 1 Universal Zero-Wire Dynamic-INT8 FWHT ANE-Split)
//   - q4m::AneProj (Qwen4 ANE input/shared/output linear projections)

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
#error "ane_runtime.hpp requires Objective-C++ (.mm); do not include from pure C++ (.cpp)"
#endif

namespace mi {

// Unified IOSurface-backed IO plane shared zero-copy between CoreML (MLMultiArray / CVPixelBuffer)
// and Metal (no-copy MTLBuffer).
struct AneIoPlane {
    void*  pixel_buffer = nullptr; // CVPixelBufferRef
    id     multi_array  = nil;     // MLMultiArray*
    id     mtl_buffer   = nil;     // id<MTLBuffer> (no-copy over page-aligned IOSurface)
    size_t bytes_per_row = 0;      // IOSurfaceGetBytesPerRow
    size_t buffer_bytes  = 0;      // page-rounded MTLBuffer length
};

// Detects the Apple Silicon ANE architecture string ("h13g", "h14g", "h15g", "h16g", "h17g", ...).
// Empty if undetectable. Result is cached process-wide.
std::string detect_ane_arch();

// Creates a zero-initialized FP16 ('L00h') IOSurface-backed CVPixelBuffer, wraps it in an MLMultiArray
// (4D [1, channels, 1, seq_rows] if conv4d else 2D [seq_rows, channels]), and creates a page-aligned
// no-copy MTLBuffer whose deallocator retains/releases the CVPixelBuffer.
// Throws std::runtime_error on failure (and when require_mtl_buffer is true if no-copy MTLBuffer cannot be created).
AneIoPlane create_ane_io_plane(id device, int seq_rows, int channels, bool conv4d,
                               bool require_mtl_buffer);

// Creates a zero-initialized FP16 ('L00h') or INT8 ('L008') IOSurface-backed CVPixelBuffer of
// dimensions (height x width), wraps it in an MLMultiArray with explicit `shape` (whose trailing
// dimension must equal `width` and product of leading dimensions must equal `height`), and binds
// a page-aligned zero-copy MTLBuffer when possible.
AneIoPlane create_ane_io_plane_shaped(id device, int height, int width,
                                      const std::vector<int64_t>& shape,
                                      bool is_int8, bool require_mtl_buffer);

// Releases Metal/CoreML wrappers and CVPixelBufferRef cleanly.
void destroy_ane_io_plane(AneIoPlane& p) noexcept;

// Returns true iff `got_pb` and `want_pb` (CVPixelBufferRef) are the same object or share the same IOSurfaceID.
bool same_backing_iosurface(void* got_pb, void* want_pb) noexcept;

// Parses `mlmodelc_dir/model.mil` to extract input layout (`out_rows`, `out_conv4d`) and optional output
// channel count (`out_out_channels` from `tensor<fp16, [1, O, 1, S]> y = ...`).
// Returns true if the input tensor shape was successfully parsed.
bool detect_mil_layout(const std::string& mlmodelc_dir,
                       int& out_rows,
                       bool& out_conv4d,
                       uint32_t* out_out_channels = nullptr);

// Advances `shared_event.signaledValue` monotonically to at least `val` under `mtx`.
void monotonic_signal_shared_event(id shared_event, uint64_t val, std::mutex& mtx) noexcept;

// Safe UTF-8 extractors for NSError* and NSException*.
std::string ane_ns_err_str(id err, const char* fallback = "unknown error");
std::string ane_ns_ex_str(id ex);

// Defect #33 (M1): pre-load structural validation of a compiled .mlmodelc bundle (model.mil syntax,
// balanced delimiters, BLOBFILE offset bounds, coremldata.bin protobuf framing, weight.bin header)
// before handing it to CoreML's CPU+ANE loader, so malformed program files are refused cleanly.
bool validate_mlmodelc_bundle(const std::string& mlc_dir, std::string* out_reason = nullptr);

} // namespace mi
