#pragma once

#import <Metal/Metal.h>

#include <concepts>
#include <cstddef>
#include <initializer_list>

// One entry of bind_buffers: a Metal buffer and a byte offset into it. Converts from a bare buffer (offset 0),
// from a {buffer, offset} pair, and from any type with `buffer` and `offset` members, such as TensorView.
struct BufferBinding {
    __unsafe_unretained id buffer;
    size_t offset;

    BufferBinding(id buffer_) : buffer(buffer_), offset(0) {}

    template <std::integral T>
    BufferBinding(id buffer_, T offset_) : buffer(buffer_), offset(static_cast<size_t>(offset_)) {}

    template <typename T>
        requires requires(const T& t) { t.buffer; t.offset; }
    BufferBinding(const T& t) : buffer(t.buffer), offset(static_cast<size_t>(t.offset)) {}
};

// Binds the buffers to consecutive buffer indices of a compute encoder, starting at first_index.
inline void bind_buffers(id<MTLComputeCommandEncoder> enc, std::initializer_list<BufferBinding> bindings,
                         NSUInteger first_index = 0) {
    const size_t n = bindings.size();
    if (n == 0u) return;
    const BufferBinding* p = bindings.begin();
    if (n == 1u) {
        [enc setBuffer:(id<MTLBuffer>)p[0].buffer offset:p[0].offset atIndex:first_index];
        return;
    }
    size_t done = 0u;
    while (done < n) {
        const size_t chunk = (n - done <= 24u) ? (n - done) : 24u;
        __unsafe_unretained id<MTLBuffer> bufs[24];
        NSUInteger offs[24];
        for (size_t i = 0u; i < chunk; ++i) {
            bufs[i] = (id<MTLBuffer>)p[done + i].buffer;
            offs[i] = p[done + i].offset;
        }
        [enc setBuffers:bufs offsets:offs withRange:NSMakeRange(first_index + done, chunk)];
        done += chunk;
    }
}
