// Checked Metal NSProxy hierarchy (included by src/core/metal_ctx.mm).
#pragma once

#include "hal/checked_metal_state.hpp"

@interface MICheckedCommandBuffer : NSProxy
- (instancetype)initWithRaw:(id<MTLCommandBuffer>)raw retained:(BOOL)retained;
- (BOOL)mi_isCheckedProxy;
- (uint64_t)mi_cbIndex;
- (uint64_t)mi_tapeGen;
- (void)mi_trackBuffer:(id<MTLBuffer>)buf;
- (void)mi_addEncoderStatsWithDispatches:(uint32_t)dispatches
                                barriers:(uint32_t)barriers
                                   blits:(uint32_t)blits
                              concurrent:(BOOL)concurrent;
@end

@interface MICheckedComputeEncoder : NSProxy
- (instancetype)initWithRaw:(id<MTLComputeCommandEncoder>)raw
              commandBuffer:(MICheckedCommandBuffer*)cb
                 concurrent:(BOOL)concurrent;
- (BOOL)mi_isCheckedProxy;
@end

@interface MICheckedBlitEncoder : NSProxy
- (instancetype)initWithRaw:(id<MTLBlitCommandEncoder>)raw
              commandBuffer:(MICheckedCommandBuffer*)cb;
- (BOOL)mi_isCheckedProxy;
@end

@interface MICheckedCommandQueue : NSProxy
- (instancetype)initWithRaw:(id<MTLCommandQueue>)raw;
- (BOOL)mi_isCheckedProxy;
@end

static mi::checked_metal::detail::BufferRange mi_make_buffer_range(id<MTLBuffer> buf) {
    id<MTLHeap> h = buf.heap;
    if (h != nil) {
        const uintptr_t hptr = reinterpret_cast<uintptr_t>((__bridge const void*)h);
        if (h.type == MTLHeapTypePlacement) {
            const uint64_t off = static_cast<uint64_t>(buf.heapOffset);
            const uint64_t len = static_cast<uint64_t>(buf.length);
            const uint64_t end = (len <= UINT64_MAX - off) ? (off + len) : UINT64_MAX;
            const uint64_t clamped_end = (end > off) ? end : ((off < UINT64_MAX) ? (off + 1u) : UINT64_MAX);
            return mi::checked_metal::detail::BufferRange{hptr, off, clamped_end};
        }
        return mi::checked_metal::detail::BufferRange{hptr, 0u, UINT64_MAX};
    }
    return mi::checked_metal::detail::BufferRange{
        reinterpret_cast<uintptr_t>((__bridge const void*)buf), 0u, UINT64_MAX};
}

static bool mi_epoch_has_overlap(
    const std::unordered_map<uintptr_t, std::vector<std::pair<uint64_t, uint64_t>>>& epoch,
    const mi::checked_metal::detail::BufferRange& r) {
    auto it = epoch.find(r.ptr);
    if (it == epoch.end()) return false;
    for (const auto& iv : it->second) {
        if (r.begin < iv.second && iv.first < r.end) return true;
    }
    return false;
}

static void mi_epoch_insert(
    std::unordered_map<uintptr_t, std::vector<std::pair<uint64_t, uint64_t>>>& epoch,
    const mi::checked_metal::detail::BufferRange& r) {
    auto& vec = epoch[r.ptr];
    for (auto& iv : vec) {
        if (iv.first == r.begin && iv.second == r.end) return;
        if (r.begin <= iv.second && iv.first <= r.end) {
            iv.first = std::min(iv.first, r.begin);
            iv.second = std::max(iv.second, r.end);
            return;
        }
    }
    vec.emplace_back(r.begin, r.end);
}

static void mi_epoch_erase_overlapping(
    std::unordered_map<uintptr_t, std::vector<std::pair<uint64_t, uint64_t>>>& epoch,
    const mi::checked_metal::detail::BufferRange& r) {
    auto it = epoch.find(r.ptr);
    if (it == epoch.end()) return;
    auto& vec = it->second;
    vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const std::pair<uint64_t, uint64_t>& iv) {
        return r.begin < iv.second && iv.first < r.end;
    }), vec.end());
    if (vec.empty()) epoch.erase(it);
}

@implementation MICheckedComputeEncoder {
    id<MTLComputeCommandEncoder> _raw;
    MICheckedCommandBuffer* _cb;
    BOOL _concurrent;
    id<MTLComputePipelineState> _pso;
    id<MTLBuffer> _bufs[32];
    NSUInteger _offs[32];
    BOOL _bound[32];
    BOOL _isBytes[32];
    NSUInteger _bytesLen[32];
    uint32_t _dispatches;
    uint32_t _barriers;
    std::unordered_map<uintptr_t, std::vector<std::pair<uint64_t, uint64_t>>> _epochReads;
    std::unordered_map<uintptr_t, std::vector<std::pair<uint64_t, uint64_t>>> _epochWrites;
}

- (instancetype)initWithRaw:(id<MTLComputeCommandEncoder>)raw
              commandBuffer:(MICheckedCommandBuffer*)cb
                 concurrent:(BOOL)concurrent {
    _raw = raw;
    _cb = cb;
    _concurrent = concurrent;
    _pso = nil;
    _dispatches = 0;
    _barriers = 0;
    for (int i = 0; i < 32; ++i) {
        _bufs[i] = nil;
        _offs[i] = 0;
        _bound[i] = NO;
        _isBytes[i] = NO;
        _bytesLen[i] = 0;
    }
    return self;
}

- (BOOL)mi_isCheckedProxy { return YES; }

- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
    return [(NSObject*)_raw methodSignatureForSelector:sel];
}

- (void)forwardInvocation:(NSInvocation*)inv {
    [inv invokeWithTarget:_raw];
}

- (BOOL)respondsToSelector:(SEL)sel {
    if (sel == @selector(mi_isCheckedProxy)) return YES;
    return [_raw respondsToSelector:sel];
}

- (BOOL)conformsToProtocol:(Protocol*)proto {
    return [_raw conformsToProtocol:proto];
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _pso = state;
    [_raw setComputePipelineState:state];
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (buffer != nil && offset >= buffer.length) {
        mi::checked_metal::detail::State::instance().record_violation(
            "setBuffer(" + std::to_string(index) + ") out of bounds: offset=" +
            std::to_string(offset) + " >= buf_len=" + std::to_string(buffer.length));
        return;
    }
    if (index < 32) {
        _bufs[index] = buffer;
        _offs[index] = offset;
        _bound[index] = (buffer != nil);
        _isBytes[index] = NO;
        _bytesLen[index] = 0;
        if (buffer != nil) [_cb mi_trackBuffer:buffer];
    }
    [_raw setBuffer:buffer offset:offset atIndex:index];
}

- (void)setBuffers:(const id<MTLBuffer>[])buffers
           offsets:(const NSUInteger[])offsets
         withRange:(NSRange)range {
    bool oob = false;
    for (NSUInteger i = 0; i < range.length; ++i) {
        const NSUInteger idx = range.location + i;
        id<MTLBuffer> b = buffers ? buffers[i] : nil;
        const NSUInteger off = offsets ? offsets[i] : 0;
        if (b != nil && off >= b.length) {
            mi::checked_metal::detail::State::instance().record_violation(
                "setBuffers(" + std::to_string(idx) + ") out of bounds: offset=" +
                std::to_string(off) + " >= buf_len=" + std::to_string(b.length));
            oob = true;
        }
    }
    if (oob) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        const bool in_slots = (range.location < 32 && i < 32 - range.location);
        const NSUInteger idx = range.location + i;
        id<MTLBuffer> b = buffers ? buffers[i] : nil;
        const NSUInteger off = offsets ? offsets[i] : 0;
        if (in_slots) {
            _bufs[idx] = b;
            _offs[idx] = off;
            _bound[idx] = (b != nil);
            _isBytes[idx] = NO;
            _bytesLen[idx] = 0;
            if (b != nil) [_cb mi_trackBuffer:b];
        }
    }
    [_raw setBuffers:buffers offsets:offsets withRange:range];
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        id<MTLBuffer> b = _bufs[index];
        if (b == nil || _isBytes[index]) {
            mi::checked_metal::detail::State::instance().record_violation(
                "setBufferOffset(" + std::to_string(index) + ") called without a bound MTLBuffer");
            return;
        }
        if (offset >= b.length) {
            mi::checked_metal::detail::State::instance().record_violation(
                "setBufferOffset(" + std::to_string(index) + ") out of bounds: offset=" +
                std::to_string(offset) + " >= buf_len=" + std::to_string(b.length));
            return;
        }
        _offs[index] = offset;
    }
    [_raw setBufferOffset:offset atIndex:index];
}

- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (bytes == nullptr && length > 0) {
        mi::checked_metal::detail::State::instance().record_violation(
            "setBytes(" + std::to_string(index) + ") called with nullptr and length=" +
            std::to_string(length));
        return;
    }
    if (length > 4096) {
        mi::checked_metal::detail::State::instance().record_violation(
            "setBytes(" + std::to_string(index) + ") length " +
            std::to_string(length) + " exceeds Metal 4096-byte limit");
        return;
    }
    if (index < 32) {
        _bufs[index] = nil;
        _offs[index] = 0;
        _bound[index] = (bytes != nullptr && length > 0);
        _isBytes[index] = YES;
        _bytesLen[index] = length;
    }
    [_raw setBytes:bytes length:length atIndex:index];
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    ++_barriers;
    _epochReads.clear();
    _epochWrites.clear();
    [_raw memoryBarrierWithScope:scope];
}

- (void)memoryBarrierWithResources:(const id<MTLResource>[])resources count:(NSUInteger)count {
    ++_barriers;
    if (resources != nullptr && count > 0) {
        for (NSUInteger i = 0; i < count; ++i) {
            id<MTLResource> r = resources[i];
            if (r == nil) continue;
            mi::checked_metal::detail::BufferRange br{};
            if ([r conformsToProtocol:@protocol(MTLBuffer)]) {
                br = mi_make_buffer_range((id<MTLBuffer>)r);
            } else {
                id<MTLHeap> h = r.heap;
                br.ptr = (h != nil)
                    ? reinterpret_cast<uintptr_t>((__bridge const void*)h)
                    : reinterpret_cast<uintptr_t>((__bridge const void*)r);
                br.begin = 0u;
                br.end = UINT64_MAX;
            }
            mi_epoch_erase_overlapping(_epochReads, br);
            mi_epoch_erase_overlapping(_epochWrites, br);
        }
    }
    [_raw memoryBarrierWithResources:resources count:count];
}

- (BOOL)mi_validateAndLogGrid:(MTLSize)grid tg:(MTLSize)tg {
    using namespace mi::checked_metal;
    auto& st = detail::State::instance();
    size_t v0 = 0;
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        v0 = st.violations.size();
    }

    if (_pso == nil) {
        st.record_violation("dispatch with nil MTLComputePipelineState");
        return NO;
    }

    detail::PipelineMeta meta;
    bool found = false;
    if (MIPipelineMetaBox* box = (MIPipelineMetaBox*)objc_getAssociatedObject(_pso, kCheckedMetaAssocKey)) {
        meta = box->meta;
        found = true;
    }
    if (!found) {
        meta.kernel_name = (_pso.label != nil && _pso.label.length > 0)
            ? std::string([_pso.label UTF8String])
            : std::string("<unlabeled>");
        meta.fc_hash = "0";
        meta.max_tg_threads = static_cast<uint64_t>(_pso.maxTotalThreadsPerThreadgroup);
    }

    const uint64_t tg_threads = static_cast<uint64_t>(tg.width) * tg.height * tg.depth;
    if (grid.width == 0 || grid.height == 0 || grid.depth == 0 || tg_threads == 0) {
        st.record_violation("zero grid or threadgroup size for kernel " + meta.kernel_name);
    }
    if (meta.max_tg_threads > 0 && tg_threads > meta.max_tg_threads) {
        st.record_violation("threadsPerThreadgroup (" + std::to_string(tg_threads) +
                            ") exceeds pipeline max (" + std::to_string(meta.max_tg_threads) +
                            ") for kernel " + meta.kernel_name);
    }

    uint32_t bind_count = 0;
    uint32_t param_bytes = 0;
    std::vector<detail::BufferRange> cur_reads;
    std::vector<detail::BufferRange> cur_writes;

    if (meta.has_reflection) {
        for (const auto& b : meta.bindings) {
            if (b.index >= 32) continue;
            if (!_bound[b.index]) {
                st.record_violation("unbound active buffer(" + std::to_string(b.index) +
                                    ") on kernel " + meta.kernel_name);
                continue;
            }
            ++bind_count;
            if (_isBytes[b.index]) {
                param_bytes += static_cast<uint32_t>(_bytesLen[b.index]);
                if (b.is_struct && b.data_size > 0 && _bytesLen[b.index] != b.data_size) {
                    st.record_violation("setBytes size mismatch at buffer(" + std::to_string(b.index) +
                                        ") on kernel " + meta.kernel_name + ": bound " +
                                        std::to_string(_bytesLen[b.index]) + "B vs reflected " +
                                        std::to_string(b.data_size) + "B");
                } else if (!b.is_struct && b.data_size > 0 && _bytesLen[b.index] < b.data_size) {
                    st.record_violation("setBytes undersized at buffer(" + std::to_string(b.index) +
                                        ") on kernel " + meta.kernel_name + ": bound " +
                                        std::to_string(_bytesLen[b.index]) + "B < reflected " +
                                        std::to_string(b.data_size) + "B");
                }
            } else {
                id<MTLBuffer> buf = _bufs[b.index];
                if (buf == nil) {
                    st.record_violation("nil MTLBuffer at buffer(" + std::to_string(b.index) +
                                        ") on kernel " + meta.kernel_name);
                    continue;
                }
                const uint64_t off = static_cast<uint64_t>(_offs[b.index]);
                const uint64_t len = static_cast<uint64_t>(buf.length);
                if (off > len || (b.data_size > 0 && b.data_size > len - off)) {
                    st.record_violation("buffer(" + std::to_string(b.index) + ") out of bounds on kernel " +
                                        meta.kernel_name + ": offset=" + std::to_string(off) +
                                        " data=" + std::to_string(b.data_size) +
                                        " buf_len=" + std::to_string(len));
                }
                if (b.alignment > 1 && (off % b.alignment) != 0) {
                    st.record_violation("buffer(" + std::to_string(b.index) + ") misaligned on kernel " +
                                        meta.kernel_name + ": offset=" + std::to_string(off) +
                                        " align=" + std::to_string(b.alignment));
                }
                if (_concurrent) {
                    const detail::BufferRange br = mi_make_buffer_range(buf);
                    if (b.writes) {
                        if (mi_epoch_has_overlap(_epochWrites, br) || mi_epoch_has_overlap(_epochReads, br)) {
                            st.record_violation("concurrent encoder hazard (W after R/W without barrier) on kernel " +
                                                meta.kernel_name + " buffer(" + std::to_string(b.index) + ")");
                        }
                        cur_writes.push_back(br);
                    } else if (b.reads) {
                        if (mi_epoch_has_overlap(_epochWrites, br)) {
                            st.record_violation("concurrent encoder hazard (R after W without barrier) on kernel " +
                                                meta.kernel_name + " buffer(" + std::to_string(b.index) + ")");
                        }
                        cur_reads.push_back(br);
                    }
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < 32; ++i) {
            if (_bound[i]) {
                ++bind_count;
                if (_isBytes[i]) param_bytes += static_cast<uint32_t>(_bytesLen[i]);
            }
        }
    }

    for (const auto& k : cur_reads) mi_epoch_insert(_epochReads, k);
    for (const auto& k : cur_writes) mi_epoch_insert(_epochWrites, k);

    ++_dispatches;
    DispatchRecord rec;
    rec.cb_index = [_cb mi_cbIndex];
    rec.kernel = std::move(meta.kernel_name);
    rec.fc_hash = std::move(meta.fc_hash);
    rec.grid[0] = static_cast<uint32_t>(grid.width);
    rec.grid[1] = static_cast<uint32_t>(grid.height);
    rec.grid[2] = static_cast<uint32_t>(grid.depth);
    rec.tg[0] = static_cast<uint32_t>(tg.width);
    rec.tg[1] = static_cast<uint32_t>(tg.height);
    rec.tg[2] = static_cast<uint32_t>(tg.depth);
    rec.binds = bind_count;
    rec.param_bytes = param_bytes;
    rec.concurrent = (_concurrent == YES);
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        if ([_cb mi_tapeGen] == st.tape_generation) {
            st.total_binds += bind_count;
            st.dispatches.push_back(std::move(rec));
        }
        return (st.violations.size() == v0) ? YES : NO;
    }
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if ([self mi_validateAndLogGrid:threadgroupsPerGrid tg:threadsPerThreadgroup]) {
        [_raw dispatchThreadgroups:threadgroupsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
    }
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if ([self mi_validateAndLogGrid:threadsPerGrid tg:threadsPerThreadgroup]) {
        [_raw dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
    }
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (indirectBuffer != nil) [_cb mi_trackBuffer:indirectBuffer];
    if ([self mi_validateAndLogGrid:MTLSizeMake(1, 1, 1) tg:threadsPerThreadgroup]) {
        [_raw dispatchThreadgroupsWithIndirectBuffer:indirectBuffer
                                indirectBufferOffset:indirectBufferOffset
                               threadsPerThreadgroup:threadsPerThreadgroup];
    }
}

- (void)endEncoding {
    [_cb mi_addEncoderStatsWithDispatches:_dispatches barriers:_barriers blits:0 concurrent:_concurrent];
    [_raw endEncoding];
}

@end

@implementation MICheckedBlitEncoder {
    id<MTLBlitCommandEncoder> _raw;
    MICheckedCommandBuffer* _cb;
    uint32_t _blits;
}

- (instancetype)initWithRaw:(id<MTLBlitCommandEncoder>)raw commandBuffer:(MICheckedCommandBuffer*)cb {
    _raw = raw;
    _cb = cb;
    _blits = 0;
    return self;
}

- (BOOL)mi_isCheckedProxy { return YES; }

- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
    return [(NSObject*)_raw methodSignatureForSelector:sel];
}

- (void)forwardInvocation:(NSInvocation*)inv {
    [inv invokeWithTarget:_raw];
}

- (BOOL)respondsToSelector:(SEL)sel {
    if (sel == @selector(mi_isCheckedProxy)) return YES;
    return [_raw respondsToSelector:sel];
}

- (BOOL)conformsToProtocol:(Protocol*)proto {
    return [_raw conformsToProtocol:proto];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    auto& st = mi::checked_metal::detail::State::instance();
    if (sourceBuffer == nil || destinationBuffer == nil) {
        st.record_violation("blit copyFromBuffer with nil buffer");
        return;
    }
    const uint64_t src_off = static_cast<uint64_t>(sourceOffset);
    const uint64_t src_len = static_cast<uint64_t>(sourceBuffer.length);
    const uint64_t dst_off = static_cast<uint64_t>(destinationOffset);
    const uint64_t dst_len = static_cast<uint64_t>(destinationBuffer.length);
    const uint64_t sz = static_cast<uint64_t>(size);
    if (src_off > src_len || sz > src_len - src_off ||
        dst_off > dst_len || sz > dst_len - dst_off) {
        st.record_violation("blit copyFromBuffer out of bounds: src_off=" + std::to_string(src_off) +
                            " src_len=" + std::to_string(src_len) +
                            " dst_off=" + std::to_string(dst_off) +
                            " dst_len=" + std::to_string(dst_len) +
                            " size=" + std::to_string(sz));
        return;
    }
    [_cb mi_trackBuffer:sourceBuffer];
    [_cb mi_trackBuffer:destinationBuffer];
    ++_blits;
    [_raw copyFromBuffer:sourceBuffer sourceOffset:sourceOffset
                toBuffer:destinationBuffer destinationOffset:destinationOffset size:size];
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    auto& st = mi::checked_metal::detail::State::instance();
    if (buffer == nil) {
        st.record_violation("blit fillBuffer with nil buffer");
        return;
    }
    const uint64_t off = static_cast<uint64_t>(range.location);
    const uint64_t sz = static_cast<uint64_t>(range.length);
    const uint64_t len = static_cast<uint64_t>(buffer.length);
    if (off > len || sz > len - off) {
        st.record_violation("blit fillBuffer out of bounds: off=" + std::to_string(off) +
                            " size=" + std::to_string(sz) +
                            " buf_len=" + std::to_string(len));
        return;
    }
    [_cb mi_trackBuffer:buffer];
    ++_blits;
    [_raw fillBuffer:buffer range:range value:value];
}

- (void)endEncoding {
    [_cb mi_addEncoderStatsWithDispatches:0 barriers:0 blits:_blits concurrent:NO];
    [_raw endEncoding];
}

@end

@implementation MICheckedCommandBuffer {
    id<MTLCommandBuffer> _raw;
    uint64_t _cbIndex;
    uint64_t _tapeGen;
    BOOL _retained;
    BOOL _concurrent;
    uint32_t _dispatches;
    uint32_t _barriers;
    uint32_t _blits;
    std::chrono::steady_clock::time_point _t0;
    std::unordered_set<uintptr_t> _trackedBufs;
    std::shared_ptr<std::atomic<bool>> _inFlightReleased;
    std::shared_ptr<std::vector<uintptr_t>> _committedBufs;
    BOOL _faultInjected;
    NSError* _faultError;
}

- (instancetype)initWithRaw:(id<MTLCommandBuffer>)raw retained:(BOOL)retained {
    _raw = raw;
    _retained = retained;
    _concurrent = NO;
    _dispatches = 0;
    _barriers = 0;
    _blits = 0;
    _t0 = std::chrono::steady_clock::now();
    _faultInjected = NO;
    _faultError = nil;
    auto& st = mi::checked_metal::detail::State::instance();
    std::lock_guard<std::mutex> lk(st.mtx);
    _tapeGen = st.tape_generation;
    _cbIndex = static_cast<uint64_t>(st.cbs.size());
    mi::checked_metal::CommandBufferRecord rec;
    rec.index = _cbIndex;
    rec.retained = (retained == YES);
    st.cbs.push_back(rec);
    return self;
}

- (BOOL)mi_isCheckedProxy { return YES; }
- (uint64_t)mi_cbIndex { return _cbIndex; }
- (uint64_t)mi_tapeGen { return _tapeGen; }

- (void)mi_trackBuffer:(id<MTLBuffer>)buf {
    if (buf != nil) _trackedBufs.insert(reinterpret_cast<uintptr_t>(buf));
}

- (void)mi_addEncoderStatsWithDispatches:(uint32_t)dispatches
                                barriers:(uint32_t)barriers
                                   blits:(uint32_t)blits
                              concurrent:(BOOL)concurrent {
    _dispatches += dispatches;
    _barriers += barriers;
    _blits += blits;
    if (concurrent) _concurrent = YES;
}

- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
    return [(NSObject*)_raw methodSignatureForSelector:sel];
}

- (void)forwardInvocation:(NSInvocation*)inv {
    [inv invokeWithTarget:_raw];
}

- (BOOL)respondsToSelector:(SEL)sel {
    if (sel == @selector(mi_isCheckedProxy)) return YES;
    return [_raw respondsToSelector:sel];
}

- (BOOL)conformsToProtocol:(Protocol*)proto {
    return [_raw conformsToProtocol:proto];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    id<MTLComputeCommandEncoder> enc = [_raw computeCommandEncoder];
    return enc ? (id<MTLComputeCommandEncoder>)[[MICheckedComputeEncoder alloc] initWithRaw:enc commandBuffer:self concurrent:NO] : nil;
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    id<MTLComputeCommandEncoder> enc = [_raw computeCommandEncoderWithDispatchType:dispatchType];
    const BOOL conc = (dispatchType == MTLDispatchTypeConcurrent);
    return enc ? (id<MTLComputeCommandEncoder>)[[MICheckedComputeEncoder alloc] initWithRaw:enc commandBuffer:self concurrent:conc] : nil;
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor*)descriptor {
    id<MTLComputeCommandEncoder> enc = [_raw computeCommandEncoderWithDescriptor:descriptor];
    const BOOL conc = (descriptor && descriptor.dispatchType == MTLDispatchTypeConcurrent);
    return enc ? (id<MTLComputeCommandEncoder>)[[MICheckedComputeEncoder alloc] initWithRaw:enc commandBuffer:self concurrent:conc] : nil;
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    id<MTLBlitCommandEncoder> enc = [_raw blitCommandEncoder];
    return enc ? (id<MTLBlitCommandEncoder>)[[MICheckedBlitEncoder alloc] initWithRaw:enc commandBuffer:self] : nil;
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor*)descriptor {
    id<MTLBlitCommandEncoder> enc = [_raw blitCommandEncoderWithDescriptor:descriptor];
    return enc ? (id<MTLBlitCommandEncoder>)[[MICheckedBlitEncoder alloc] initWithRaw:enc commandBuffer:self] : nil;
}

- (void)commit {
    auto& st = mi::checked_metal::detail::State::instance();
    const uint64_t seq = st.commit_counter.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    const uint64_t target = st.fault_target_commit.load(std::memory_order_acquire);
    const double enc_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - _t0).count();

    if (target != 0u && seq == target) {
        _faultInjected = YES;
        std::string reason;
        {
            std::lock_guard<std::mutex> lk(st.mtx);
            reason = st.fault_reason;
        }
        _faultError = [NSError errorWithDomain:@"mometal.checked.fault"
                                          code:1
                                      userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithUTF8String:reason.c_str()]}];
    }

    {
        std::lock_guard<std::mutex> lk(st.mtx);
        if (_tapeGen == st.tape_generation) {
            st.total_barriers += _barriers;
            st.total_blits += _blits;
            if (_cbIndex < st.cbs.size()) {
                auto& r = st.cbs[_cbIndex];
                r.concurrent = (_concurrent == YES);
                r.dispatches = _dispatches;
                r.barriers = _barriers;
                r.blits = _blits;
                r.encode_us = enc_us;
                r.fault_injected = (_faultInjected == YES);
            }
        }
    }

    if (_faultInjected) return;

    auto bufs = std::make_shared<std::vector<uintptr_t>>(_trackedBufs.begin(), _trackedBufs.end());
    auto released = std::make_shared<std::atomic<bool>>(false);
    _committedBufs = bufs;
    _inFlightReleased = released;
    st.add_in_flight(*bufs);
    [_raw addCompletedHandler:^(id<MTLCommandBuffer>) {
        if (!released->exchange(true, std::memory_order_acq_rel)) {
            mi::checked_metal::detail::State::instance().release_in_flight(*bufs);
        }
    }];
    [_raw commit];
}

- (void)waitUntilCompleted {
    if (_faultInjected) return;
    [_raw waitUntilCompleted];
    if (_inFlightReleased && !_inFlightReleased->exchange(true, std::memory_order_acq_rel)) {
        mi::checked_metal::detail::State::instance().release_in_flight(*_committedBufs);
    }
}

- (MTLCommandBufferStatus)status {
    if (_faultInjected) return MTLCommandBufferStatusError;
    const MTLCommandBufferStatus s = [_raw status];
    if (s >= MTLCommandBufferStatusCompleted && _inFlightReleased &&
        !_inFlightReleased->exchange(true, std::memory_order_acq_rel)) {
        mi::checked_metal::detail::State::instance().release_in_flight(*_committedBufs);
    }
    return s;
}

- (NSError*)error {
    if (_faultInjected) return _faultError;
    return [_raw error];
}

@end

@implementation MICheckedCommandQueue {
    id<MTLCommandQueue> _raw;
}

- (instancetype)initWithRaw:(id<MTLCommandQueue>)raw {
    _raw = raw;
    return self;
}

- (BOOL)mi_isCheckedProxy { return YES; }

- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
    return [(NSObject*)_raw methodSignatureForSelector:sel];
}

- (void)forwardInvocation:(NSInvocation*)inv {
    [inv invokeWithTarget:_raw];
}

- (BOOL)respondsToSelector:(SEL)sel {
    if (sel == @selector(mi_isCheckedProxy)) return YES;
    return [_raw respondsToSelector:sel];
}

- (BOOL)conformsToProtocol:(Protocol*)proto {
    return [_raw conformsToProtocol:proto];
}

- (id<MTLCommandBuffer>)commandBuffer {
    id<MTLCommandBuffer> cb = [_raw commandBuffer];
    return cb ? (id<MTLCommandBuffer>)[[MICheckedCommandBuffer alloc] initWithRaw:cb retained:YES] : nil;
}

- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    id<MTLCommandBuffer> cb = [_raw commandBufferWithUnretainedReferences];
    return cb ? (id<MTLCommandBuffer>)[[MICheckedCommandBuffer alloc] initWithRaw:cb retained:NO] : nil;
}

- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor*)descriptor {
    id<MTLCommandBuffer> cb = [_raw commandBufferWithDescriptor:descriptor];
    const BOOL ret = descriptor ? descriptor.retainedReferences : YES;
    return cb ? (id<MTLCommandBuffer>)[[MICheckedCommandBuffer alloc] initWithRaw:cb retained:ret] : nil;
}

@end


namespace mi::checked_metal {

id<MTLCommandQueue> wrap_queue(id<MTLCommandQueue> raw_queue) {
    if (raw_queue == nil) return nil;
    return (id<MTLCommandQueue>)[[MICheckedCommandQueue alloc] initWithRaw:raw_queue];
}


} // namespace mi::checked_metal
