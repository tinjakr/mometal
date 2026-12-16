// Checked Metal proxy layer + dispatch tape implementation (included by src/core/metal_ctx.mm).
// Keeps mm_files_outside_ane within ratchet while placing the checked HAL in src/hal/.
#pragma once

#include "hal/checked_metal.hpp"
#include "core/options.hpp"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mi::checked_metal {
namespace detail {

struct BindingSpec {
    uint32_t index = 0;
    uint64_t data_size = 0;
    uint64_t alignment = 0;
    bool is_struct = false;
    bool reads = true;
    bool writes = false;
};

struct PipelineMeta {
    std::string kernel_name;
    std::string fc_hash;
    uint64_t max_tg_threads = 0;
    bool has_reflection = false;
    std::vector<BindingSpec> bindings;
};

struct BufferRange {
    uintptr_t ptr = 0;  // (__bridge const void*)buf.heap if heap-backed, else (__bridge const void*)buf
    uint64_t begin = 0; // heapOffset for MTLHeapTypePlacement, else 0
    uint64_t end = 0;   // heapOffset + length for MTLHeapTypePlacement, else UINT64_MAX
};

struct State {
    std::atomic<int> enabled_override{-1}; // -1 = read env once, 0 = off, 1 = on
    std::atomic<bool> abort_on_violation{true};
    std::atomic<uint64_t> commit_counter{0};
    std::atomic<uint64_t> fault_target_commit{0};

    std::mutex mtx;
    std::string fault_reason = "injected command buffer fault";
    uint64_t tape_generation = 0;
    std::unordered_map<uintptr_t, uint32_t> in_flight_refcount;

    std::vector<CommandBufferRecord> cbs;
    std::vector<DispatchRecord> dispatches;
    std::vector<std::string> violations;
    uint64_t total_barriers = 0;
    uint64_t total_binds = 0;
    uint64_t total_blits = 0;

    static State& instance() {
        static State* s = new State();
        return *s;
    }

    bool env_enabled() const noexcept {
        static const bool env_on = []() {
            try {
                return options::get_bool(options::OptionId::Checked, false);
            } catch (...) {
                return false;
            }
        }();
        return env_on;
    }

    bool active() const noexcept {
        const int ov = enabled_override.load(std::memory_order_acquire);
        return (ov >= 0) ? (ov != 0) : env_enabled();
    }

    void record_violation(const std::string& msg) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            violations.push_back(msg);
        }
        std::fprintf(stderr, "[checked-metal] VIOLATION: %s\n", msg.c_str());
        if (abort_on_violation.load(std::memory_order_acquire)) {
            std::fflush(stderr);
            std::abort();
        }
    }

    void add_in_flight(const std::vector<uintptr_t>& bufs) {
        if (bufs.empty()) return;
        std::lock_guard<std::mutex> lk(mtx);
        for (uintptr_t p : bufs) {
            in_flight_refcount[p] += 1u;
        }
    }

    void release_in_flight(const std::vector<uintptr_t>& bufs) {
        if (bufs.empty()) return;
        std::lock_guard<std::mutex> lk(mtx);
        for (uintptr_t p : bufs) {
            auto it = in_flight_refcount.find(p);
            if (it != in_flight_refcount.end()) {
                if (it->second <= 1u) {
                    in_flight_refcount.erase(it);
                } else {
                    it->second -= 1u;
                }
            }
        }
    }
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

static std::string compute_seq_sha256(const std::vector<DispatchRecord>& dispatches) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    for (const auto& d : dispatches) {
        std::string line = d.kernel + "|" + d.fc_hash + "\n";
        CC_SHA256_Update(&ctx, line.data(), static_cast<CC_LONG>(line.size()));
    }
    unsigned char dig[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(dig, &ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        out.push_back(kHex[(dig[i] >> 4) & 0xFu]);
        out.push_back(kHex[dig[i] & 0xFu]);
    }
    return out;
}

} // namespace detail
} // namespace mi::checked_metal

@interface MIPipelineMetaBox : NSObject {
@public
    mi::checked_metal::detail::PipelineMeta meta;
}
@end
@implementation MIPipelineMetaBox
@end

static const void* kCheckedMetaAssocKey = &kCheckedMetaAssocKey;

// ============================================================================
// Objective-C NSProxy hierarchy wrapping MTLCommandQueue -> CB -> Encoders
// ============================================================================
namespace mi::checked_metal {

bool is_enabled() noexcept {
    return detail::State::instance().active();
}

void set_enabled(bool on) noexcept {
    detail::State::instance().enabled_override.store(on ? 1 : 0, std::memory_order_release);
}

void set_abort_on_violation(bool on) noexcept {
    detail::State::instance().abort_on_violation.store(on, std::memory_order_release);
}

void reset_tape() {
    auto& st = detail::State::instance();
    std::lock_guard<std::mutex> lk(st.mtx);
    ++st.tape_generation;
    st.cbs.clear();
    st.dispatches.clear();
    st.total_barriers = 0;
    st.total_binds = 0;
    st.total_blits = 0;
}

TapeSummary snapshot_summary() {
    auto& st = detail::State::instance();
    std::lock_guard<std::mutex> lk(st.mtx);
    TapeSummary s;
    s.command_buffers = static_cast<uint64_t>(st.cbs.size());
    s.dispatches = static_cast<uint64_t>(st.dispatches.size());
    s.barriers = st.total_barriers;
    s.binds = st.total_binds;
    s.blits = st.total_blits;
    s.violations = static_cast<uint64_t>(st.violations.size());
    s.kernel_seq_sha256 = detail::compute_seq_sha256(st.dispatches);
    return s;
}

std::vector<std::string> snapshot_violations() {
    auto& st = detail::State::instance();
    std::lock_guard<std::mutex> lk(st.mtx);
    return st.violations;
}

void clear_violations() {
    auto& st = detail::State::instance();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.violations.clear();
}

bool write_tape_json(const std::string& path) {
    if (path.empty()) return false;
    auto& st = detail::State::instance();
    std::vector<CommandBufferRecord> cbs;
    std::vector<DispatchRecord> dispatches;
    std::vector<std::string> violations;
    uint64_t barriers = 0, binds = 0, blits = 0;
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        cbs = st.cbs;
        dispatches = st.dispatches;
        violations = st.violations;
        barriers = st.total_barriers;
        binds = st.total_binds;
        blits = st.total_blits;
    }
    const std::string seq_hash = detail::compute_seq_sha256(dispatches);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) return false;
    ofs << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"summary\": {\n"
        << "    \"command_buffers\": " << cbs.size() << ",\n"
        << "    \"dispatches\": " << dispatches.size() << ",\n"
        << "    \"barriers\": " << barriers << ",\n"
        << "    \"binds\": " << binds << ",\n"
        << "    \"blits\": " << blits << ",\n"
        << "    \"violations\": " << violations.size() << ",\n"
        << "    \"kernel_seq_sha256\": \"" << seq_hash << "\"\n"
        << "  },\n"
        << "  \"command_buffers\": [\n";
    for (size_t i = 0; i < cbs.size(); ++i) {
        const auto& c = cbs[i];
        ofs << "    {\"index\": " << c.index
            << ", \"retained\": " << (c.retained ? "true" : "false")
            << ", \"concurrent\": " << (c.concurrent ? "true" : "false")
            << ", \"dispatches\": " << c.dispatches
            << ", \"barriers\": " << c.barriers
            << ", \"blits\": " << c.blits
            << ", \"encode_us\": " << c.encode_us
            << ", \"fault_injected\": " << (c.fault_injected ? "true" : "false") << "}"
            << (i + 1 < cbs.size() ? ",\n" : "\n");
    }
    ofs << "  ],\n  \"dispatches\": [\n";
    for (size_t i = 0; i < dispatches.size(); ++i) {
        const auto& d = dispatches[i];
        ofs << "    {\"cb\": " << d.cb_index
            << ", \"kernel\": \"" << detail::json_escape(d.kernel) << "\""
            << ", \"fc_hash\": \"" << detail::json_escape(d.fc_hash) << "\""
            << ", \"grid\": [" << d.grid[0] << "," << d.grid[1] << "," << d.grid[2] << "]"
            << ", \"tg\": [" << d.tg[0] << "," << d.tg[1] << "," << d.tg[2] << "]"
            << ", \"binds\": " << d.binds
            << ", \"param_bytes\": " << d.param_bytes
            << ", \"concurrent\": " << (d.concurrent ? "true" : "false") << "}"
            << (i + 1 < dispatches.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

void inject_fault_on_commit(uint64_t commit_seq_1based, const std::string& reason) {
    auto& st = detail::State::instance();
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        st.fault_reason = reason;
    }
    st.fault_target_commit.store(commit_seq_1based, std::memory_order_release);
}

void clear_fault_injection() {
    detail::State::instance().fault_target_commit.store(0u, std::memory_order_release);
}

uint64_t total_commits() noexcept {
    return detail::State::instance().commit_counter.load(std::memory_order_acquire);
}

bool is_proxy(id obj) noexcept {
    if (obj == nil) return false;
    return [obj respondsToSelector:@selector(mi_isCheckedProxy)];
}

void register_pipeline(id<MTLComputePipelineState> pso,
                       const std::string& kernel_name,
                       const std::string& fc_hash,
                       MTLComputePipelineReflection* reflection) {
    if (pso == nil) return;
    detail::PipelineMeta meta;
    meta.kernel_name = kernel_name;
    meta.fc_hash = fc_hash.empty() ? "0" : fc_hash;
    meta.max_tg_threads = static_cast<uint64_t>(pso.maxTotalThreadsPerThreadgroup);
    if (reflection != nil) {
        meta.has_reflection = true;
        if (@available(macOS 13.0, *)) {
            for (id<MTLBinding> b in reflection.bindings) {
                if (b.type != MTLBindingTypeBuffer || !b.used) continue;
                id<MTLBufferBinding> bb = (id<MTLBufferBinding>)b;
                detail::BindingSpec spec;
                spec.index = static_cast<uint32_t>(b.index);
                spec.data_size = static_cast<uint64_t>(bb.bufferDataSize);
                spec.alignment = static_cast<uint64_t>(bb.bufferAlignment);
                spec.is_struct = (bb.bufferDataType == MTLDataTypeStruct);
                spec.reads = (b.access == MTLBindingAccessReadOnly || b.access == MTLBindingAccessReadWrite);
                spec.writes = (b.access == MTLBindingAccessWriteOnly || b.access == MTLBindingAccessReadWrite);
                meta.bindings.push_back(spec);
            }
        }
    }
    MIPipelineMetaBox* box = [[MIPipelineMetaBox alloc] init];
    box->meta = std::move(meta);
    objc_setAssociatedObject(pso, kCheckedMetaAssocKey, box, OBJC_ASSOCIATION_RETAIN);
}

void check_not_in_flight(id buf, const char* op_name) {
    if (buf == nil || !is_enabled()) return;
    auto& st = detail::State::instance();
    bool busy = false;
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        auto it = st.in_flight_refcount.find(reinterpret_cast<uintptr_t>(buf));
        busy = (it != st.in_flight_refcount.end() && it->second > 0u);
    }
    if (busy) {
        st.record_violation(std::string(op_name ? op_name : "purgeable_transition") +
                            " called on MTLBuffer while still referenced by an in-flight command buffer");
    }
}

void poison_scratch_f32(id<MTLBuffer> buf, id<MTLCommandQueue> q) {
    if (buf == nil || buf.length < 4u) return;
    const size_t n_u32 = buf.length / 4u;
    constexpr uint32_t kQuietNaN = 0x7FC00000u;
    if (buf.storageMode != MTLStorageModePrivate) {
        uint32_t* p = static_cast<uint32_t*>([buf contents]);
        if (p) {
            for (size_t i = 0; i < n_u32; ++i) p[i] = kQuietNaN;
        }
        return;
    }
    if (q != nil) {
        id<MTLBuffer> staging = [buf.device newBufferWithLength:buf.length options:MTLResourceStorageModeShared];
        if (staging != nil) {
            uint32_t* p = static_cast<uint32_t*>([staging contents]);
            for (size_t i = 0; i < n_u32; ++i) p[i] = kQuietNaN;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:staging sourceOffset:0 toBuffer:buf destinationOffset:0 size:buf.length];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
}

} // namespace mi::checked_metal
