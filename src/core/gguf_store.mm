#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gguf_store.hpp"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace mi {

namespace {

id<MTLBuffer> make_gguf_nocopy_buffer(id<MTLDevice> device,
                                      std::shared_ptr<MmapRegion> region,
                                      size_t offset,
                                      size_t length) {
    if (!region || !region->ptr || region->ptr == MAP_FAILED || length == 0u ||
        offset > region->size || length > region->size - offset) {
        return nil;
    }
    void* buf_ptr = reinterpret_cast<uint8_t*>(region->ptr) + offset;
    __block std::shared_ptr<MmapRegion> owner = std::move(region);
    return [device newBufferWithBytesNoCopy:buf_ptr
                                     length:length
                                    options:MTLResourceStorageModeShared
                                deallocator:^(void* /*ptr*/, NSUInteger /*len*/) {
                                    owner.reset();
                                }];
}

DType ggml_to_dtype(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:  return DType::F32;
        case GgmlType::F16:  return DType::F16;
        case GgmlType::BF16: return DType::BF16;
        case GgmlType::I32:  return DType::I32;
        default:             return DType::U8;
    }
}

uint32_t checked_ggml_row_bytes(GgmlType type, uint32_t in_dim, const std::string& name) {
    const uint32_t bs = ggml_block_size(type);
    const uint32_t ts = ggml_type_size(type);
    if (bs == 0u || ts == 0u || (in_dim % bs) != 0u) return 0u;
    const uint64_t rb = static_cast<uint64_t>(in_dim / bs) * static_cast<uint64_t>(ts);
    if (rb > static_cast<uint64_t>(UINT32_MAX)) {
        throw std::runtime_error("GgufMetalStore: row_bytes overflow for tensor: " + name);
    }
    return static_cast<uint32_t>(rb);
}

} // namespace

GgufMetalStore::~GgufMetalStore() {
    clear();
}

void GgufMetalStore::clear() {
    @autoreleasepool {
        tensors_.clear();
        for (auto& s : shards_) {
            s.mtl_buffer = nil;
            for (auto& sr : s.sub_ranges) sr.mtl_buffer = nil;
            s.sub_ranges.clear();
            s.region.reset();
            s.mmap_ptr = nullptr;
        }
        shards_.clear();
        total_mapped_bytes_ = 0u;
    }
}

bool GgufMetalStore::has(const std::string& name) const noexcept {
    return tensors_.find(name) != tensors_.end();
}

const GgufTensorMetalView& GgufMetalStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("GgufMetalStore: tensor not found: " + name);
    }
    return it->second;
}

void GgufMetalStore::load(id device_id, const GgufFile& gguf,
                          const std::vector<std::string>& skip_tensors,
                          bool prefetch_now) {
    clear();
    if (!gguf.valid()) {
        throw std::runtime_error("GgufMetalStore: GgufFile is not open");
    }

    struct RollbackGuard {
        GgufMetalStore* self;
        bool active = true;
        ~RollbackGuard() {
            if (active) self->clear();
        }
    } rollback{this};

    id<MTLDevice> dev = (id<MTLDevice>)device_id;
    const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t max_buf_len = static_cast<size_t>([dev maxBufferLength]);
    std::unordered_set<std::string> skip_set(skip_tensors.begin(), skip_tensors.end());

    const auto& shard_metas = gguf.shards();
    shards_.resize(shard_metas.size());

    // Group tensor indices by shard.
    std::vector<std::vector<size_t>> shard_tensors(shard_metas.size());
    const auto& all_tensors = gguf.tensors();
    for (size_t i = 0; i < all_tensors.size(); ++i) {
        const auto& ti = all_tensors[i];
        if (skip_set.count(ti.name) != 0u) continue;
        if (ti.shard_idx < shard_metas.size()) {
            shard_tensors[ti.shard_idx].push_back(i);
        }
    }

    for (size_t si = 0; si < shard_metas.size(); ++si) {
        const auto& sm = shard_metas[si];
        if (shard_tensors[si].empty()) continue;

        const int fd = ::open(sm.path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("GgufMetalStore: failed to open shard: " + sm.path);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("GgufMetalStore: invalid or non-regular shard: " + sm.path);
        }
        const size_t file_sz = static_cast<size_t>(st.st_size);
        const size_t mapped_sz = ((file_sz + page_sz - 1u) / page_sz) * page_sz;
        void* ptr = ::mmap(nullptr, mapped_sz, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error("GgufMetalStore: mmap failed for shard: " + sm.path);
        }
        if (prefetch_now) {
            (void)::madvise(ptr, mapped_sz, MADV_WILLNEED);
        }

        MappedShard& ms = shards_[si];
        ms.path = sm.path;
        ms.region = std::make_shared<MmapRegion>(ptr, mapped_sz);
        ms.mmap_ptr = ptr;
        ms.file_size = file_sz;
        ms.mapped_size = mapped_sz;

        // Compute page-aligned byte ranges covering included tensors in this shard.
        if (mapped_sz <= max_buf_len && skip_set.empty()) {
            ms.mtl_buffer = make_gguf_nocopy_buffer(dev, ms.region, 0u, mapped_sz);
            if (ms.mtl_buffer == nil) {
                throw std::runtime_error("GgufMetalStore: Metal NoCopy buffer failed for shard: " + sm.path);
            }
            total_mapped_bytes_ += file_sz;
            for (size_t tidx : shard_tensors[si]) {
                const auto& ti = all_tensors[tidx];
                if (ti.abs_offset > file_sz || ti.nbytes > file_sz - ti.abs_offset) {
                    throw std::runtime_error("GgufMetalStore: tensor out of shard bounds: " + ti.name);
                }
                GgufTensorMetalView mv;
                mv.ggml_type = ti.type;
                mv.in_dim    = ti.in_dim();
                if (ti.ne.size() == 3u) {
                    mv.out_dim     = static_cast<uint32_t>(ti.ne[1]);
                    mv.num_experts = static_cast<uint32_t>(ti.ne[2]);
                } else {
                    mv.out_dim     = ti.out_dim();
                    mv.num_experts = 1u;
                }
                mv.row_bytes = checked_ggml_row_bytes(ti.type, mv.in_dim, ti.name);
                mv.expert_stride_bytes = static_cast<size_t>(mv.out_dim) * static_cast<size_t>(mv.row_bytes);
                mv.view.buffer   = ms.mtl_buffer;
                mv.view.offset   = static_cast<size_t>(ti.abs_offset);
                mv.view.nbytes   = static_cast<size_t>(ti.nbytes);
                mv.view.host_ptr = reinterpret_cast<const uint8_t*>(ms.mmap_ptr) + ti.abs_offset;
                mv.view.dtype    = ggml_to_dtype(ti.type);
                mv.view.shape.reserve(ti.ne.size());
                for (auto it = ti.ne.rbegin(); it != ti.ne.rend(); ++it) {
                    mv.view.shape.push_back(static_cast<int64_t>(*it));
                }
                tensors_[ti.name] = std::move(mv);
            }
        } else {
            // Merge page-aligned sub-ranges up to max_buf_len (excludes skipped tensors like CPU embed_tokens).
            struct Span { size_t lo; size_t hi; };
            std::vector<Span> spans;
            spans.reserve(shard_tensors[si].size());
            for (size_t tidx : shard_tensors[si]) {
                const auto& ti = all_tensors[tidx];
                if (ti.nbytes == 0u) continue;
                if (ti.abs_offset > file_sz || ti.nbytes > file_sz - ti.abs_offset) {
                    throw std::runtime_error("GgufMetalStore: tensor out of shard bounds: " + ti.name);
                }
                const size_t lo = (static_cast<size_t>(ti.abs_offset) / page_sz) * page_sz;
                const size_t hi = std::min<size_t>(
                    mapped_sz,
                    ((static_cast<size_t>(ti.abs_offset + ti.nbytes) + page_sz - 1u) / page_sz) * page_sz);
                spans.push_back(Span{lo, hi});
            }
            std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
                return a.lo < b.lo;
            });
            std::vector<Span> merged;
            for (const auto& sp : spans) {
                if (!merged.empty() && sp.lo <= merged.back().hi &&
                    (std::max(merged.back().hi, sp.hi) - merged.back().lo) <= max_buf_len) {
                    merged.back().hi = std::max(merged.back().hi, sp.hi);
                } else {
                    merged.push_back(sp);
                }
            }
            ms.sub_ranges.reserve(merged.size());
            for (const auto& sp : merged) {
                const size_t len = sp.hi - sp.lo;
                id<MTLBuffer> mb = make_gguf_nocopy_buffer(dev, ms.region, sp.lo, len);
                if (mb == nil) {
                    throw std::runtime_error("GgufMetalStore: Metal sub-range NoCopy failed for shard: " + sm.path);
                }
                ms.sub_ranges.push_back(MappedSubRange{sp.lo, len, mb});
                total_mapped_bytes_ += std::min<size_t>(len, file_sz - std::min<size_t>(sp.lo, file_sz));
            }
            for (size_t tidx : shard_tensors[si]) {
                const auto& ti = all_tensors[tidx];
                if (ti.nbytes == 0u) continue;
                const size_t t_lo = static_cast<size_t>(ti.abs_offset);
                const size_t t_hi = static_cast<size_t>(ti.abs_offset + ti.nbytes);
                id<MTLBuffer> hit_buf = nil;
                size_t hit_off = 0u;
                for (const auto& sr : ms.sub_ranges) {
                    if (t_lo >= sr.offset && t_hi <= sr.offset + sr.length) {
                        hit_buf = (id<MTLBuffer>)sr.mtl_buffer;
                        hit_off = t_lo - sr.offset;
                        break;
                    }
                }
                if (hit_buf == nil) {
                    throw std::runtime_error("GgufMetalStore: failed to map sub-range for tensor: " + ti.name);
                }
                GgufTensorMetalView mv;
                mv.ggml_type = ti.type;
                mv.in_dim    = ti.in_dim();
                if (ti.ne.size() == 3u) {
                    mv.out_dim     = static_cast<uint32_t>(ti.ne[1]);
                    mv.num_experts = static_cast<uint32_t>(ti.ne[2]);
                } else {
                    mv.out_dim     = ti.out_dim();
                    mv.num_experts = 1u;
                }
                mv.row_bytes = checked_ggml_row_bytes(ti.type, mv.in_dim, ti.name);
                mv.expert_stride_bytes = static_cast<size_t>(mv.out_dim) * static_cast<size_t>(mv.row_bytes);
                mv.view.buffer   = hit_buf;
                mv.view.offset   = hit_off;
                mv.view.nbytes   = static_cast<size_t>(ti.nbytes);
                mv.view.host_ptr = reinterpret_cast<const uint8_t*>(ms.mmap_ptr) + ti.abs_offset;
                mv.view.dtype    = ggml_to_dtype(ti.type);
                mv.view.shape.reserve(ti.ne.size());
                for (auto it = ti.ne.rbegin(); it != ti.ne.rend(); ++it) {
                    mv.view.shape.push_back(static_cast<int64_t>(*it));
                }
                tensors_[ti.name] = std::move(mv);
            }
        }
    }
    rollback.active = false;
}

} // namespace mi
