#pragma once

// Shared MICACHE3 file I/O primitives for Qwen3.8, Qwen4, and Inkling2 models:
// - Bounded F_NOCACHE streaming writer (RAII temp file + single-pass sequential hash when writes are
//   in-order, falling back to 4 MiB pread hash only for out-of-order sliced writes + fsync + atomic rename)
// - Batched GPU->staging->disk BlitStreamBatcher (packs small GDN/PLE/conv blits into 1 CB per flush)
// - Atomic monolithic async writer (used by background save_thread)
// - RAII page-aligned mmap reader with MICACHE1/2/3 header parsing and integrity checksum verification
// - MemoryGovernor staging-cap lookup (with MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES override)

#include "memory_governor.hpp"
#include "options.hpp"
#include "prefix_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "metal_ctx.hpp"
#endif

namespace mi::state_io {

inline constexpr char kZeroPad16[16] = {};

inline size_t micache_staging_threshold_bytes(uint64_t recommended_max_working_set_bytes) noexcept {
    const auto mem_budgets = MemoryGovernor::compute_budgets(recommended_max_working_set_bytes);
    size_t staging_cap = mem_budgets.micache_staging_bytes;
    try {
        if (auto ov = options::get_u64(options::OptionId::MicacheStreamThreshold)) {
            if (*ov >= 65536ull) staging_cap = static_cast<size_t>(*ov);
        }
    } catch (...) {}
    return staging_cap;
}

inline std::string make_temp_checkpoint_path(const std::string& path, uint64_t tmp_seq) {
    return path + "." + std::to_string(static_cast<long>(::getpid())) + "." +
           std::to_string(tmp_seq) + ".tmp";
}

inline bool write_all_fd(int fd, const void* buf, size_t nbytes) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        // One write(2) call on macOS is limited to <2 GiB; write slices of at most 16 MiB.
        const size_t chunk = std::min<size_t>(nbytes - done, 16ull << 20);
        ssize_t w = ::write(fd, p + done, chunk);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

inline bool pwrite_all_fd(int fd, const void* buf, size_t nbytes, uint64_t file_off) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 16ull << 20);
        ssize_t w = ::pwrite(fd, p + done, chunk, static_cast<off_t>(file_off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

// Atomic monolithic MICACHE3 writer used inside background save threads or small checkpoints.
inline bool write_micache_v3_atomic(
    const std::string& path,
    uint64_t tmp_seq,
    const PrefixCacheHeader& hdr,
    const std::vector<int>& tokens,
    const MultimodalCacheMeta& meta,
    const std::vector<uint64_t>& image_hashes,
    MicacheV3Ext v3_ext,
    const void* stage_ptr,
    size_t total_state,
    bool log_errors = false) noexcept
{
    const size_t tok_bytes = tokens.size() * sizeof(int);
    const size_t img_bytes = image_hashes.size() * sizeof(uint64_t);
    const uint64_t pre_pad_off = sizeof(hdr) + tok_bytes + sizeof(meta) + img_bytes + sizeof(v3_ext);
    const size_t pad_bytes = static_cast<size_t>(micache_align16(pre_pad_off) - pre_pad_off);

    v3_ext.payload_hash = compute_micache_v3_hash(
        hdr, v3_ext,
        tokens.data(), tok_bytes,
        meta,
        image_hashes.empty() ? nullptr : image_hashes.data(), img_bytes,
        stage_ptr, total_state);

    const std::string tmp_path = make_temp_checkpoint_path(path, tmp_seq);
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        if (log_errors) {
            std::fprintf(stderr, "[prefix_cache] Failed to create temp checkpoint %s (errno=%d)\n",
                         tmp_path.c_str(), errno);
        }
        return false;
    }
    set_fd_nocache(fd);

    bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
              write_all_fd(fd, tokens.data(), tok_bytes) &&
              write_all_fd(fd, &meta, sizeof(meta)) &&
              (img_bytes == 0 || write_all_fd(fd, image_hashes.data(), img_bytes)) &&
              write_all_fd(fd, &v3_ext, sizeof(v3_ext)) &&
              (pad_bytes == 0 || write_all_fd(fd, kZeroPad16, pad_bytes)) &&
              write_all_fd(fd, stage_ptr, total_state);
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;

    if (ok) {
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (!ec) return true;
        if (log_errors) {
            std::fprintf(stderr, "[prefix_cache] Failed to rename %s -> %s: %s\n",
                         tmp_path.c_str(), path.c_str(), ec.message().c_str());
        }
    }
    std::error_code rec;
    std::filesystem::remove(tmp_path, rec);
    return false;
}

// RAII F_NOCACHE streaming MICACHE3 writer:
// - Automatically feeds an in-flight MicacheFastHasher whenever payload writes land sequentially at
//   `state_base_off + seq_hashed_` (zero second SSD read pass for sequential checkpoints!).
// - Falls back seamlessly to a bounded 4 MiB pread pass ONLY for any trailing bytes written out of order.
// - Automatically removes the temp file on any early return / exception.
class MicacheStreamWriter {
public:
    MicacheStreamWriter() = default;
    MicacheStreamWriter(const MicacheStreamWriter&) = delete;
    MicacheStreamWriter& operator=(const MicacheStreamWriter&) = delete;

    ~MicacheStreamWriter() { abort_and_cleanup(); }

    bool open(const std::string& final_path, uint64_t tmp_seq) {
        abort_and_cleanup();
        final_path_ = final_path;
        tmp_path_ = make_temp_checkpoint_path(final_path, tmp_seq);
        fd_ = ::open(tmp_path_.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd_ < 0) {
            tmp_path_.clear();
            return false;
        }
        set_fd_nocache(fd_);
        committed_ = false;
        has_seq_hasher_ = false;
        seq_hash_broken_ = false;
        state_base_off_ = 0;
        seq_hashed_bytes_ = 0;
        return true;
    }

    bool pwrite_all(const void* buf, size_t nbytes, uint64_t file_off) noexcept {
        if (fd_ < 0) return false;
        if (!pwrite_all_fd(fd_, buf, nbytes, file_off)) return false;
        if (has_seq_hasher_ && nbytes > 0) {
            const uint64_t nbytes_u64 = static_cast<uint64_t>(nbytes);
            const uint64_t hashed_end = state_base_off_ + static_cast<uint64_t>(seq_hashed_bytes_);
            if (!seq_hash_broken_ && file_off == hashed_end) {
                seq_hasher_.update(buf, nbytes);
                seq_hashed_bytes_ += nbytes;
            } else {
                // Overflow-safe check for any write overlapping [state_base_off_, hashed_end),
                // including straddling writes that start below state_base_off_.
                const bool touches_payload =
                    (file_off >= state_base_off_) || (nbytes_u64 > (state_base_off_ - file_off));
                if (touches_payload) {
                    if (seq_hashed_bytes_ > 0u && file_off < hashed_end) {
                        // Overwrite of already-hashed bytes: must re-hash from scratch in finalize.
                        seq_hashed_bytes_ = 0;
                        seq_hasher_ = MicacheFastHasher(seq_seed_);
                    }
                    seq_hash_broken_ = true;
                }
            }
        }
        return true;
    }

    bool write_v3_prefix(
        const PrefixCacheHeader& hdr,
        const std::vector<int>& tokens,
        const MultimodalCacheMeta& meta,
        const std::vector<uint64_t>& image_hashes,
        const MicacheV3Ext& v3_ext,
        uint64_t& out_v3_ext_off,
        uint64_t& out_state_base_off) noexcept
    {
        const size_t tok_bytes = tokens.size() * sizeof(int);
        const size_t img_bytes = image_hashes.size() * sizeof(uint64_t);
        out_v3_ext_off = sizeof(hdr) + tok_bytes + sizeof(meta) + img_bytes;
        const uint64_t pre_pad_off = out_v3_ext_off + sizeof(v3_ext);
        out_state_base_off = micache_align16(pre_pad_off);
        const size_t pad_bytes = static_cast<size_t>(out_state_base_off - pre_pad_off);

        const bool ok =
            pwrite_all_fd(fd_, &hdr, sizeof(hdr), 0) &&
            pwrite_all_fd(fd_, tokens.data(), tok_bytes, sizeof(hdr)) &&
            pwrite_all_fd(fd_, &meta, sizeof(meta), sizeof(hdr) + tok_bytes) &&
            (img_bytes == 0 || pwrite_all_fd(fd_, image_hashes.data(), img_bytes, sizeof(hdr) + tok_bytes + sizeof(meta))) &&
            pwrite_all_fd(fd_, &v3_ext, sizeof(v3_ext), out_v3_ext_off) &&
            (pad_bytes == 0 || pwrite_all_fd(fd_, kZeroPad16, pad_bytes, pre_pad_off));
        if (ok) {
            state_base_off_ = out_state_base_off;
            seq_seed_ = compute_micache_v3_header_seed(
                hdr, v3_ext,
                tokens.data(), tok_bytes,
                meta,
                image_hashes.empty() ? nullptr : image_hashes.data(), img_bytes);
            seq_hasher_ = MicacheFastHasher(seq_seed_);
            seq_hashed_bytes_ = 0;
            seq_hash_broken_ = false;
            has_seq_hasher_ = true;
        }
        return ok;
    }

    size_t sequentially_hashed_bytes() const noexcept { return seq_hashed_bytes_; }

    // Finalizes bit-exact MICACHE3 payload_hash (0 bytes pread if written sequentially, otherwise
    // hashes only the suffix past `seq_hashed_bytes_` in bounded 4 MiB chunks), patches v3_ext,
    // fsyncs, closes, and atomically renames the temp file into place.
    bool finalize_and_rename(
        const PrefixCacheHeader& hdr,
        const std::vector<int>& tokens,
        const MultimodalCacheMeta& meta,
        const std::vector<uint64_t>& image_hashes,
        MicacheV3Ext v3_ext,
        uint64_t v3_ext_off,
        uint64_t state_base_off,
        size_t total_state)
    {
        if (fd_ < 0) return false;
        const size_t tok_bytes = tokens.size() * sizeof(int);
        const size_t img_bytes = image_hashes.size() * sizeof(uint64_t);
        const uint64_t seed = compute_micache_v3_header_seed(
            hdr, v3_ext,
            tokens.data(), tok_bytes,
            meta,
            image_hashes.empty() ? nullptr : image_hashes.data(), img_bytes);
        MicacheFastHasher hasher;
        size_t hashed = 0;
        if (has_seq_hasher_ && seed == seq_seed_ &&
            state_base_off == state_base_off_ && seq_hashed_bytes_ <= total_state) {
            hasher = seq_hasher_;
            hashed = seq_hashed_bytes_;
        } else {
            hasher = MicacheFastHasher(seed);
            hashed = 0;
        }
        if (hashed < total_state) {
            std::vector<uint8_t> rbuf(std::min<size_t>(4ull << 20, total_state - hashed));
            while (hashed < total_state) {
                const size_t want = std::min<size_t>(rbuf.size(), total_state - hashed);
                ssize_t nr = ::pread(fd_, rbuf.data(), want, static_cast<off_t>(state_base_off + hashed));
                if (nr < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (nr == 0) return false;
                hasher.update(rbuf.data(), static_cast<size_t>(nr));
                hashed += static_cast<size_t>(nr);
            }
        }
        v3_ext.payload_hash = hasher.finalize();
        if (!pwrite_all_fd(fd_, &v3_ext, sizeof(v3_ext), v3_ext_off)) return false;
        if (::fsync(fd_) != 0) return false;

        int close_rc = ::close(fd_);
        fd_ = -1;
        if (close_rc != 0) return false;

        std::error_code ec;
        std::filesystem::rename(tmp_path_, final_path_, ec);
        if (ec) return false;

        committed_ = true;
        tmp_path_.clear();
        return true;
    }

    void abort_and_cleanup() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (!committed_ && !tmp_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path_, ec);
            tmp_path_.clear();
        }
    }

private:
    int fd_ = -1;
    bool committed_ = false;
    bool has_seq_hasher_ = false;
    bool seq_hash_broken_ = false;
    uint64_t state_base_off_ = 0;
    uint64_t seq_seed_ = 0;
    size_t seq_hashed_bytes_ = 0;
    MicacheFastHasher seq_hasher_{};
    std::string final_path_;
    std::string tmp_path_;
};

// Parsed & integrity-verified view into an mmap'd MICACHE1/2/3 checkpoint file.
struct ParsedMicacheFile {
    PrefixCacheHeader hdr{};
    MultimodalCacheMeta meta{};
    MicacheV3Ext v3_ext{};
    bool is_v2 = false;
    bool is_v3 = false;
    bool is_aligned16 = false;
    size_t tok_bytes = 0;
    size_t img_off = 0;
    size_t img_count = 0;
    size_t data_off = 0;
    size_t file_size = 0;
};

// RAII read-only page-aligned mmap reader with MADV_DONTNEED teardown.
class MicacheMmapReader {
public:
    MicacheMmapReader() = default;
    MicacheMmapReader(const MicacheMmapReader&) = delete;
    MicacheMmapReader& operator=(const MicacheMmapReader&) = delete;

    ~MicacheMmapReader() { reset(); }

    void reset() noexcept {
        if (mapped_ && mapped_ != MAP_FAILED) {
            (void)::madvise(mapped_, map_len_, MADV_DONTNEED);
            ::munmap(mapped_, map_len_);
        }
        mapped_ = nullptr;
        map_len_ = 0;
        file_size_ = 0;
    }

    const uint8_t* data() const noexcept { return reinterpret_cast<const uint8_t*>(mapped_); }
    void* raw_mapped() const noexcept { return mapped_; }
    size_t map_len() const noexcept { return map_len_; }
    size_t file_size() const noexcept { return file_size_; }

    bool open_and_parse(
        const std::string& path,
        uint64_t expected_model_hash,
        uint32_t max_pos,
        bool require_v3,
        bool allow_images,
        bool log_errors,
        ParsedMicacheFile& out) noexcept
    {
        reset();
        out = ParsedMicacheFile{};

        int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
        if (fd < 0) return false;
        set_fd_nocache(fd);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_size < static_cast<off_t>(sizeof(PrefixCacheHeader))) {
            ::close(fd);
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);
        const size_t page_sz = static_cast<size_t>(::getpagesize());
        map_len_ = ((file_size_ + page_sz - 1u) / page_sz) * page_sz;
        mapped_ = ::mmap(nullptr, map_len_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            map_len_ = 0;
            file_size_ = 0;
            return false;
        }

        auto fail = [&]() noexcept -> bool {
            reset();
            out = ParsedMicacheFile{};
            return false;
        };

        const uint8_t* base = data();
        std::memcpy(&out.hdr, base, sizeof(out.hdr));
        if (!parse_micache_header(out.hdr, out.is_v2, out.is_aligned16) ||
            out.hdr.model_hash != expected_model_hash ||
            out.hdr.pos < 1u ||
            out.hdr.pos > max_pos) {
            return fail();
        }
        out.is_v3 = is_micache_v3(out.hdr);
        if (require_v3 && !out.is_v3) return fail();

        out.file_size = file_size_;
        out.tok_bytes = static_cast<size_t>(out.hdr.pos) * sizeof(int);
        if (out.tok_bytes > file_size_ - sizeof(PrefixCacheHeader)) return fail();
        size_t cursor = sizeof(PrefixCacheHeader) + out.tok_bytes;

        if (out.is_v2) {
            if (sizeof(MultimodalCacheMeta) > file_size_ - cursor) return fail();
            std::memcpy(&out.meta, base + cursor, sizeof(out.meta));
            cursor += sizeof(out.meta);
            if (!allow_images && out.meta.num_images != 0u) return fail();
            if (static_cast<size_t>(out.meta.num_images) > (file_size_ - cursor) / sizeof(uint64_t)) return fail();
            out.img_off = cursor;
            out.img_count = static_cast<size_t>(out.meta.num_images);
            cursor += out.img_count * sizeof(uint64_t);
        }

        if (out.is_v3) {
            if (sizeof(MicacheV3Ext) > file_size_ - cursor) return fail();
            std::memcpy(&out.v3_ext, base + cursor, sizeof(out.v3_ext));
            cursor += sizeof(out.v3_ext);
        }

        const uint64_t aligned_off = out.is_aligned16
            ? micache_align16(static_cast<uint64_t>(cursor))
            : static_cast<uint64_t>(cursor);
        if (aligned_off > file_size_) return fail();
        out.data_off = static_cast<size_t>(aligned_off);
        if (out.hdr.state_bytes != file_size_ - out.data_off) return fail();

        if (out.is_v3) {
            if ((out.v3_ext.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) {
                if (log_errors) {
                    std::fprintf(stderr, "[prefix_cache] Missing required MICACHE3 checksum flag in %s\n", path.c_str());
                }
                return fail();
            }
            const uint64_t ph = compute_micache_v3_hash(
                out.hdr, out.v3_ext,
                base + sizeof(PrefixCacheHeader), out.tok_bytes,
                out.meta,
                (out.img_count > 0) ? (base + out.img_off) : nullptr, out.img_count * sizeof(uint64_t),
                base + out.data_off, static_cast<size_t>(out.hdr.state_bytes));
            if (ph != out.v3_ext.payload_hash) {
                if (log_errors) {
                    std::fprintf(stderr, "[prefix_cache] Checksum mismatch in %s (corrupted/truncated file)\n", path.c_str());
                }
                return fail();
            }
        }
        return true;
    }

private:
    void* mapped_ = nullptr;
    size_t map_len_ = 0;
    size_t file_size_ = 0;
};

#ifdef __OBJC__
// Batches many small GPU buffer->staging copies into ONE MTLCommandBuffer per staging flush,
// avoiding dozens of synchronous GPU round-trips when streaming GDN / PLE / MTP / Inkling2 states.
class BlitStreamBatcher {
public:
    BlitStreamBatcher(MetalContext& ctx, id<MTLBuffer> stage, const uint8_t* sp, size_t stage_sz,
                      MicacheStreamWriter& writer)
        : ctx_(ctx), stage_(stage), sp_(sp), stage_sz_(stage_sz), writer_(writer) {}

    bool enqueue(id src_buf, size_t nbytes, size_t pad_to, uint64_t dst_file_off, size_t base_src_off = 0) {
        if (stage_sz_ == 0 || pad_to < nbytes || (pad_to - nbytes) > sizeof(kZeroPad16)) return false;
        size_t copied = 0;
        while (copied < nbytes) {
            if (used_ == stage_sz_ && !flush()) return false;
            const size_t avail = stage_sz_ - used_;
            const size_t chunk = std::min<size_t>(nbytes - copied, avail);
            ops_.push_back(CopyOp{src_buf, base_src_off + copied, used_, chunk, dst_file_off + copied, 0u});
            used_ += chunk;
            copied += chunk;
            if (used_ == stage_sz_ && !flush()) return false;
        }
        const size_t pad = pad_to - nbytes;
        if (pad > 0) {
            if (!ops_.empty() && ops_.back().zero_pad_after == 0 &&
                ops_.back().file_off + ops_.back().size == dst_file_off + nbytes) {
                ops_.back().zero_pad_after = pad;
            } else {
                if (!flush()) return false;
                if (!writer_.pwrite_all(kZeroPad16, pad, dst_file_off + nbytes)) return false;
            }
        }
        return true;
    }

    bool flush() {
        if (ops_.empty()) return true;
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (const auto& op : ops_) {
            [blit copyFromBuffer:(id<MTLBuffer>)op.src sourceOffset:op.src_off
                        toBuffer:stage_ destinationOffset:op.stage_off size:op.size];
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            ops_.clear();
            used_ = 0;
            return false;
        }
        bool ok = true;
        for (const auto& op : ops_) {
            if (!writer_.pwrite_all(sp_ + op.stage_off, op.size, op.file_off)) { ok = false; break; }
            if (op.zero_pad_after > 0 &&
                !writer_.pwrite_all(kZeroPad16, op.zero_pad_after, op.file_off + op.size)) {
                ok = false;
                break;
            }
        }
        ops_.clear();
        used_ = 0;
        return ok;
    }

private:
    struct CopyOp {
        id src = nil;
        size_t src_off = 0;
        size_t stage_off = 0;
        size_t size = 0;
        uint64_t file_off = 0;
        size_t zero_pad_after = 0;
    };

    MetalContext& ctx_;
    id<MTLBuffer> stage_ = nil;
    const uint8_t* sp_ = nullptr;
    size_t stage_sz_ = 0;
    size_t used_ = 0;
    MicacheStreamWriter& writer_;
    std::vector<CopyOp> ops_;
};
#endif

} // namespace mi::state_io
