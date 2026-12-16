#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "options.hpp"
#include "embedded_metallib.hpp"
#include "hal/checked_metal_impl.hpp"
#include "memory_governor.hpp"
#include "metal_include.hpp"
#include "safetensors.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <mach-o/dyld.h>
#include <shared_mutex>
#include <stdexcept>
#include <sys/file.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

std::string ns_to_std(NSString* s) {
    if (!s) return "";
    const char* c = [s UTF8String];
    return c ? std::string(c) : std::string();
}

const char* mtl_cb_error_code_name(NSInteger code) {
    switch (code) {
        case MTLCommandBufferErrorNone:             return "None";
        case MTLCommandBufferErrorInternal:         return "Internal";
        case MTLCommandBufferErrorTimeout:          return "Timeout";
        case MTLCommandBufferErrorPageFault:        return "PageFault";
        case MTLCommandBufferErrorAccessRevoked:    return "AccessRevoked";
        case MTLCommandBufferErrorNotPermitted:     return "NotPermitted";
        case MTLCommandBufferErrorOutOfMemory:      return "OutOfMemory";
        case MTLCommandBufferErrorInvalidResource:  return "InvalidResource";
        case MTLCommandBufferErrorMemoryless:       return "Memoryless";
        default:                                    return "Unknown";
    }
}

// Reads the GPU core count ("gpu-core-count") from the IORegistry through a dlopen'd IOKit.
// Matches the MTLDevice registryID first, then falls back to the first IOAccelerator.
int query_ioreg_gpu_cores(uint64_t registry_id) {
    void* iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
    if (!iokit) return 0;
    struct DlCloseGuard {
        void* h;
        ~DlCloseGuard() { if (h) dlclose(h); }
    } dl_guard{iokit};
    using IdMatchingFn = CFMutableDictionaryRef (*)(uint64_t);
    using MatchingFn = CFMutableDictionaryRef (*)(const char*);
    using GetMatchingFn = uint32_t (*)(uint32_t, CFDictionaryRef);
    using CreatePropFn = CFTypeRef (*)(uint32_t, CFStringRef, CFAllocatorRef, uint32_t);
    using ReleaseFn = int (*)(uint32_t);

    auto fn_id_match = reinterpret_cast<IdMatchingFn>(dlsym(iokit, "IORegistryEntryIDMatching"));
    auto fn_match    = reinterpret_cast<MatchingFn>(dlsym(iokit, "IOServiceMatching"));
    auto fn_get      = reinterpret_cast<GetMatchingFn>(dlsym(iokit, "IOServiceGetMatchingService"));
    auto fn_prop     = reinterpret_cast<CreatePropFn>(dlsym(iokit, "IORegistryEntryCreateCFProperty"));
    auto fn_rel      = reinterpret_cast<ReleaseFn>(dlsym(iokit, "IOObjectRelease"));
    if (!fn_get || !fn_prop || !fn_rel) return 0;

    uint32_t svc = 0u;
    if (registry_id != 0u && fn_id_match) {
        CFMutableDictionaryRef id_match = fn_id_match(registry_id);
        if (id_match) {
            svc = fn_get(0u /* kIOMainPortDefault */, id_match); // consumes `id_match`
        }
    }
    if (svc == 0u && fn_match) {
        CFMutableDictionaryRef matching = fn_match("IOAccelerator");
        if (matching) {
            svc = fn_get(0u /* kIOMainPortDefault */, matching); // consumes `matching`
        }
    }
    if (svc == 0u) return 0;

    int cores = 0;
    CFTypeRef val = fn_prop(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0u);
    if (val) {
        if (CFGetTypeID(val) == CFNumberGetTypeID()) {
            int32_t n = 0;
            if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt32Type, &n) && n > 0 && n <= 512) {
                cores = static_cast<int>(n);
            }
        }
        CFRelease(val);
    }
    fn_rel(svc);
    return cores;
}

std::string executable_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return "";
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) != 0) return "";
    std::error_code ec;
    fs::path p = fs::weakly_canonical(fs::path(buf.c_str()), ec);
    if (ec) p = fs::path(buf.c_str());
    return p.parent_path().string();
}

bool paths_refer_to_same_dir(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec_a, ec_b;
    fs::path ca = fs::weakly_canonical(fs::path(a), ec_a);
    fs::path cb = fs::weakly_canonical(fs::path(b), ec_b);
    return !ec_a && !ec_b && ca == cb;
}

void estimate_chip_specs(const std::string& dev_name, uint64_t registry_id,
                         bool apple10, bool apple9, bool apple8, bool apple7,
                         GpuTier& out_tier, int& out_cores, double& out_bw) {
    std::string lo = dev_name;
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    const bool is_ultra = (lo.find("ultra") != std::string::npos);
    const bool is_max   = (lo.find("max")   != std::string::npos);
    const bool is_pro   = (lo.find("pro")   != std::string::npos);
    const bool is_m5    = (lo.find("m5")    != std::string::npos);
    const bool is_m4    = (lo.find("m4")    != std::string::npos);
    const bool is_m3    = (lo.find("m3")    != std::string::npos);
    const bool is_m2    = (lo.find("m2")    != std::string::npos);
    const bool is_m1    = (lo.find("m1")    != std::string::npos);

    if (apple10 || is_m5) out_tier = GpuTier::APPLE10;
    else if (apple9)      out_tier = GpuTier::APPLE9;
    else if (apple8)      out_tier = GpuTier::APPLE8;
    else if (apple7)      out_tier = GpuTier::APPLE7;
    else                  out_tier = GpuTier::UNKNOWN;

    if (is_m5 || apple10) {
        if (is_ultra)    { out_cores = 80; out_bw = 1000.0; }
        else if (is_max) { out_cores = 40; out_bw = 600.0; }
        else if (is_pro) { out_cores = 20; out_bw = 300.0; }
        else             { out_cores = 10; out_bw = 153.0; }
    } else if (is_m4) {
        if (is_ultra)    { out_cores = 80; out_bw = 1000.0; }
        else if (is_max) { out_cores = 40; out_bw = 546.0; }
        else if (is_pro) { out_cores = 20; out_bw = 273.0; }
        else             { out_cores = 10; out_bw = 120.0; }
    } else if (is_m3) {
        if (is_ultra)    { out_cores = 80; out_bw = 819.0; }
        else if (is_max) { out_cores = 40; out_bw = 400.0; }
        else if (is_pro) { out_cores = 18; out_bw = 150.0; }
        else             { out_cores = 10; out_bw = 100.0; }
    } else if (is_m2) {
        if (is_ultra)    { out_cores = 76; out_bw = 800.0; }
        else if (is_max) { out_cores = 38; out_bw = 400.0; }
        else if (is_pro) { out_cores = 19; out_bw = 200.0; }
        else             { out_cores = 10; out_bw = 100.0; }
    } else if (is_m1) {
        if (is_ultra)    { out_cores = 64; out_bw = 800.0; }
        else if (is_max) { out_cores = 32; out_bw = 400.0; }
        else if (is_pro) { out_cores = 16; out_bw = 200.0; }
        else             { out_cores = 8;  out_bw = 68.0; }
    } else {
        // Fallback for an unrecognized chip name.
        out_cores = is_ultra ? 64 : (is_max ? 32 : (is_pro ? 16 : 10));
        out_bw    = is_ultra ? 800.0 : (is_max ? 400.0 : (is_pro ? 200.0 : 100.0));
    }

    // The IORegistry gpu-core-count replaces the estimate. Max chips with fewer cores get a lower bandwidth.
    const int hw_cores = query_ioreg_gpu_cores(registry_id);
    if (hw_cores > 0) {
        out_cores = hw_cores;
        if (is_m4 && is_max && hw_cores <= 34) out_bw = 410.0;
        else if (is_m3 && is_max && hw_cores <= 32) out_bw = 300.0;
    }
}

std::string sanitize_slug(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    bool prev_us = false;
    for (unsigned char c : in) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(c));
            prev_us = false;
        } else if (!prev_us && !out.empty()) {
            out.push_back('_');
            prev_us = true;
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "unknown" : out;
}

std::string query_os_build() {
    char buf[128] = {};
    size_t sz = sizeof(buf) - 1u;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return sanitize_slug(std::string(buf));
    }
    return "macos";
}

bool is_shader_validation_enabled() noexcept {
    static const bool enabled = []() {
        try {
            return options::get_bool(options::OptionId::MtlShaderValidation, false);
        } catch (...) {
            return false;
        }
    }();
    return enabled;
}

std::string resolve_pso_cache_dir() {
    // MTLGPUDebugDevice (MTL_SHADER_VALIDATION=1) crashes in the _MTLBinaryArchive loader when it opens
    // an archive built without validation, so disk archives are disabled under shader validation.
    if (is_shader_validation_enabled()) {
        return "";
    }
    if (options::get_bool(options::OptionId::NoBinArchive, false)) {
        return "";
    }
    if (auto env_dir = options::get_string(options::OptionId::PsoCacheDir)) {
        const std::string& v = *env_dir;
        if (v.empty() || v == "0" || v == "none" || v == "off" || v == "NONE" || v == "OFF") {
            return ""; // MOMETAL_PSO_CACHE_DIR disables the disk archive.
        }
        return v;
    }
    auto home = options::get_string(options::OptionId::Home);
    if (!home.has_value()) return "";
    return *home + "/.cache/mometal";
}

std::string sha256_hex16(const void* data, size_t len, const std::string& salt) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (!salt.empty()) {
        CC_SHA256_Update(&ctx, salt.data(), static_cast<CC_LONG>(salt.size()));
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem > 0) {
        size_t chunk = std::min<size_t>(rem, 1u << 28);
        CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(chunk));
        p += chunk;
        rem -= chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(16);
    for (int i = 0; i < 8; ++i) {
        hex.push_back(kHex[(digest[i] >> 4) & 0xFu]);
        hex.push_back(kHex[digest[i] & 0xFu]);
    }
    return hex;
}

std::string format_hints_key(const PipelineHints& h) {
    if (h.is_default()) return "";
    return "|h=" + std::string(h.tg_size_multiple_of_exec_width ? "1" : "0") + "," +
           std::to_string(h.max_total_threads_per_tg) + "," +
           std::to_string(h.immutable_buffer_mask);
}

std::atomic<uint64_t> g_tmp_archive_seq{0};

// Advisory flock() guard around per-domain archive serialize+rename+prune so concurrent mometal processes never corrupt
// or race on ~/.cache/mometal/*.metallib files.
class ArchiveFileLock {
public:
    explicit ArchiveFileLock(const std::string& lock_path) {
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0644);
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_EX) != 0) {
                if (errno == EINTR) continue;
                ::close(fd_);
                fd_ = -1;
                break;
            }
        }
    }
    ~ArchiveFileLock() {
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_UN) != 0 && errno == EINTR) {}
            ::close(fd_);
        }
    }
    ArchiveFileLock(const ArchiveFileLock&) = delete;
    ArchiveFileLock& operator=(const ArchiveFileLock&) = delete;
private:
    int fd_ = -1;
};

struct ArchiveEntryBase {
    std::string cache_dir;
    std::string prune_prefix; // pso_archive_<gpu>_<os>_<tag>_{m30,m31,m40}_
    std::string final_filename;
    std::string final_path;
    id<MTLBinaryArchive> archive = nil;
    std::shared_mutex mtx;
    std::atomic<bool> has_entries{false};
    bool dirty = false;
};

bool populate_archive_entry(id<MTLDevice> dev, ArchiveEntryBase& st,
                            const std::string& gpu_slug, const std::string& os_build,
                            const std::string& domain_tag, const char* lang_salt,
                            const std::string& sha16) {
    const std::string cache_dir = resolve_pso_cache_dir();
    if (cache_dir.empty() || sha16.empty()) return false;
    st.cache_dir = cache_dir;
    st.prune_prefix = "pso_archive_" + gpu_slug + "_" + os_build + "_" + sanitize_slug(domain_tag) + "_" + lang_salt + "_";
    st.final_filename = st.prune_prefix + sha16 + ".metallib";
    st.final_path = cache_dir + "/" + st.final_filename;
    @autoreleasepool {
        id<MTLBinaryArchive> arch = nil;
        std::error_code ec_f;
        if (fs::is_regular_file(st.final_path, ec_f) && !ec_f) {
            NSString* ns_p = [[NSString alloc] initWithBytes:st.final_path.data()
                                                      length:st.final_path.size()
                                                    encoding:NSUTF8StringEncoding];
            if (ns_p) {
                MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
                bdesc.url = [NSURL fileURLWithPath:ns_p];
                NSError* aerr = nil;
                arch = [dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
                if (arch) st.has_entries.store(true, std::memory_order_release);
            }
        }
        if (!arch) {
            MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
            bdesc.url = nil;
            NSError* aerr = nil;
            arch = [dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
        }
        st.archive = arch;
    }
    return st.archive != nil;
}

void flush_archive_entry(ArchiveEntryBase& st) {
    std::unique_lock<std::shared_mutex> alk(st.mtx);
    if (!st.dirty || !st.archive || st.final_path.empty() || st.cache_dir.empty()) return;
    std::error_code ec;
    fs::create_directories(st.cache_dir, ec);
    if (ec) {
        st.dirty = false; // The cache directory is not writable: skip the save.
        return;
    }
    ArchiveFileLock flk(st.cache_dir + "/." + st.prune_prefix + "lock");
    const uint64_t seq = g_tmp_archive_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path = st.final_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);
    bool serialized = false;
    @autoreleasepool {
        NSString* ns_tmp = [[NSString alloc] initWithBytes:tmp_path.data()
                                                    length:tmp_path.size()
                                                  encoding:NSUTF8StringEncoding];
        if (ns_tmp) {
            NSURL* url = [NSURL fileURLWithPath:ns_tmp];
            NSError* serr = nil;
            serialized = ([st.archive serializeToURL:url error:&serr] == YES);
        }
    }
    if (serialized) {
        if (::rename(tmp_path.c_str(), st.final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
        } else {
            // Remove older archives with the same prune_prefix and 16-hex-char hash suffix.
            std::error_code ec_it;
            const size_t want_len = st.prune_prefix.size() + 16u + 9u;
            for (const auto& entry : fs::directory_iterator(st.cache_dir, ec_it)) {
                if (ec_it) break;
                std::string fn = entry.path().filename().string();
                if (fn != st.final_filename &&
                    fn.size() == want_len &&
                    fn.rfind(st.prune_prefix, 0) == 0 &&
                    fn.compare(fn.size() - 9u, 9u, ".metallib") == 0) {
                    bool hex_ok = true;
                    for (size_t i = st.prune_prefix.size(); i < st.prune_prefix.size() + 16u; ++i) {
                        const char c = fn[i];
                        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
                            hex_ok = false;
                            break;
                        }
                    }
                    if (hex_ok) {
                        std::error_code ec_rm;
                        fs::remove(entry.path(), ec_rm);
                    }
                }
            }
        }
    } else {
        ::unlink(tmp_path.c_str());
    }
    st.dirty = false;
}

id<MTLFunction> specialize_mtl_function(
    id<MTLLibrary> lib, const std::string& func_name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
    const std::vector<std::pair<uint32_t, bool>>& bool_consts,
    const std::string& err_label) {
    NSString* ns_name = [[NSString alloc] initWithBytes:func_name.data()
                                                 length:func_name.size()
                                               encoding:NSUTF8StringEncoding];
    if (!ns_name) {
        throw std::runtime_error("Invalid UTF-8 Metal function name: " + err_label);
    }
    if (u32_consts.empty() && bool_consts.empty()) {
        id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
        if (!fn || fn.functionConstantsDictionary.count > 0) {
            MTLFunctionConstantValues* empty_fc = [[MTLFunctionConstantValues alloc] init];
            NSError* ferr = nil;
            fn = [lib newFunctionWithName:ns_name constantValues:empty_fc error:&ferr];
            if (!fn) {
                std::string desc = ferr ? ns_to_std([ferr localizedDescription]) : "";
                std::string msg = !desc.empty() ? (" (" + desc + ")") : "";
                throw std::runtime_error("Metal function not found: " + err_label + msg);
            }
        }
        return fn;
    }
    MTLFunctionConstantValues* fc = [[MTLFunctionConstantValues alloc] init];
    for (const auto& [idx, val] : u32_consts) {
        uint32_t v = val;
        [fc setConstantValue:&v type:MTLDataTypeUInt atIndex:idx];
    }
    for (const auto& [idx, val] : bool_consts) {
        bool b = val;
        [fc setConstantValue:&b type:MTLDataTypeBool atIndex:idx];
    }
    NSError* ferr = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name constantValues:fc error:&ferr];
    if (!fn) {
        std::string msg = ferr ? ns_to_std([ferr localizedDescription]) : "unknown error";
        throw std::runtime_error("Metal specialized function failed (" + err_label + "): " + msg);
    }
    return fn;
}

bool is_validation_exempt_name(const char* fn_name) noexcept {
    if (!fn_name || fn_name[0] == '\0') return false;
    static constexpr const char* kExempt[] = {
        "tfc_moe_sort_bm64",
        "tfc_moe_sort_bm32",
        "tfc_moe_sort_bm8",
        "tfc_moe_sort_bm64_tg512",
        "tfc_moe_sort_bm32_tg512",
        "tfc_moe_sort_bm8_tg512",
        "tfc_q4d_gdn_core_m8",
        "tfc_qsa_topk_whole",
        "tfc_qsa_topk_part",
        "tfc_qsa_topk_merge",
        "tfc_qsa_topk_whole_tg512",
        "tfc_qsa_topk_part_tg512",
        "tfc_qsa_topk_merge_tg512",
        "q4b_qsa_topk_whole_batch",
        "q4b_qsa_topk_part_batch",
        "q4b_qsa_topk_merge_batch",
        "q4b_qsa_topk_whole_batch_tg512",
        "q4b_qsa_topk_part_batch_tg512",
        "q4b_qsa_topk_merge_batch_tg512",
        "qwen_ane_pack_dyn_i8",
        "fast_lmh_s2_row_inv_vhot_mma64_raw",
        "fast_lmh_s2_row_inv_vhot_mma64_tile",
    };
    for (const char* e : kExempt) {
        if (std::strcmp(fn_name, e) == 0) return true;
    }
    return false;
}

id<MTLComputePipelineState> build_pipeline_with_archive(
    id<MTLDevice> dev, id<MTLFunction> fn, const PipelineHints& hints,
    const std::shared_ptr<ArchiveEntryBase>& arch_state,
    const std::string& err_label,
    const std::string& fc_spec = {}) {
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    // Defect 6 (M1): label every pipeline with its kernel name and exempt only the listed
    // >16 KiB threadgroup-memory kernels from shader-validation TG instrumentation.
    std::string kname = err_label;
    if (fn.name != nil && fn.name.length > 0) {
        desc.label = fn.name;
        kname = ns_to_std(fn.name);
        if (is_shader_validation_enabled() && is_validation_exempt_name(kname.c_str())) {
            if (@available(macOS 15.0, *)) {
                desc.shaderValidation = MTLShaderValidationDisabled;
            }
        }
    }
    if (hints.tg_size_multiple_of_exec_width) {
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    }
    if (hints.max_total_threads_per_tg > 0u) {
        desc.maxTotalThreadsPerThreadgroup = static_cast<NSUInteger>(hints.max_total_threads_per_tg);
    }
    if (hints.immutable_buffer_mask != 0u) {
        for (uint32_t bi = 0; bi < 31u; ++bi) {
            if (hints.immutable_buffer_mask & (1u << bi)) {
                desc.buffers[bi].mutability = MTLMutabilityImmutable;
            }
        }
    }

    const bool checked_on = mi::checked_metal::is_enabled();
    const std::string fc_hash = fc_spec.empty() ? std::string("0") : sha256_hex16(fc_spec.data(), fc_spec.size(), "");

    if (arch_state && arch_state->archive != nil && !is_shader_validation_enabled() && !checked_on) {
        id<MTLBinaryArchive> arch = arch_state->archive;
        if (arch_state->has_entries.load(std::memory_order_acquire)) {
            std::shared_lock<std::shared_mutex> slk(arch_state->mtx);
            desc.binaryArchives = @[arch];
            NSError* miss_err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                              reflection:nil
                                                                                   error:&miss_err];
            if (pso) return pso;
        }
        {
            std::unique_lock<std::shared_mutex> alk(arch_state->mtx);
            desc.binaryArchives = nil;
            NSError* aerr = nil;
            if ([arch addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                arch_state->dirty = true;
                arch_state->has_entries.store(true, std::memory_order_release);
            }
        }
        {
            std::shared_lock<std::shared_mutex> slk(arch_state->mtx);
            desc.binaryArchives = @[arch];
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                                 options:MTLPipelineOptionNone
                                                                              reflection:nil
                                                                                   error:&err];
            if (!pso) {
                std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
                throw std::runtime_error("Pipeline creation failed (" + err_label + "): " + msg);
            }
            return pso;
        }
    }

    NSError* err = nil;
    MTLComputePipelineReflection* refl = nil;
    const MTLPipelineOption opts = checked_on
        ? (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)
        : MTLPipelineOptionNone;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:opts
                                                                      reflection:(checked_on ? &refl : nil)
                                                                           error:&err];
    if (!pso) {
        std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
        throw std::runtime_error("Pipeline creation failed (" + err_label + "): " + msg);
    }
    if (checked_on) {
        mi::checked_metal::register_pipeline(pso, kname, fc_hash, refl);
    }
    return pso;
}

struct GlobalArchiveEntry : public ArchiveEntryBase {
    id<MTLLibrary> lib = nil;
    std::string lib_id;
};

struct GlobalShaderCache {
    std::mutex mtx;
    // Keyed by (device_registry_id, domain_tag, lang_salt, math_salt, sha16)
    std::unordered_map<std::string, std::shared_ptr<GlobalArchiveEntry>> by_key;
    // Maps lib pointer -> archive entry so pipeline_cached(dev, tag, lib, name, hints) finds the exact archive in O(1)
    std::unordered_map<const void*, std::shared_ptr<GlobalArchiveEntry>> by_lib;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;

    static GlobalShaderCache& instance() {
        static GlobalShaderCache* g = new GlobalShaderCache();
        return *g;
    }

    void flush_all() {
        std::vector<std::shared_ptr<GlobalArchiveEntry>> snap;
        {
            std::lock_guard<std::mutex> lk(mtx);
            snap.reserve(by_key.size());
            for (const auto& kv : by_key) {
                if (kv.second) snap.push_back(kv.second);
            }
        }
        for (const auto& st : snap) {
            flush_archive_entry(*st);
        }
    }
};

} // namespace

struct MetalContext::BinaryArchiveState : public ArchiveEntryBase {};

MetalContext::MetalContext() {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
        throw std::runtime_error("No Metal GPU device available");
    }

    id<MTLDevice> dev = (id<MTLDevice>)device_;
    const bool apple7  = [dev supportsFamily:MTLGPUFamilyApple7];
    const bool apple8  = [dev supportsFamily:MTLGPUFamilyApple8];
    const bool apple9  = [dev supportsFamily:MTLGPUFamilyApple9];
    const bool apple10 = [dev supportsFamily:static_cast<MTLGPUFamily>(1010)]; // MTLGPUFamilyApple10
    if (!apple7) {
        std::string name = device_name();
        throw std::runtime_error(
            "Unsupported Metal GPU '" + name + "': mometal requires Apple Silicon (MTLGPUFamilyApple7 / M1 or newer) "
            "with Metal 3.0 simdgroup_matrix support.");
    }
    supports_apple9_  = apple9;
    supports_apple10_ = apple10;
    if (@available(macOS 26.0, *)) {
        supports_metal4_ = (apple9 || apple10);
    }
    std::string dname = device_name();
    gpu_slug_ = sanitize_slug(dname);
    os_build_ = query_os_build();
    estimate_chip_specs(dname, [dev registryID], apple10, apple9, apple8, apple7,
                        gpu_tier_, est_gpu_cores_, est_bw_gbs_);

    id<MTLCommandQueue> raw_q = [dev newCommandQueue];
    if (!raw_q) {
        throw std::runtime_error("Failed to create MTLCommandQueue");
    }

    // Queue-level MTLResidencySet (macOS 15+): allocations added to it stay resident.
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.label = @"mometal.queue_residency";
            rdesc.initialCapacity = 256;
            NSError* rerr = nil;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                [rset commit];
                [rset requestResidency];
                [raw_q addResidencySet:rset];
                residency_set_ = rset;
            }
        }
    }
    // Run startup GPU lane-layout probe on the raw queue before installing the checked dispatch logger
    // so cold vs cached lane probes never alter P-EXACT inference dispatch tapes.
    queue_ = raw_q;
    (void)run_lane_probe(/*force_fail=*/false, /*bypass_cache=*/false);
    if (mi::checked_metal::is_enabled()) {
        queue_ = mi::checked_metal::wrap_queue(raw_q);
    }
}

MetalContext::~MetalContext() {
    try {
        flush_pso_cache();
    } catch (...) {
        // A destructor must not throw.
    }
    @autoreleasepool {
        if (residency_set_) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
                if (queue_) {
                    [(id<MTLCommandQueue>)queue_ removeResidencySet:rset];
                }
                [rset removeAllAllocations];
                [rset commit];
                [rset endResidency];
            }
            residency_set_ = nil;
        }
        {
            std::lock_guard<std::mutex> lk(residency_mtx_);
            resident_alloc_sizes_.clear();
            resident_bytes_ = 0;
            residency_dirty_ = false;
        }
        archives_.clear();
        pipelines_.clear();
        libraries_.clear();
        queue_ = nil;
        device_ = nil;
    }
}

size_t MetalContext::resident_bytes() const {
    std::lock_guard<std::mutex> lk(residency_mtx_);
    return resident_bytes_;
}

size_t MetalContext::residency_cap_bytes() const {
    return MemoryGovernor::compute_budgets(recommended_max_working_set_size()).residency_cap_bytes;
}

void MetalContext::add_resident_allocations(const std::vector<id>& allocs, bool commit_now, bool required) {
    if (!residency_set_) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        struct Cand {
            __unsafe_unretained id<MTLAllocation> alloc;
            uintptr_t key;
            size_t bytes;
        };
        std::vector<Cand> cands;
        cands.reserve(allocs.size());
        for (id a : allocs) {
            if (a == nil) continue;
            id<MTLAllocation> al = (id<MTLAllocation>)a;
            cands.push_back(Cand{al, reinterpret_cast<uintptr_t>((__bridge void*)al),
                                 static_cast<size_t>([al allocatedSize])});
        }
        if (cands.empty()) {
            if (commit_now) {
                std::lock_guard<std::mutex> lk(residency_mtx_);
                if (residency_dirty_) {
                    [rset commit];
                    residency_dirty_ = false;
                }
            }
            return;
        }

        const size_t cap = residency_cap_bytes();
        size_t need_headroom = 0;
        if (!required && cap > 0u) {
            std::lock_guard<std::mutex> lk(residency_mtx_);
            size_t projected = resident_bytes_;
            for (const auto& c : cands) {
                if (resident_alloc_sizes_.find(c.key) == resident_alloc_sizes_.end()) {
                    projected += c.bytes;
                }
            }
            if (projected > cap) {
                need_headroom = projected - cap;
            }
        }
        if (need_headroom > 0u) {
            (void)MemoryGovernor::instance().ensure_headroom(need_headroom);
        }

        std::vector<__unsafe_unretained id<MTLAllocation>> to_add;
        to_add.reserve(cands.size());
        std::lock_guard<std::mutex> lk(residency_mtx_);
        for (const auto& c : cands) {
            if (resident_alloc_sizes_.find(c.key) != resident_alloc_sizes_.end()) continue;
            if (!required && cap > 0u && resident_bytes_ + c.bytes > cap) {
                if (!residency_cap_warned_) {
                    residency_cap_warned_ = true;
                    std::fprintf(stderr,
                                 "[mometal] Residency cap reached (%.1f / %.1f MiB); leaving remaining direct-bound weights unpinned\n",
                                 static_cast<double>(resident_bytes_) / (1024.0 * 1024.0),
                                 static_cast<double>(cap) / (1024.0 * 1024.0));
                }
                continue;
            }
            resident_alloc_sizes_.emplace(c.key, c.bytes);
            resident_bytes_ += c.bytes;
            to_add.push_back(c.alloc);
        }
        if (!to_add.empty()) {
            [rset addAllocations:to_add.data() count:to_add.size()];
            residency_dirty_ = true;
        }
        if (commit_now && residency_dirty_) {
            [rset commit];
            residency_dirty_ = false;
        }
    }
}

void MetalContext::remove_resident_allocations(const std::vector<id>& allocs, bool commit_now) {
    if (!residency_set_) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        std::vector<__unsafe_unretained id<MTLAllocation>> to_remove;
        to_remove.reserve(allocs.size());
        std::lock_guard<std::mutex> lk(residency_mtx_);
        for (id a : allocs) {
            if (a == nil) continue;
            id<MTLAllocation> al = (id<MTLAllocation>)a;
            const uintptr_t key = reinterpret_cast<uintptr_t>((__bridge void*)al);
            auto it = resident_alloc_sizes_.find(key);
            if (it == resident_alloc_sizes_.end()) continue;
            resident_bytes_ = (resident_bytes_ >= it->second) ? (resident_bytes_ - it->second) : 0u;
            resident_alloc_sizes_.erase(it);
            to_remove.push_back(al);
        }
        if (!to_remove.empty()) {
            [rset removeAllocations:to_remove.data() count:to_remove.size()];
            residency_dirty_ = true;
        }
        if (commit_now && residency_dirty_) {
            [rset commit];
            residency_dirty_ = false;
        }
    }
}

void MetalContext::flush_pso_cache() {
    std::vector<std::shared_ptr<BinaryArchiveState>> snapshot;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        snapshot.reserve(archives_.size());
        for (const auto& kv : archives_) {
            if (kv.second) snapshot.push_back(kv.second);
        }
    }
    for (const auto& st : snapshot) {
        flush_archive_entry(*st);
    }
    flush_global_pso_cache();
}

void MetalContext::flush_global_pso_cache() {
    GlobalShaderCache::instance().flush_all();
}

bool MetalContext::shader_validation_enabled() noexcept {
    return is_shader_validation_enabled();
}

bool MetalContext::is_validation_exempt_kernel(const char* fn_name) noexcept {
    return is_validation_exempt_name(fn_name);
}

static std::shared_ptr<GlobalArchiveEntry> attach_global_archive(
    id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& domain_tag,
    const char* lang_salt, const std::string& sha16) {
    auto st = std::make_shared<GlobalArchiveEntry>();
    st->lib = lib;
    st->lib_id = std::to_string(static_cast<uint64_t>([dev registryID])) + "|" +
                 (lang_salt ? lang_salt : "") + "|" + sha16 + "|" +
                 std::to_string(reinterpret_cast<uintptr_t>((__bridge const void*)lib));
    static const std::string os_build = query_os_build();
    populate_archive_entry(dev, *st, sanitize_slug(ns_to_std([dev name])), os_build, domain_tag, lang_salt, sha16);
    return st;
}

struct EmbeddedTreePair {
    std::string src_path;
    std::string lib_path;
};

static std::string extract_metallib_stem(const std::string& filename) {
    // Strip "_m30.metallib" / "_m31.metallib" / "_m40.metallib" / ".metallib" to get base stem (e.g. "tfc_head").
    std::string stem = filename;
    auto strip_suffix = [&](const char* suf) {
        const size_t slen = std::strlen(suf);
        if (stem.size() > slen && stem.compare(stem.size() - slen, slen, suf) == 0) {
            stem.resize(stem.size() - slen);
            return true;
        }
        return false;
    };
    if (!strip_suffix("_m30.metallib") && !strip_suffix("_m31.metallib") && !strip_suffix("_m40.metallib")) {
        strip_suffix(".metallib");
    }
    return stem;
}

static std::string find_shader_src_in_dir(const std::string& dir, const std::string& stem) {
    if (dir.empty() || stem.empty()) return "";
    std::error_code ec;
    const std::string p_tfc = dir + "/tfc/" + stem + ".metal";
    if (fs::is_regular_file(p_tfc, ec) && !ec) return p_tfc;
    const std::string p_root = dir + "/" + stem + ".metal";
    if (fs::is_regular_file(p_root, ec) && !ec) return p_root;
    return "";
}

static std::vector<EmbeddedTreePair> build_embedded_tree_pairs(const std::string& filename, const std::string& stem) {
    const std::string exe_d = executable_dir();
    std::string build_d;
#ifdef MOMETAL_METALLIB_DIR
    build_d = MOMETAL_METALLIB_DIR;
#endif
    std::string compile_shader_d;
#ifdef MOMETAL_SHADER_DIR
    compile_shader_d = MOMETAL_SHADER_DIR;
#endif
    const bool is_dev_build_exe = paths_refer_to_same_dir(exe_d, build_d);

    std::vector<EmbeddedTreePair> trees;
    auto push_pair = [&](const std::string& src_dir, const std::string& lib_dir) {
        const std::string sp = find_shader_src_in_dir(src_dir, stem);
        const std::string lp = lib_dir.empty() ? std::string() : (lib_dir + "/" + filename);
        if (sp.empty() && lp.empty()) return;
        for (const auto& existing : trees) {
            if (existing.src_path == sp && existing.lib_path == lp) return;
        }
        trees.push_back(EmbeddedTreePair{sp, lp});
    };

    if (auto ov = options::get_string(options::OptionId::ShaderOverrideDir)) {
        push_pair(*ov, *ov);
    }
    if (is_dev_build_exe) {
        push_pair(compile_shader_d, build_d);
        if (!exe_d.empty()) {
            push_pair(exe_d + "/shaders", exe_d + "/shaders");
            push_pair(exe_d, exe_d);
            push_pair(exe_d + "/../Resources/shaders", exe_d + "/../Resources/shaders");
            push_pair(exe_d + "/../share/mometal/shaders", exe_d + "/../share/mometal/shaders");
        }
    } else {
        if (!exe_d.empty()) {
            push_pair(exe_d + "/../Resources/shaders", exe_d + "/../Resources/shaders");
            push_pair(exe_d + "/../share/mometal/shaders", exe_d + "/../share/mometal/shaders");
            push_pair(exe_d + "/shaders", exe_d + "/shaders");
            push_pair(exe_d, exe_d);
        }
        push_pair("shaders", "build");
        push_pair("shaders", "shaders");
        push_pair(compile_shader_d, build_d.empty() ? compile_shader_d : build_d);
    }
    return trees;
}

id MetalContext::load_embedded_library(id dev_id, const std::string& filename) {
    id<MTLDevice> dev = (id<MTLDevice>)dev_id;
    if (!dev) return nil;

    const bool has_override = options::is_set(options::OptionId::ShaderOverrideDir);
    const bool want_m40 = (filename.find("_m40.") != std::string::npos);
    const bool want_m31 = (filename.find("_m31.") != std::string::npos);
    const bool want_ieee_safe = (filename.rfind("smc_twist", 0) == 0);
    const char* lang_salt = want_m40 ? "m40" : (want_m31 ? "m31" : "m30");
    const std::string stem = extract_metallib_stem(filename);
    const EmbeddedMetallib* emb = find_embedded_metallib(filename);

    auto compile_from_source = [&](const std::string& src_path) -> id {
        const std::string expanded = read_metal_source_with_includes(src_path, nullptr);
        if (want_m40) {
            if (@available(macOS 26.0, *)) {
                const bool ok_gpu = [dev supportsFamily:MTLGPUFamilyApple9] ||
                                    [dev supportsFamily:static_cast<MTLGPUFamily>(1010)];
                if (!ok_gpu) return nil;
                const std::string sha16 = sha256_hex16(expanded.data(), expanded.size(), "v2:kgen:m40:relaxed_fp32fast:");
                const std::string map_key = std::to_string(static_cast<uint64_t>([dev registryID])) + "|m40|" +
                                            filename + "|" + sha16;
                auto& gcache = GlobalShaderCache::instance();
                {
                    std::lock_guard<std::mutex> lk(gcache.mtx);
                    auto it = gcache.by_key.find(map_key);
                    if (it != gcache.by_key.end() && it->second && it->second->lib != nil) return it->second->lib;
                }
                id<MTLLibrary> lib = nil;
                @autoreleasepool {
                    NSString* ns_src = [[NSString alloc] initWithBytes:expanded.data()
                                                                length:expanded.size()
                                                              encoding:NSUTF8StringEncoding];
                    if (ns_src) {
                        MTLCompileOptions* opts = [MTLCompileOptions new];
                        opts.mathMode = MTLMathModeRelaxed;
                        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
#if defined(__MAC_26_0)
                        opts.languageVersion = MTLLanguageVersion4_0;
#else
                        opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) | 0u);
#endif
                        NSError* err = nil;
                        lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
                    }
                }
                if (!lib) return nil;
                auto st = attach_global_archive(dev, lib, "emb_" + filename, "m40", sha16);
                std::lock_guard<std::mutex> lk(gcache.mtx);
                auto [it, inserted] = gcache.by_key.emplace(map_key, st);
                if (!inserted && it->second && it->second->lib != nil) return it->second->lib;
                gcache.by_lib[(__bridge const void*)lib] = it->second;
                return it->second->lib;
            }
            return nil;
        }
        if (!want_ieee_safe) {
            return compile_source_cached(dev, "emb_" + filename, expanded, want_m31);
        }
        // IEEE FP32 safe/precise path for smc_twist.metal (<1e-6 CPU parity).
        const std::string sha16 = sha256_hex16(expanded.data(), expanded.size(), "v2:safe:m30:");
        const std::string map_key = std::to_string(static_cast<uint64_t>([dev registryID])) + "|safe|" +
                                    filename + "|" + sha16;
        auto& gcache = GlobalShaderCache::instance();
        {
            std::lock_guard<std::mutex> lk(gcache.mtx);
            auto it = gcache.by_key.find(map_key);
            if (it != gcache.by_key.end() && it->second && it->second->lib != nil) return it->second->lib;
        }
        id<MTLLibrary> lib = nil;
        @autoreleasepool {
            NSString* ns_src = [[NSString alloc] initWithBytes:expanded.data()
                                                        length:expanded.size()
                                                      encoding:NSUTF8StringEncoding];
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_0;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
            NSError* err = nil;
            lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        }
        if (!lib) return nil;
        auto st = attach_global_archive(dev, lib, "safe_" + filename, "m30", sha16);
        std::lock_guard<std::mutex> lk(gcache.mtx);
        auto [it, inserted] = gcache.by_key.emplace(map_key, st);
        if (!inserted && it->second && it->second->lib != nil) return it->second->lib;
        gcache.by_lib[(__bridge const void*)lib] = it->second;
        return it->second->lib;
    };

    // Dev override always compiles live .metal sources from the override directory when present.
    if (has_override) {
        if (auto ov = options::get_string(options::OptionId::ShaderOverrideDir)) {
            const std::string ov_src = find_shader_src_in_dir(*ov, stem);
            if (!ov_src.empty()) return compile_from_source(ov_src);
        }
    }

    // Companion precompiled .metallib / .metal paired per tree when not embedded in __DATA,__const.
    if (emb == nullptr) {
        const std::vector<EmbeddedTreePair> trees = build_embedded_tree_pairs(filename, stem);
        for (const auto& tree : trees) {
            std::error_code ec_s, ec_l;
            const bool has_src = !tree.src_path.empty() && fs::is_regular_file(tree.src_path, ec_s) && !ec_s;
            const bool has_lib = !tree.lib_path.empty() && fs::is_regular_file(tree.lib_path, ec_l) && !ec_l;
            if (!has_src && !has_lib) continue;

            if (has_lib) {
                bool comp_fresh = true;
                if (has_src) {
                    std::error_code ec_tl;
                    const auto lib_mtime = fs::last_write_time(tree.lib_path, ec_tl);
                    fs::file_time_type newest_src_mtime{};
                    try {
                        (void)read_metal_source_with_includes(tree.src_path, &newest_src_mtime);
                        if (ec_tl || lib_mtime < newest_src_mtime) comp_fresh = false;
                    } catch (...) {
                        comp_fresh = false;
                    }
                }
                if (comp_fresh) {
                    std::ifstream ifs(tree.lib_path, std::ios::binary);
                    std::string bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    if (!bytes.empty()) {
                        const std::string sha16 = sha256_hex16(bytes.data(), bytes.size(),
                                                               std::string("v2:comp:") + lang_salt + ":");
                        const std::string map_key = std::to_string(static_cast<uint64_t>([dev registryID])) + "|comp|" +
                                                    filename + "|" + sha16;
                        auto& gcache = GlobalShaderCache::instance();
                        {
                            std::lock_guard<std::mutex> lk(gcache.mtx);
                            auto it = gcache.by_key.find(map_key);
                            if (it != gcache.by_key.end() && it->second && it->second->lib != nil) {
                                return it->second->lib;
                            }
                        }
                        id<MTLLibrary> lib = nil;
                        @autoreleasepool {
                            NSString* ns_p = [[NSString alloc] initWithBytes:tree.lib_path.data()
                                                                      length:tree.lib_path.size()
                                                                    encoding:NSUTF8StringEncoding];
                            if (ns_p) {
                                NSError* err = nil;
                                lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:ns_p] error:&err];
                            }
                        }
                        if (lib != nil) {
                            auto st = attach_global_archive(dev, lib, "comp_" + filename, lang_salt, sha16);
                            std::lock_guard<std::mutex> lk(gcache.mtx);
                            auto [it, inserted] = gcache.by_key.emplace(map_key, st);
                            if (!inserted && it->second && it->second->lib != nil) {
                                return it->second->lib;
                            }
                            gcache.by_lib[(__bridge const void*)lib] = it->second;
                            return it->second->lib;
                        }
                    }
                }
            }
            if (has_src) {
                id compiled = compile_from_source(tree.src_path);
                if (compiled != nil) return compiled;
            }
        }
        return nil;
    }

    const std::string sha16 = sha256_hex16(emb->data, emb->size, std::string("v2:emb:") + lang_salt + ":");
    const std::string map_key = std::to_string(static_cast<uint64_t>([dev registryID])) + "|emb|" +
                                filename + "|" + sha16;
    auto& gcache = GlobalShaderCache::instance();
    {
        std::lock_guard<std::mutex> lk(gcache.mtx);
        auto it = gcache.by_key.find(map_key);
        if (it != gcache.by_key.end() && it->second && it->second->lib != nil) {
            return it->second->lib;
        }
    }

    id<MTLLibrary> lib = nil;
    @autoreleasepool {
        dispatch_data_t ddata = dispatch_data_create(
            emb->data, emb->size, DISPATCH_TARGET_QUEUE_DEFAULT, ^{});
        if (ddata) {
            NSError* err = nil;
            lib = [dev newLibraryWithData:ddata error:&err];
        }
    }
    if (!lib) return nil;

    auto st = attach_global_archive(dev, lib, "emb_" + filename, lang_salt, sha16);
    std::lock_guard<std::mutex> lk(gcache.mtx);
    auto [it, inserted] = gcache.by_key.emplace(map_key, st);
    if (!inserted && it->second && it->second->lib != nil) {
        return it->second->lib;
    }
    gcache.by_lib[(__bridge const void*)lib] = it->second;
    return it->second->lib;
}

id MetalContext::compile_source_cached(id dev_id, const std::string& domain_tag, const std::string& source,
                                       bool allow_metal31_on_apple9) {
    id<MTLDevice> dev = (id<MTLDevice>)dev_id;
    if (dev == nil) throw std::invalid_argument("compile_source_cached: null MTLDevice");

    const char* math_salt = "relaxed_fp32fast";
    bool use_m31 = false;
    if (allow_metal31_on_apple9) {
        if (@available(macOS 14.0, *)) {
            if ([dev supportsFamily:MTLGPUFamilyApple9]) use_m31 = true;
        }
    }
    const char* lang_salt = use_m31 ? "m31" : "m30";
    const std::string sha16 = sha256_hex16(source.data(), source.size(),
                                           std::string("v2:kgen:") + lang_salt + ":" + math_salt + ":");
    const std::string map_key = std::to_string(static_cast<uint64_t>([dev registryID])) + "|" +
                                domain_tag + "|" + lang_salt + "|" + math_salt + "|" + sha16;

    auto& gcache = GlobalShaderCache::instance();
    {
        std::lock_guard<std::mutex> lk(gcache.mtx);
        auto it = gcache.by_key.find(map_key);
        if (it != gcache.by_key.end() && it->second && it->second->lib != nil) {
            return it->second->lib;
        }
    }

    id<MTLLibrary> lib = nil;
    @autoreleasepool {
        NSString* ns_src = [[NSString alloc] initWithBytes:source.data()
                                                    length:source.size()
                                                  encoding:NSUTF8StringEncoding];
        if (!ns_src) {
            throw std::runtime_error("Metal shader source is not valid UTF-8 (" + domain_tag + ")");
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeRelaxed;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        opts.languageVersion = use_m31 ? MTLLanguageVersion3_1 : MTLLanguageVersion3_0;
        NSError* err = nil;
        lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        if (lib == nil) {
            std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
            throw std::runtime_error("Metal shader compile failed (" + domain_tag + "): " + msg);
        }
    }

    auto st = attach_global_archive(dev, lib, domain_tag, lang_salt, sha16);
    std::lock_guard<std::mutex> lk(gcache.mtx);
    auto [it, inserted] = gcache.by_key.emplace(map_key, st);
    if (!inserted && it->second && it->second->lib != nil) {
        return it->second->lib;
    }
    gcache.by_lib[(__bridge const void*)lib] = it->second;
    return it->second->lib;
}

id MetalContext::pipeline_cached(id dev_id, const std::string& domain_tag, id lib_id, const std::string& func_name,
                                 PipelineHints hints) {
    return pipeline_fc_cached(dev_id, domain_tag, lib_id, func_name, {}, {}, hints);
}

id MetalContext::pipeline_fc_cached(id dev_id, const std::string& domain_tag, id lib_id, const std::string& func_name,
                                    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
                                    const std::vector<std::pair<uint32_t, bool>>& bool_consts,
                                    PipelineHints hints) {
    id<MTLDevice> dev = (id<MTLDevice>)dev_id;
    id<MTLLibrary> lib = (id<MTLLibrary>)lib_id;
    if (dev == nil || lib == nil) throw std::invalid_argument("pipeline_fc_cached: null device or library");

    std::vector<std::pair<uint32_t, uint32_t>> canon_u32;
    canon_u32.reserve(u32_consts.size());
    for (const auto& kv : u32_consts) {
        auto it = std::find_if(canon_u32.begin(), canon_u32.end(),
                               [&](const auto& e) { return e.first == kv.first; });
        if (it != canon_u32.end()) it->second = kv.second;
        else canon_u32.push_back(kv);
    }
    std::sort(canon_u32.begin(), canon_u32.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::pair<uint32_t, bool>> canon_bool;
    canon_bool.reserve(bool_consts.size());
    for (const auto& kv : bool_consts) {
        auto it = std::find_if(canon_bool.begin(), canon_bool.end(),
                               [&](const auto& e) { return e.first == kv.first; });
        if (it != canon_bool.end()) it->second = kv.second;
        else canon_bool.push_back(kv);
    }
    std::sort(canon_bool.begin(), canon_bool.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::string fc_suffix;
    for (const auto& [idx, val] : canon_u32) {
        fc_suffix += "|u" + std::to_string(idx) + "=" + std::to_string(val);
    }
    for (const auto& [idx, val] : canon_bool) {
        fc_suffix += "|b" + std::to_string(idx) + "=" + (val ? "1" : "0");
    }

    auto& gcache = GlobalShaderCache::instance();
    std::shared_ptr<GlobalArchiveEntry> arch_state;
    std::string pso_key;
    {
        std::lock_guard<std::mutex> lk(gcache.mtx);
        auto ait = gcache.by_lib.find((__bridge const void*)lib);
        if (ait != gcache.by_lib.end() && ait->second && ait->second->lib == lib) {
            arch_state = ait->second;
            pso_key = arch_state->lib_id + "::" + domain_tag + "::" + func_name + fc_suffix + format_hints_key(hints);
            auto pit = gcache.psos.find(pso_key);
            if (pit != gcache.psos.end() && pit->second != nil) return pit->second;
        }
    }

    id<MTLComputePipelineState> pso = nil;
    @autoreleasepool {
        const std::string err_label = domain_tag + "::" + func_name;
        id<MTLFunction> fn = specialize_mtl_function(lib, func_name, canon_u32, canon_bool, err_label);
        pso = build_pipeline_with_archive(dev, fn, hints, arch_state, err_label, fc_suffix);
    }

    if (!pso_key.empty()) {
        std::lock_guard<std::mutex> lk(gcache.mtx);
        return gcache.psos.emplace(pso_key, pso).first->second;
    }
    return pso;
}

id MetalContext::new_command_buffer(bool retained_references) const {
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)queue_;
    if (!q) {
        throw std::runtime_error("MetalCommandQueue is null");
    }
    id<MTLCommandBuffer> cb = retained_references
        ? [q commandBuffer]
        : [q commandBufferWithUnretainedReferences];
    if (!cb) {
        throw std::runtime_error("Failed to allocate MTLCommandBuffer (queue exhausted or GPU device reset)");
    }
    return cb;
}

void MetalContext::check_command_buffer(id cb_id, const char* label) {
    const std::string tag = (label && *label) ? std::string(label) : std::string("GPU command buffer");
    if (!cb_id) {
        throw std::runtime_error("Metal " + tag + " failed: command buffer is nil");
    }
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)cb_id;
    NSError* err = cb.error;
    MTLCommandBufferStatus st = cb.status;
    if (err != nil || st != MTLCommandBufferStatusCompleted) {
        std::string msg = "Metal " + tag + " failed (status=" + std::to_string(static_cast<long>(st));
        if (err != nil) {
            msg += ", code=" + std::to_string(static_cast<long>(err.code)) +
                   " [" + mtl_cb_error_code_name(err.code) + "]";
            std::string desc = ns_to_std([err localizedDescription]);
            if (!desc.empty()) msg += ": " + desc;
        }
        msg += ")";
        throw std::runtime_error(msg);
    }
}

std::string MetalContext::device_name() const {
    return ns_to_std([(id<MTLDevice>)device_ name]);
}

uint64_t MetalContext::recommended_max_working_set_size() const {
    return [(id<MTLDevice>)device_ recommendedMaxWorkingSetSize];
}

namespace {

struct ShaderTreePair {
    std::string src_path;
    std::string lib_path;
    bool is_override = false;
};

std::vector<ShaderTreePair> build_shader_tree_pairs(const std::string& path, const std::string& lib_name) {
    // Returns an ordered list of (source .metal, precompiled .metallib) pairs, each from one tree, so a
    // .metallib from one tree (e.g. installed share/mometal/shaders) is never checked against a .metal
    // from another (e.g. the compile-time MOMETAL_SHADER_DIR checkout).
    const std::string exe_d = executable_dir();
    const std::string base_name = fs::path(path).filename().string();

    std::string build_d;
#ifdef MOMETAL_METALLIB_DIR
    build_d = MOMETAL_METALLIB_DIR;
#endif
    std::string compile_shader_d;
#ifdef MOMETAL_SHADER_DIR
    compile_shader_d = MOMETAL_SHADER_DIR;
#endif

    const bool is_dev_build_exe = paths_refer_to_same_dir(exe_d, build_d);
    const bool is_default_shader_path =
        !compile_shader_d.empty() && !base_name.empty() &&
        paths_refer_to_same_dir(fs::path(path).parent_path().string(), compile_shader_d);

    std::vector<ShaderTreePair> trees;
    auto push_pair = [&](const std::string& s, const std::string& l, bool is_ov = false) {
        if (s.empty() && l.empty()) return;
        for (const auto& existing : trees) {
            if (existing.src_path == s && existing.lib_path == l) return;
        }
        trees.push_back(ShaderTreePair{s, l, is_ov});
    };

    if (auto ov = options::get_string(options::OptionId::ShaderOverrideDir)) {
        if (!base_name.empty()) {
            push_pair(*ov + "/" + base_name, *ov + "/" + lib_name, /*is_ov=*/true);
        }
    }

    if (!is_default_shader_path) {
        // A shader path outside MOMETAL_SHADER_DIR: try its own directory first.
        std::string custom_dir = fs::path(path).parent_path().string();
        push_pair(path, custom_dir.empty() ? lib_name : (custom_dir + "/" + lib_name));
    }

    if (is_dev_build_exe) {
        // Running from the CMake build directory: pair MOMETAL_SHADER_DIR with MOMETAL_METALLIB_DIR first.
        push_pair(path, build_d.empty() ? "" : (build_d + "/" + lib_name));
        if (!exe_d.empty() && !base_name.empty()) {
            push_pair(exe_d + "/shaders/" + base_name, exe_d + "/shaders/" + lib_name);
            push_pair(exe_d + "/" + base_name, exe_d + "/" + lib_name);
            push_pair(exe_d + "/../share/mometal/shaders/" + base_name,
                      exe_d + "/../share/mometal/shaders/" + lib_name);
        }
    } else {
        // Installed or relocated binary: try executable-relative trees before the compile-time build directories.
        if (!exe_d.empty() && !base_name.empty()) {
            push_pair(exe_d + "/../share/mometal/shaders/" + base_name,
                      exe_d + "/../share/mometal/shaders/" + lib_name);
            push_pair(exe_d + "/shaders/" + base_name, exe_d + "/shaders/" + lib_name);
            push_pair(exe_d + "/" + base_name, exe_d + "/" + lib_name);
        }
        // The build and source tree come last, for when no executable-relative shader tree exists.
        push_pair(path, build_d.empty() ? "" : (build_d + "/" + lib_name));
    }
    return trees;
}

} // namespace

void MetalContext::load_shader_file(const std::string& tag, const std::string& path) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (libraries_.count(tag)) return;
    }

    id<MTLDevice> dev = (id<MTLDevice>)device_;
    bool use_m31 = false;
    if (tag == "vision" && supports_apple9_) {
        if (@available(macOS 14.0, *)) {
            use_m31 = true;
        }
    }

    const std::string lib_name = tag + (use_m31 ? "_m31.metallib" : "_m30.metallib");
    const std::vector<ShaderTreePair> trees = build_shader_tree_pairs(path, lib_name);

    id<MTLLibrary> lib = nil;
    std::string last_lib_err;
    std::string shader_sha16;
    bool found_any_tree = false;
    std::string fallback_src_path;

    auto compile_source = [&](const std::string& src_path, const std::string& src) {
        @autoreleasepool {
            NSString* ns_src = [[NSString alloc] initWithBytes:src.data()
                                                        length:src.size()
                                                      encoding:NSUTF8StringEncoding];
            if (!ns_src) {
                throw std::runtime_error("Metal shader source is not valid UTF-8: " + src_path);
            }
            MTLCompileOptions* opts = [MTLCompileOptions new];
            const char* math_salt = "fast";
            if (@available(macOS 15.0, *)) {
                // Relaxed mode honors infinity, NaN and isfinite() and still allows FMA and fast fp32 math.
                opts.mathMode = MTLMathModeRelaxed;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
                math_salt = "relaxed_fp32fast";
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
            }
            // Metal 3.0 for every library except vision, which uses Metal 3.1 (simdgroup_bfloat8x8) on Apple9+.
            const char* lang_salt = "m30";
            if (use_m31) {
                if (@available(macOS 14.0, *)) {
                    opts.languageVersion = MTLLanguageVersion3_1;
                    lang_salt = "m31";
                } else {
                    opts.languageVersion = MTLLanguageVersion3_0;
                }
            } else {
                opts.languageVersion = MTLLanguageVersion3_0;
            }

            NSError* err = nil;
            lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
            if (!lib) {
                std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
                throw std::runtime_error("Metal shader compile failed (" + src_path + "): " + msg);
            }
            shader_sha16 = sha256_hex16(src.data(), src.size(),
                                        std::string("v1:src:") + lang_salt + ":" + math_salt + ":");
        }
    };

    for (const auto& tree : trees) {
        std::error_code ec_s, ec_l;
        const bool has_src = !tree.src_path.empty() && fs::is_regular_file(tree.src_path, ec_s) && !ec_s;
        const bool has_lib = !tree.lib_path.empty() && fs::is_regular_file(tree.lib_path, ec_l) && !ec_l;
        if (!has_src && !has_lib) continue;
        found_any_tree = true;

        std::string expanded_src;
        fs::file_time_type newest_src_mtime{};
        bool have_expanded = false;
        if (has_src && (has_lib || tree.is_override)) {
            expanded_src = read_metal_source_with_includes(tree.src_path, &newest_src_mtime);
            have_expanded = true;
        }

        // Load the precompiled .metallib of this tree if it is present and not older than its sources.
        bool lib_stale_against_src = false;
        if (has_lib) {
            bool lib_fresh = true;
            if (has_src) {
                std::error_code ec_tl;
                auto lib_mtime = fs::last_write_time(tree.lib_path, ec_tl);
                // Skip the .metallib if its timestamp is unreadable or older than the .metal or any included header.
                if (ec_tl || !have_expanded || lib_mtime < newest_src_mtime) {
                    lib_fresh = false;
                    lib_stale_against_src = true;
                }
            }
            if (lib_fresh) {
                @autoreleasepool {
                    NSString* ns_cand = [[NSString alloc] initWithBytes:tree.lib_path.data()
                                                                 length:tree.lib_path.size()
                                                               encoding:NSUTF8StringEncoding];
                    if (ns_cand) {
                        NSURL* url = [NSURL fileURLWithPath:ns_cand];
                        NSError* lerr = nil;
                        lib = [dev newLibraryWithURL:url error:&lerr];
                        if (!lib) {
                            std::string emsg = lerr ? ns_to_std([lerr localizedDescription]) : "unknown error";
                            last_lib_err = tree.lib_path + ": " + emsg;
                            std::fprintf(stderr, "[metal] Warning: failed to load precompiled %s (%s)%s\n",
                                         tree.lib_path.c_str(), emsg.c_str(),
                                         has_src ? "; falling back to source compile" : "");
                        } else {
                            try {
                                std::string lib_bytes = read_file_to_string(tree.lib_path);
                                shader_sha16 = sha256_hex16(lib_bytes.data(), lib_bytes.size(),
                                                            use_m31 ? "v1:lib:m31:" : "v1:lib:m30:");
                            } catch (...) {
                                shader_sha16.clear();
                            }
                        }
                    }
                }
            }
        }

        if (!lib && has_src) {
            // Only compile from source immediately for an explicit MOMETAL_SHADER_OVERRIDE_DIR tree
            // or a paired dev tree whose .metal source is newer than its on-disk .metallib.
            // Source-only trees (has_src && !has_lib) defer until after embedded .metallib lookup.
            if (tree.is_override || lib_stale_against_src) {
                compile_source(tree.src_path, expanded_src);
            } else if (fallback_src_path.empty()) {
                fallback_src_path = tree.src_path;
            }
        }

        if (lib) break;
    }

    if (!lib) {
        // Zero-copy load from embedded __DATA,__const .metallib blob before falling back to source-only JIT.
        if (const EmbeddedMetallib* emb = find_embedded_metallib(lib_name)) {
            @autoreleasepool {
                dispatch_data_t ddata = dispatch_data_create(
                    emb->data, emb->size, DISPATCH_TARGET_QUEUE_DEFAULT, ^{});
                if (ddata) {
                    NSError* lerr = nil;
                    lib = [dev newLibraryWithData:ddata error:&lerr];
                    if (lib) {
                        shader_sha16 = sha256_hex16(emb->data, emb->size,
                                                    use_m31 ? "v1:emb:m31:" : "v1:emb:m30:");
                    } else if (lerr) {
                        last_lib_err = "embedded:" + lib_name + ": " + ns_to_std([lerr localizedDescription]);
                    }
                }
            }
        }
    }

    if (!lib && !fallback_src_path.empty()) {
        const std::string expanded_src = read_metal_source_with_includes(fallback_src_path, nullptr);
        compile_source(fallback_src_path, expanded_src);
    }

    if (!lib) {
        if (!last_lib_err.empty()) {
            throw std::runtime_error("Failed to load Metal shader '" + tag + "' (" + last_lib_err + ")");
        }
        throw std::runtime_error(found_any_tree
            ? ("Failed to load Metal shader '" + tag + "' from '" + path + "'")
            : ("Metal shader not found (tried '" + path + "', executable-relative paths, and embedded metallibs)"));
    }

    // Open or create the on-disk MTLBinaryArchive keyed by (GPU, macOS build, tag, language version, shader SHA-256).
    auto st = std::make_shared<BinaryArchiveState>();
    std::shared_ptr<BinaryArchiveState> arch_state;
    if (populate_archive_entry(dev, *st, gpu_slug_, os_build_, tag, use_m31 ? "m31" : "m30", shader_sha16)) {
        arch_state = std::move(st);
    }

    std::lock_guard<std::mutex> lk(mtx_);
    libraries_.emplace(tag, lib);
    if (arch_state) {
        archives_.emplace(tag, std::move(arch_state));
    }
}

bool MetalContext::load_library_metal4(const std::string& tag, const std::string& path) {
    if (!supports_metal4_) return false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (libraries_.count(tag)) return true;
    }

    if (@available(macOS 26.0, *)) {
        try {
            id<MTLDevice> dev = (id<MTLDevice>)device_;
            const std::string lib_name = tag + "_m40.metallib";
            const std::vector<ShaderTreePair> trees = build_shader_tree_pairs(path, lib_name);

            id<MTLLibrary> lib = nil;
            std::string last_err;
            std::string shader_sha16;
            std::vector<std::string> fallback_src_paths;

            auto compile_m4_source = [&](const std::string& src_path, const std::string& src) {
                @autoreleasepool {
                    NSString* ns_src = [[NSString alloc] initWithBytes:src.data()
                                                                length:src.size()
                                                              encoding:NSUTF8StringEncoding];
                    if (!ns_src) {
                        last_err = "shader source is not valid UTF-8 (" + src_path + ")";
                        return;
                    }
                    MTLCompileOptions* opts = [MTLCompileOptions new];
                    opts.mathMode = MTLMathModeRelaxed;
                    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
#if defined(__MAC_26_0)
                    opts.languageVersion = MTLLanguageVersion4_0;
#else
                    opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) | 0u);
#endif
                    NSError* err = nil;
                    lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
                    if (!lib) {
                        last_err = err ? ns_to_std([err localizedDescription]) : "unknown Metal 4.0 compile error";
                    } else {
                        shader_sha16 = sha256_hex16(src.data(), src.size(), "v1:src:m40:relaxed_fp32fast:");
                    }
                }
            };

            for (const auto& tree : trees) {
                std::error_code ec_s, ec_l;
                const bool has_src = !tree.src_path.empty() && fs::is_regular_file(tree.src_path, ec_s) && !ec_s;
                const bool has_lib = !tree.lib_path.empty() && fs::is_regular_file(tree.lib_path, ec_l) && !ec_l;
                if (!has_src && !has_lib) continue;

                std::string expanded_src;
                fs::file_time_type newest_src_mtime{};
                if (has_src && (has_lib || tree.is_override)) {
                    expanded_src = read_metal_source_with_includes(tree.src_path, &newest_src_mtime);
                }

                bool lib_stale_against_src = false;
                if (has_lib) {
                    bool lib_fresh = true;
                    if (has_src) {
                        std::error_code ec_tl;
                        auto lib_mtime = fs::last_write_time(tree.lib_path, ec_tl);
                        if (ec_tl || lib_mtime < newest_src_mtime) {
                            lib_fresh = false;
                            lib_stale_against_src = true;
                        }
                    }
                    if (lib_fresh) {
                        @autoreleasepool {
                            NSString* ns_cand = [[NSString alloc] initWithBytes:tree.lib_path.data()
                                                                         length:tree.lib_path.size()
                                                                       encoding:NSUTF8StringEncoding];
                            if (ns_cand) {
                                NSURL* url = [NSURL fileURLWithPath:ns_cand];
                                NSError* lerr = nil;
                                lib = [dev newLibraryWithURL:url error:&lerr];
                                if (!lib) {
                                    last_err = lerr ? ns_to_std([lerr localizedDescription]) : "unknown .metallib load error";
                                } else {
                                    try {
                                        std::string lib_bytes = read_file_to_string(tree.lib_path);
                                        shader_sha16 = sha256_hex16(lib_bytes.data(), lib_bytes.size(), "v1:lib:m40:");
                                    } catch (...) {
                                        shader_sha16.clear();
                                    }
                                }
                            }
                        }
                    }
                }

                if (!lib && has_src) {
                    if (tree.is_override || lib_stale_against_src) {
                        compile_m4_source(tree.src_path, expanded_src);
                    } else {
                        fallback_src_paths.push_back(tree.src_path);
                    }
                }

                if (lib) break;
            }

            // Load embedded .incbin Metal 4.0 metallib BEFORE falling back to source-only JIT.
            if (!lib) {
                if (const EmbeddedMetallib* emb = find_embedded_metallib(lib_name)) {
                    @autoreleasepool {
                        dispatch_data_t ddata = dispatch_data_create(
                            emb->data, emb->size, DISPATCH_TARGET_QUEUE_DEFAULT, ^{});
                        if (ddata) {
                            NSError* lerr = nil;
                            lib = [dev newLibraryWithData:ddata error:&lerr];
                            if (lib) {
                                shader_sha16 = sha256_hex16(emb->data, emb->size, "v1:emb:m40:");
                            } else if (lerr) {
                                last_err = ns_to_std([lerr localizedDescription]);
                            }
                        }
                    }
                }
            }

            if (!lib) {
                for (const auto& src_path : fallback_src_paths) {
                    const std::string expanded_src = read_metal_source_with_includes(src_path, nullptr);
                    compile_m4_source(src_path, expanded_src);
                    if (lib) break;
                }
            }

            if (!lib) {
                if (last_err.empty()) {
                    last_err = "shader not found ('" + path + "')";
                }
                std::fprintf(stderr, "[metal4] Failed to load '%s' (%s); falling back to Metal 3.0\n",
                             tag.c_str(), last_err.c_str());
                return false;
            }

            // Open or create the on-disk MTLBinaryArchive keyed by (GPU, macOS build, tag, shader SHA-256).
            auto st = std::make_shared<BinaryArchiveState>();
            std::shared_ptr<BinaryArchiveState> arch_state;
            if (populate_archive_entry(dev, *st, gpu_slug_, os_build_, tag, "m40", shader_sha16)) {
                arch_state = std::move(st);
            }

            std::lock_guard<std::mutex> lk(mtx_);
            libraries_.emplace(tag, lib);
            if (arch_state) {
                archives_.emplace(tag, std::move(arch_state));
            }
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[metal4] Failed to load '%s' (%s); falling back to Metal 3.0\n",
                         tag.c_str(), e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr, "[metal4] Failed to load '%s' (unknown error); falling back to Metal 3.0\n",
                         tag.c_str());
            return false;
        }
    }
    return false;
}

id MetalContext::create_pipeline_from_function(const std::string& tag, const std::string& key,
                                               id fn_id, const PipelineHints& hints) {
    std::shared_ptr<BinaryArchiveState> arch_state;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto ait = archives_.find(tag);
        if (ait != archives_.end()) arch_state = ait->second;
    }
    const size_t hash_pos = key.find('#');
    const std::string fc_spec = (hash_pos != std::string::npos) ? key.substr(hash_pos + 1) : std::string{};
    return build_pipeline_with_archive((id<MTLDevice>)device_, (id<MTLFunction>)fn_id, hints, arch_state, key, fc_spec);
}

id MetalContext::pipeline(const std::string& tag, const std::string& func_name, PipelineHints hints) {
    std::string key = tag + "::" + func_name + format_hints_key(hints);
    id<MTLLibrary> lib = nil;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = pipelines_.find(key);
        if (it != pipelines_.end()) return it->second;
        auto lit = libraries_.find(tag);
        if (lit == libraries_.end()) {
            throw std::runtime_error("Shader library not loaded: " + tag);
        }
        lib = lit->second;
    }

    id<MTLComputePipelineState> pso = nil;
    @autoreleasepool {
        id<MTLFunction> fn = specialize_mtl_function(lib, func_name, {}, {}, key);
        pso = (id<MTLComputePipelineState>)create_pipeline_from_function(tag, key, fn, hints);
    }

    std::lock_guard<std::mutex> lk(mtx_);
    return pipelines_.emplace(key, pso).first->second;
}

id MetalContext::pipeline_u32_constants(const std::string& tag, const std::string& func_name,
                                        const std::string& /*cache_key*/,
                                        const std::vector<std::pair<uint32_t, uint32_t>>& consts,
                                        const std::vector<std::pair<uint32_t, bool>>& bool_consts,
                                        PipelineHints hints) {
    // The cache key is derived from (consts, bool_consts, hints), not from the caller's cache_key, so callers
    // cannot collide. A repeated index keeps its last value, as setConstantValue:atIndex: does.
    std::vector<std::pair<uint32_t, uint32_t>> canon_u32;
    canon_u32.reserve(consts.size());
    for (const auto& kv : consts) {
        auto it = std::find_if(canon_u32.begin(), canon_u32.end(),
                               [&](const auto& e) { return e.first == kv.first; });
        if (it != canon_u32.end()) it->second = kv.second;
        else canon_u32.push_back(kv);
    }
    std::sort(canon_u32.begin(), canon_u32.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::pair<uint32_t, bool>> canon_bool;
    canon_bool.reserve(bool_consts.size());
    for (const auto& kv : bool_consts) {
        auto it = std::find_if(canon_bool.begin(), canon_bool.end(),
                               [&](const auto& e) { return e.first == kv.first; });
        if (it != canon_bool.end()) it->second = kv.second;
        else canon_bool.push_back(kv);
    }
    std::sort(canon_bool.begin(), canon_bool.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::string key = tag + "::" + func_name + "#";
    for (const auto& kv : canon_u32) {
        key += "u" + std::to_string(kv.first) + "=" + std::to_string(kv.second) + ";";
    }
    for (const auto& kv : canon_bool) {
        key += "b" + std::to_string(kv.first) + "=" + (kv.second ? "1;" : "0;");
    }
    key += format_hints_key(hints);

    id<MTLLibrary> lib = nil;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = pipelines_.find(key);
        if (it != pipelines_.end()) return it->second;
        auto lit = libraries_.find(tag);
        if (lit == libraries_.end()) {
            throw std::runtime_error("Shader library not loaded: " + tag);
        }
        lib = lit->second;
    }

    id<MTLComputePipelineState> pso = nil;
    @autoreleasepool {
        id<MTLFunction> fn = specialize_mtl_function(lib, func_name, canon_u32, canon_bool, key);
        pso = (id<MTLComputePipelineState>)create_pipeline_from_function(tag, key, fn, hints);
    }

    std::lock_guard<std::mutex> lk(mtx_);
    return pipelines_.emplace(key, pso).first->second;
}

std::string MetalContext::embedded_linear_shader_hash() {
    static const std::string kHash = []() {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        static constexpr char kTag[] = "mometal:lane_linear_v1:apple_sg8x8_v1:";
        CC_SHA256_Update(&ctx, kTag, static_cast<CC_LONG>(sizeof(kTag) - 1u));
        // Hash the exact repack lane mapping LUT (fm[32], fn[32]) so any change invalidates caches.
        uint8_t lut[64];
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t qid = lane >> 2u;
            lut[lane]       = static_cast<uint8_t>((qid & 4u) + ((lane >> 1u) & 3u));
            lut[32u + lane] = static_cast<uint8_t>((qid & 2u) * 2u + (lane & 1u) * 2u);
        }
        CC_SHA256_Update(&ctx, lut, static_cast<CC_LONG>(sizeof(lut)));
        if (const EmbeddedMetallib* emb = find_embedded_metallib("tfc_linear_m30.metallib")) {
            CC_SHA256_Update(&ctx, emb->data, static_cast<CC_LONG>(emb->size));
        }
        if (const EmbeddedMetallib* emb_h = find_embedded_metallib("tfc_head_m30.metallib")) {
            CC_SHA256_Update(&ctx, emb_h->data, static_cast<CC_LONG>(emb_h->size));
        }
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(digest, &ctx);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string hex;
        hex.reserve(16);
        for (int i = 0; i < 8; ++i) {
            hex.push_back(kHex[(digest[i] >> 4) & 0xFu]);
            hex.push_back(kHex[digest[i] & 0xFu]);
        }
        return hex;
    }();
    return kHash;
}

LaneProbeResult MetalContext::run_lane_probe(bool force_fail, bool bypass_cache) {
    LaneProbeResult res{};
    res.probed = true;
    res.shader_hash = embedded_linear_shader_hash();

    if (force_fail) {
        res.passed = false;
        res.forced_fail = true;
        res.from_cache = false;
        res.layout_free_fallback = true;
        res.mismatches = 0u;
        res.layout_id = "layout_free";
        res.detail = "forced-fail mode: register-direct lane layout disabled; using layout-free tier";
        lane_probe_ = res;
        return lane_probe_;
    }

    const std::string cache_dir = resolve_pso_cache_dir();
    const std::string cache_path = cache_dir.empty()
        ? std::string()
        : (cache_dir + "/lane_probe_" + gpu_slug_ + "_" + os_build_ + "_" + res.shader_hash + ".txt");

    if (!bypass_cache && !cache_path.empty()) {
        std::error_code ec;
        if (fs::is_regular_file(cache_path, ec) && !ec) {
            try {
                const std::string txt = read_file_to_string(cache_path);
                if (txt.find("layout_id=apple_sg8x8_v1\n") != std::string::npos &&
                    txt.find("shader_hash=" + res.shader_hash + "\n") != std::string::npos &&
                    txt.find("passed=1\n") != std::string::npos &&
                    txt.find("mismatches=0\n") != std::string::npos) {
                    res.passed = true;
                    res.from_cache = true;
                    res.layout_free_fallback = false;
                    res.mismatches = 0u;
                    res.layout_id = "apple_sg8x8_v1";
                    res.detail = "cached verified lane layout (apple_sg8x8_v1)";
                    lane_probe_ = res;
                    return lane_probe_;
                }
            } catch (...) {
                // Fall through and run live GPU probe.
            }
        }
    }

    static constexpr const char* kLaneProbeMsl = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void mometal_lane_probe_sg8x8(
    const device float* in_f32 [[buffer(0)]],
    const device half*  in_f16 [[buffer(1)]],
    const device half*  a_f16  [[buffer(2)]],
    const device half*  b_f16  [[buffer(3)]],
    device float*       out_f32 [[buffer(4)]],
    device float*       out_f16 [[buffer(5)]],
    device float*       out_mma [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    simdgroup_float8x8 mf;
    simdgroup_load(mf, in_f32, 8);
    out_f32[lane * 2u + 0u] = mf.thread_elements()[0];
    out_f32[lane * 2u + 1u] = mf.thread_elements()[1];

    simdgroup_half8x8 mh;
    simdgroup_load(mh, in_f16, 8);
    out_f16[lane * 2u + 0u] = float(mh.thread_elements()[0]);
    out_f16[lane * 2u + 1u] = float(mh.thread_elements()[1]);

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    simdgroup_half8x8 A;
    A.thread_elements()[0] = a_f16[fm * 8u + fn];
    A.thread_elements()[1] = a_f16[fm * 8u + fn + 1u];

    simdgroup_half8x8 B;
    B.thread_elements()[0] = b_f16[fm * 8u + fn];
    B.thread_elements()[1] = b_f16[fm * 8u + fn + 1u];

    simdgroup_float8x8 C = simdgroup_float8x8(0.0f);
    simdgroup_multiply_accumulate(C, A, B, C);
    out_mma[lane * 2u + 0u] = C.thread_elements()[0];
    out_mma[lane * 2u + 1u] = C.thread_elements()[1];
}
)MSL";

    try {
        @autoreleasepool {
            id<MTLLibrary> lib = compile_source_cached(device_, "lane_probe", kLaneProbeMsl, /*allow_metal31=*/false);
            id<MTLComputePipelineState> pso = pipeline_cached(device_, "lane_probe", lib, "mometal_lane_probe_sg8x8");

            std::vector<float> in_f32(64u);
            std::vector<uint16_t> in_f16(64u), a_f16(64u), b_f16(64u);
            double a_d[8][8]{}, b_d[8][8]{};
            auto f32_to_f16_bits = [](float v) -> uint16_t {
                _Float16 h = static_cast<_Float16>(v);
                uint16_t bits = 0u;
                std::memcpy(&bits, &h, sizeof(bits));
                return bits;
            };
            for (uint32_t r = 0u; r < 8u; ++r) {
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const uint32_t idx = r * 8u + c;
                    const float val = static_cast<float>(idx);
                    in_f32[idx] = val;
                    in_f16[idx] = f32_to_f16_bits(val);
                    const float av = 0.25f * static_cast<float>(r + 1u) - 0.5f * static_cast<float>(c) + 1.0f;
                    const float bv = 0.5f * static_cast<float>(c + 1u) - 0.25f * static_cast<float>(r) + 0.5f;
                    a_f16[idx] = f32_to_f16_bits(av);
                    b_f16[idx] = f32_to_f16_bits(bv);
                    a_d[r][c] = static_cast<double>(av);
                    b_d[r][c] = static_cast<double>(bv);
                }
            }

            id<MTLBuffer> buf_in_f32  = alloc_shared_copy(in_f32.data(), in_f32.size() * sizeof(float));
            id<MTLBuffer> buf_in_f16  = alloc_shared_copy(in_f16.data(), in_f16.size() * sizeof(uint16_t));
            id<MTLBuffer> buf_a_f16   = alloc_shared_copy(a_f16.data(), a_f16.size() * sizeof(uint16_t));
            id<MTLBuffer> buf_b_f16   = alloc_shared_copy(b_f16.data(), b_f16.size() * sizeof(uint16_t));
            id<MTLBuffer> buf_out_f32 = alloc_shared(64u * sizeof(float));
            id<MTLBuffer> buf_out_f16 = alloc_shared(64u * sizeof(float));
            id<MTLBuffer> buf_out_mma = alloc_shared(64u * sizeof(float));

            id<MTLCommandBuffer> cb = new_command_buffer(/*retained_references=*/true);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_in_f32  offset:0 atIndex:0];
            [enc setBuffer:buf_in_f16  offset:0 atIndex:1];
            [enc setBuffer:buf_a_f16   offset:0 atIndex:2];
            [enc setBuffer:buf_b_f16   offset:0 atIndex:3];
            [enc setBuffer:buf_out_f32 offset:0 atIndex:4];
            [enc setBuffer:buf_out_f16 offset:0 atIndex:5];
            [enc setBuffer:buf_out_mma offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            check_command_buffer(cb, "lane_probe_sg8x8");

            const float* got_f32 = static_cast<const float*>([buf_out_f32 contents]);
            const float* got_f16 = static_cast<const float*>([buf_out_f16 contents]);
            const float* got_mma = static_cast<const float*>([buf_out_mma contents]);

            uint32_t mismatches = 0u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t qid = lane >> 2u;
                const uint32_t fm  = (qid & 4u) + ((lane >> 1u) & 3u);
                const uint32_t fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const float exp_idx = static_cast<float>(fm * 8u + fn + e);
                    if (got_f32[lane * 2u + e] != exp_idx) ++mismatches;
                    if (got_f16[lane * 2u + e] != exp_idx) ++mismatches;
                    double exp_mma = 0.0;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        exp_mma += a_d[fm][k] * b_d[k][fn + e];
                    }
                    if (!(std::fabs(static_cast<double>(got_mma[lane * 2u + e]) - exp_mma) < 1e-4)) {
                        ++mismatches;
                    }
                }
            }
            res.mismatches = mismatches;
            res.passed = (mismatches == 0u);
            res.layout_free_fallback = !res.passed;
            res.layout_id = res.passed ? "apple_sg8x8_v1" : "layout_free";
            res.detail = res.passed
                ? "live GPU probe verified (0 mismatches across 32 lanes x 3 checks)"
                : ("live GPU probe detected " + std::to_string(mismatches) + " lane mismatches; using layout-free tier");

            if (res.passed && !cache_path.empty()) {
                std::error_code ec;
                fs::create_directories(cache_dir, ec);
                if (!ec) {
                    const uint64_t seq = g_tmp_archive_seq.fetch_add(1u, std::memory_order_relaxed);
                    const std::string tmp = cache_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);
                    const std::string body =
                        "layout_id=apple_sg8x8_v1\n"
                        "gpu=" + gpu_slug_ + "\n"
                        "os=" + os_build_ + "\n"
                        "shader_hash=" + res.shader_hash + "\n"
                        "passed=1\n"
                        "mismatches=0\n";
                    int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY, 0600);
                    if (fd >= 0) {
                        size_t done = 0;
                        while (done < body.size()) {
                            const ssize_t wr = ::write(fd, body.data() + done, body.size() - done);
                            if (wr < 0 && errno == EINTR) continue;
                            if (wr <= 0) break;
                            done += static_cast<size_t>(wr);
                        }
                        ::close(fd);
                        if (done == body.size()) {
                            if (::rename(tmp.c_str(), cache_path.c_str()) != 0) ::unlink(tmp.c_str());
                        } else {
                            ::unlink(tmp.c_str());
                        }
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        res.passed = false;
        res.layout_free_fallback = true;
        res.mismatches = 1u;
        res.layout_id = "layout_free";
        res.detail = std::string("lane probe failed (") + e.what() + "); using layout-free tier";
    } catch (...) {
        res.passed = false;
        res.layout_free_fallback = true;
        res.mismatches = 1u;
        res.layout_id = "layout_free";
        res.detail = "lane probe failed (unknown exception); using layout-free tier";
    }

    lane_probe_ = res;
    return lane_probe_;
}

id MetalContext::alloc_private(size_t bytes) {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Private MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (!buf) throw std::runtime_error("Failed to alloc private MTLBuffer of " + std::to_string(sz) + " bytes");
    return buf;
}

id MetalContext::alloc_shared(size_t bytes) {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Shared MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Failed to alloc shared MTLBuffer of " + std::to_string(sz) + " bytes");
    void* p = [buf contents];
    if (!p) throw std::runtime_error("Shared MTLBuffer returned null contents pointer");
    std::memset(p, 0, sz);
    return buf;
}

id MetalContext::alloc_shared_uninit(size_t bytes) {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Shared MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Failed to alloc shared MTLBuffer of " + std::to_string(sz) + " bytes");
    return buf;
}

id MetalContext::alloc_shared_copy(const void* data, size_t bytes) {
    if (bytes > 0 && !data) {
        throw std::invalid_argument("alloc_shared_copy called with null data and non-zero byte count");
    }
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Shared MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Failed to alloc shared MTLBuffer of " + std::to_string(sz) + " bytes");
    uint8_t* dst = static_cast<uint8_t*>([buf contents]);
    if (!dst) throw std::runtime_error("Shared MTLBuffer returned null contents pointer");
    if (bytes > 0) {
        std::memcpy(dst, data, bytes);
    }
    if (sz > bytes) {
        std::memset(dst + bytes, 0, sz - bytes);
    }
    return buf;
}

} // namespace mi
