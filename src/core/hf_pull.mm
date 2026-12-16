// Native zero-Python HuggingFace Hub downloader using public Apple Foundation NSURLSession.
// Zero Python, zero external libraries, zero getenv() outside src/core/options.cpp.

#import <Foundation/Foundation.h>

#include "hf_pull.hpp"
#include "json.hpp"
#include "options.hpp"
#include "../cli/model_spec.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace mi {
namespace {

bool is_safe_component(const std::string& s) {
    return !s.empty() && s != "." && s != ".." &&
           s.find('/') == std::string::npos &&
           s.find('\\') == std::string::npos &&
           s.find("..") == std::string::npos &&
           s.find('\0') == std::string::npos;
}

bool is_safe_relpath(const std::string& p) {
    if (p.empty() || p[0] == '/' || p[0] == '\\') return false;
    if (p.find('\\') != std::string::npos || p.find('\0') != std::string::npos) return false;
    size_t start = 0;
    while (start < p.size()) {
        size_t slash = p.find('/', start);
        std::string comp = (slash == std::string::npos) ? p.substr(start) : p.substr(start, slash - start);
        if (comp.empty() || comp == "." || comp == "..") return false;
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    return to_lower_ascii(s.substr(s.size() - suffix.size())) == to_lower_ascii(suffix);
}

std::string resolve_hf_hub_cache_dir() {
    namespace fs = std::filesystem;
    if (auto hc = options::get_string(options::OptionId::HfHubCache); hc && !hc->empty()) {
        return expand_tilde(*hc);
    }
    if (auto hh = options::get_string(options::OptionId::HfHome); hh && !hh->empty()) {
        return (fs::path(expand_tilde(*hh)) / "hub").string();
    }
    if (auto home = options::get_string(options::OptionId::Home); home && !home->empty()) {
        return (fs::path(*home) / ".cache" / "huggingface" / "hub").string();
    }
    return {};
}

std::string resolve_hf_token() {
    if (auto tok = options::get_string(options::OptionId::HfToken); tok && !tok->empty()) {
        return *tok;
    }
    if (auto home = options::get_string(options::OptionId::Home); home && !home->empty()) {
        std::ifstream ifs(*home + "/.cache/huggingface/token");
        if (ifs.good()) {
            std::string line;
            std::getline(ifs, line);
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            return line;
        }
    }
    return {};
}

std::string percent_encode_path(const std::string& relpath) {
    NSMutableString* out = [NSMutableString stringWithCapacity:relpath.size() + 16];
    NSCharacterSet* allowed = [NSCharacterSet URLPathAllowedCharacterSet];
    size_t start = 0;
    while (start <= relpath.size()) {
        size_t slash = relpath.find('/', start);
        std::string comp = (slash == std::string::npos) ? relpath.substr(start) : relpath.substr(start, slash - start);
        NSString* ns = [NSString stringWithUTF8String:comp.c_str()];
        NSString* enc = [ns stringByAddingPercentEncodingWithAllowedCharacters:allowed];
        if (start > 0) [out appendString:@"/"];
        [out appendString:(enc ? enc : ns)];
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return std::string([out UTF8String]);
}

std::string fmt_bytes(uint64_t b) {
    char buf[64];
    if (b >= (1024ull * 1024ull * 1024ull)) {
        std::snprintf(buf, sizeof(buf), "%.2f GB", b / (1024.0 * 1024.0 * 1024.0));
    } else if (b >= (1024ull * 1024ull)) {
        std::snprintf(buf, sizeof(buf), "%.1f MB", b / (1024.0 * 1024.0));
    } else if (b >= 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.1f KB", b / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(b));
    }
    return buf;
}

struct HttpFetchResult {
    long status = 0;
    std::string body;
    std::string error;
};

HttpFetchResult http_get_text(const std::string& url_str, const std::string& token) {
    HttpFetchResult out;
    @autoreleasepool {
        NSURL* url = [NSURL URLWithString:[NSString stringWithUTF8String:url_str.c_str()]];
        if (!url) {
            out.error = "Invalid URL: " + url_str;
            return out;
        }
        NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url
                                                           cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                       timeoutInterval:30.0];
        [req setValue:@"mometal/1.5" forHTTPHeaderField:@"User-Agent"];
        if (!token.empty()) {
            NSString* auth = [NSString stringWithFormat:@"Bearer %s", token.c_str()];
            [req setValue:auth forHTTPHeaderField:@"Authorization"];
        }
        NSURLSessionConfiguration* cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        NSURLSession* session = [NSURLSession sessionWithConfiguration:cfg];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block NSData* respData = nil;
        __block NSHTTPURLResponse* httpResp = nil;
        __block NSError* reqErr = nil;

        NSURLSessionDataTask* task =
            [session dataTaskWithRequest:req
                       completionHandler:^(NSData* data, NSURLResponse* response, NSError* error) {
                           respData = data;
                           if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
                               httpResp = (NSHTTPURLResponse*)response;
                           }
                           reqErr = error;
                           dispatch_semaphore_signal(sem);
                       }];
        [task resume];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        [session invalidateAndCancel];

        if (reqErr) {
            out.error = [[reqErr localizedDescription] UTF8String];
            return out;
        }
        if (httpResp) out.status = [httpResp statusCode];
        if (respData && [respData length] > 0) {
            out.body.assign(reinterpret_cast<const char*>([respData bytes]), [respData length]);
        }
    }
    return out;
}

} // namespace
} // namespace mi

@interface MiHfStreamDelegate : NSObject <NSURLSessionDataDelegate, NSURLSessionTaskDelegate>
@property (nonatomic, copy) NSString* originalHost;
@property (nonatomic, copy) NSString* partPath;
@property (nonatomic, copy) NSString* label;
@property (nonatomic, assign) uint64_t resumeOffset;
@property (nonatomic, assign) uint64_t expectedBytes;
@property (nonatomic, assign) uint64_t writtenBytes;
@property (nonatomic, assign) uint64_t sessionBytes;
@property (nonatomic, assign) long statusCode;
@property (nonatomic, assign) BOOL writeError;
@property (nonatomic, copy) NSString* errorMsg;
@property (nonatomic, strong) dispatch_semaphore_t doneSem;
@end

@implementation MiHfStreamDelegate {
    FILE* _fp;
    std::chrono::steady_clock::time_point _tStart;
    std::chrono::steady_clock::time_point _tLastPrint;
}

- (void)dealloc {
    if (_fp) {
        std::fclose(_fp);
        _fp = nullptr;
    }
}

- (void)URLSession:(NSURLSession*)session
              task:(NSURLSessionTask*)task
willPerformHTTPRedirection:(NSHTTPURLResponse*)response
        newRequest:(NSURLRequest*)request
 completionHandler:(void (^)(NSURLRequest*))completionHandler {
    (void)session;
    (void)task;
    (void)response;
    // Never forward HuggingFace Bearer token across redirects to CDN hosts (e.g. CloudFront/Xet/S3).
    NSMutableURLRequest* nextReq = [request mutableCopy];
    if (self.originalHost && request.URL.host &&
        [request.URL.host caseInsensitiveCompare:self.originalHost] != NSOrderedSame) {
        [nextReq setValue:nil forHTTPHeaderField:@"Authorization"];
    }
    completionHandler(nextReq);
}

- (void)URLSession:(NSURLSession*)session
          dataTask:(NSURLSessionDataTask*)dataTask
didReceiveResponse:(NSURLResponse*)response
 completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
    (void)session;
    (void)dataTask;
    if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
        NSHTTPURLResponse* http = (NSHTTPURLResponse*)response;
        self.statusCode = [http statusCode];
        if (self.statusCode == 206 && self.resumeOffset > 0) {
            _fp = std::fopen([self.partPath UTF8String], "ab");
            self.writtenBytes = self.resumeOffset;
        } else if (self.statusCode == 200) {
            _fp = std::fopen([self.partPath UTF8String], "wb");
            self.writtenBytes = 0;
            if (self.expectedBytes == 0 && response.expectedContentLength > 0) {
                self.expectedBytes = static_cast<uint64_t>(response.expectedContentLength);
            }
        } else {
            self.errorMsg = [NSString stringWithFormat:@"HTTP %ld", self.statusCode];
            completionHandler(NSURLSessionResponseCancel);
            return;
        }
        if (!_fp) {
            self.writeError = YES;
            self.errorMsg = @"Failed to open temporary file for writing";
            completionHandler(NSURLSessionResponseCancel);
            return;
        }
        _tStart = std::chrono::steady_clock::now();
        _tLastPrint = _tStart;
        completionHandler(NSURLSessionResponseAllow);
        return;
    }
    self.errorMsg = @"Non-HTTP response";
    completionHandler(NSURLSessionResponseCancel);
}

- (void)URLSession:(NSURLSession*)session dataTask:(NSURLSessionDataTask*)dataTask didReceiveData:(NSData*)data {
    (void)session;
    if (!_fp || self.writeError) return;
    const size_t n = [data length];
    if (n > 0) {
        if (std::fwrite([data bytes], 1, n, _fp) != n) {
            self.writeError = YES;
            self.errorMsg = @"Disk write failed (check free space)";
            [dataTask cancel];
            return;
        }
        self.writtenBytes += n;
        self.sessionBytes += n;
    }
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - _tLastPrint).count() >= 0.25) {
        _tLastPrint = now;
        double dt = std::max(0.001, std::chrono::duration<double>(now - _tStart).count());
        double mbps = (static_cast<double>(self.sessionBytes) / (1024.0 * 1024.0)) / dt;
        if (self.expectedBytes > 0) {
            double pct = std::min(100.0, 100.0 * static_cast<double>(self.writtenBytes) / static_cast<double>(self.expectedBytes));
            std::fprintf(stderr, "\r[pull] %s  %s / %s (%.1f%%, %.1f MB/s)   ",
                         [self.label UTF8String],
                         mi::fmt_bytes(self.writtenBytes).c_str(),
                         mi::fmt_bytes(self.expectedBytes).c_str(),
                         pct, mbps);
        } else {
            std::fprintf(stderr, "\r[pull] %s  %s (%.1f MB/s)   ",
                         [self.label UTF8String],
                         mi::fmt_bytes(self.writtenBytes).c_str(), mbps);
        }
        std::fflush(stderr);
    }
}

- (void)URLSession:(NSURLSession*)session task:(NSURLSessionTask*)task didCompleteWithError:(NSError*)error {
    (void)session;
    (void)task;
    if (_fp) {
        std::fflush(_fp);
        std::fclose(_fp);
        _fp = nullptr;
    }
    if (error && !self.errorMsg) {
        self.errorMsg = [error localizedDescription];
    }
    if (self.doneSem) {
        dispatch_semaphore_signal(self.doneSem);
    }
}

@end

namespace mi {
namespace {

bool download_file_resumable(const std::string& url_str,
                             const std::string& token,
                             const std::filesystem::path& dst_path,
                             uint64_t expected_size,
                             const std::string& label,
                             std::string& err_out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dst_path.parent_path(), ec);
    if (ec) {
        err_out = "Failed to create directory: " + dst_path.parent_path().string();
        return false;
    }
    if (expected_size > 0 && fs::is_regular_file(dst_path, ec) && !ec) {
        uint64_t cur = fs::file_size(dst_path, ec);
        if (!ec && cur == expected_size) {
            std::fprintf(stderr, "[pull] %s  cached (%s)\n", label.c_str(), fmt_bytes(cur).c_str());
            return true;
        }
    }

    fs::path part_path = dst_path;
    part_path += ".part";
    uint64_t resume_off = 0;
    if (fs::is_regular_file(part_path, ec) && !ec) {
        uint64_t psz = fs::file_size(part_path, ec);
        if (!ec && psz > 0 && (expected_size == 0 || psz < expected_size)) {
            resume_off = psz;
        } else if (!ec && expected_size > 0 && psz == expected_size) {
            fs::rename(part_path, dst_path, ec);
            if (!ec) {
                std::fprintf(stderr, "[pull] %s  resumed complete (%s)\n", label.c_str(), fmt_bytes(psz).c_str());
                return true;
            }
        }
    }

    @autoreleasepool {
        NSURL* url = [NSURL URLWithString:[NSString stringWithUTF8String:url_str.c_str()]];
        if (!url) {
            err_out = "Invalid download URL: " + url_str;
            return false;
        }
        NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url
                                                           cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                       timeoutInterval:60.0];
        [req setValue:@"mometal/1.5" forHTTPHeaderField:@"User-Agent"];
        if (!token.empty()) {
            [req setValue:[NSString stringWithFormat:@"Bearer %s", token.c_str()] forHTTPHeaderField:@"Authorization"];
        }
        if (resume_off > 0) {
            [req setValue:[NSString stringWithFormat:@"bytes=%llu-", static_cast<unsigned long long>(resume_off)]
       forHTTPHeaderField:@"Range"];
        }

        MiHfStreamDelegate* del = [[MiHfStreamDelegate alloc] init];
        del.originalHost = url.host;
        del.partPath = [NSString stringWithUTF8String:part_path.string().c_str()];
        del.label = [NSString stringWithUTF8String:label.c_str()];
        del.resumeOffset = resume_off;
        del.expectedBytes = expected_size;
        del.doneSem = dispatch_semaphore_create(0);

        NSURLSessionConfiguration* cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.timeoutIntervalForRequest = 60.0;
        cfg.timeoutIntervalForResource = 7200.0; // up to 2h for huge shards
        NSOperationQueue* q = [[NSOperationQueue alloc] init];
        q.maxConcurrentOperationCount = 1;
        NSURLSession* session = [NSURLSession sessionWithConfiguration:cfg delegate:del delegateQueue:q];
        NSURLSessionDataTask* task = [session dataTaskWithRequest:req];
        [task resume];
        dispatch_semaphore_wait(del.doneSem, DISPATCH_TIME_FOREVER);
        [session invalidateAndCancel];

        if (del.errorMsg || del.writeError || (del.statusCode != 200 && del.statusCode != 206)) {
            std::fprintf(stderr, "\n");
            err_out = del.errorMsg ? std::string([del.errorMsg UTF8String]) : "Download failed";
            return false;
        }
        if (expected_size > 0 && del.writtenBytes != expected_size) {
            std::fprintf(stderr, "\n");
            err_out = "Incomplete download: got " + std::to_string(del.writtenBytes) +
                      " of " + std::to_string(expected_size) + " bytes (re-run `mometal pull` to resume)";
            return false;
        }

        fs::rename(part_path, dst_path, ec);
        if (ec) {
            std::fprintf(stderr, "\n");
            err_out = "Failed to finalize file: " + dst_path.string();
            return false;
        }
        std::fprintf(stderr, "\r[pull] %s  %s (done)                    \n",
                     label.c_str(), fmt_bytes(del.writtenBytes).c_str());
        std::fflush(stderr);
        return true;
    }
}

struct RepoFileEntry {
    std::string path;
    uint64_t size = 0;
};

bool is_essential_repo_file(const std::string& p) {
    if (p.empty() || p[0] == '.') return false;
    // Skip duplicate PyTorch/original subfolders if present.
    if (p.rfind("original/", 0) == 0 || p.rfind(".git", 0) == 0) return false;
    // Pre-encoded standalone QTIP-256st MoE weights (e.g. Qwen4 16 GB / 24 GB compact checkpoints).
    if (p == "qtip_moe.bin") return true;
    static const char* kAllowedExts[] = {
        ".safetensors", ".json", ".txt", ".tiktoken", ".model", ".jinja", ".py",
    };
    for (const char* ext : kAllowedExts) {
        if (ends_with_ci(p, ext)) {
            // Skip non-model helper scripts/manifests unless top-level tokenizer/config files.
            if (std::string(ext) == ".py" && p.find('/') != std::string::npos) return false;
            return true;
        }
    }
    return false;
}

} // namespace

int hf_pull_model(const HfPullOptions& opts) {
    namespace fs = std::filesystem;
    const std::string spec = expand_model_alias(opts.spec);
    const size_t slash = spec.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= spec.size() ||
        spec.find('/', slash + 1) != std::string::npos) {
        std::fprintf(stderr,
                     "Error: expected HuggingFace repo ID 'org/repo' or alias (qwen4, qwen3.8, qwen3.5-9b, qwen3.5-4b), got '%s'\n",
                     opts.spec.c_str());
        return 1;
    }
    const std::string org = spec.substr(0, slash);
    const std::string repo = spec.substr(slash + 1);
    const std::string rev = opts.revision.empty() ? "main" : opts.revision;
    if (!is_safe_component(org) || !is_safe_component(repo) || !is_safe_component(rev)) {
        std::fprintf(stderr, "Error: invalid repository or revision name: %s @ %s\n", spec.c_str(), rev.c_str());
        return 1;
    }

    const std::string hub_dir = resolve_hf_hub_cache_dir();
    if (hub_dir.empty()) {
        std::fprintf(stderr, "Error: could not resolve HuggingFace cache directory (HOME / HF_HUB_CACHE unset).\n");
        return 1;
    }
    const std::string token = resolve_hf_token();

    std::fprintf(stderr, "[pull] Resolving %s (revision=%s)...\n", spec.c_str(), rev.c_str());

    // 1. Fetch revision metadata to get exact commit SHA.
    const std::string meta_url = "https://huggingface.co/api/models/" + org + "/" + repo + "/revision/" + rev;
    HttpFetchResult meta = http_get_text(meta_url, token);
    if (!meta.error.empty()) {
        std::fprintf(stderr, "Error contacting HuggingFace: %s\n", meta.error.c_str());
        return 1;
    }
    if (meta.status == 401 || meta.status == 403) {
        std::fprintf(stderr,
                     "Error: HuggingFace returned HTTP %ld for %s (gated or private repo). "
                     "Set HF_TOKEN=<your_token> and retry.\n",
                     meta.status, spec.c_str());
        return 1;
    }
    if (meta.status != 200) {
        std::fprintf(stderr, "Error: HuggingFace returned HTTP %ld for %s (revision=%s).\n",
                     meta.status, spec.c_str(), rev.c_str());
        return 1;
    }

    std::string sha;
    try {
        Json mj = parse_json(meta.body);
        if (mj.is_object() && mj.contains("sha") && mj["sha"].is_string()) {
            sha = mj["sha"].as_string();
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error parsing HuggingFace metadata: %s\n", ex.what());
        return 1;
    }
    if (!is_safe_component(sha)) {
        std::fprintf(stderr, "Error: invalid commit SHA from HuggingFace API.\n");
        return 1;
    }

    // 2. Fetch recursive file tree with exact byte sizes.
    const std::string tree_url =
        "https://huggingface.co/api/models/" + org + "/" + repo + "/tree/" + sha + "?recursive=true";
    HttpFetchResult tree = http_get_text(tree_url, token);
    if (!tree.error.empty() || tree.status != 200) {
        std::fprintf(stderr, "Error listing files for %s: %s (HTTP %ld)\n",
                     spec.c_str(), tree.error.c_str(), tree.status);
        return 1;
    }

    std::vector<RepoFileEntry> all_files;
    try {
        Json tj = parse_json(tree.body);
        if (!tj.is_array()) {
            std::fprintf(stderr, "Error: unexpected tree payload from HuggingFace.\n");
            return 1;
        }
        for (const auto& item : tj.as_array()) {
            if (!item.is_object()) continue;
            if (!item.contains("type") || item["type"].as_string() != "file") continue;
            if (!item.contains("path") || !item["path"].is_string()) continue;
            std::string p = item["path"].as_string();
            if (!is_safe_relpath(p)) continue;
            uint64_t sz = 0;
            if (item.contains("lfs") && item["lfs"].is_object() &&
                item["lfs"].contains("size") && item["lfs"]["size"].is_number()) {
                sz = static_cast<uint64_t>(item["lfs"]["size"].as_int(0));
            } else if (item.contains("size") && item["size"].is_number()) {
                sz = static_cast<uint64_t>(item["size"].as_int(0));
            }
            all_files.push_back(RepoFileEntry{std::move(p), sz});
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error parsing file tree: %s\n", ex.what());
        return 1;
    }

    // 3. Select files to download.
    std::vector<RepoFileEntry> wanted;
    if (!opts.file_filter.empty()) {
        const std::string needle = to_lower_ascii(opts.file_filter);
        for (const auto& f : all_files) {
            const std::string fl = to_lower_ascii(f.path);
            if (fl == needle || fl.find(needle) != std::string::npos) {
                wanted.push_back(f);
            }
        }
        if (wanted.empty()) {
            std::fprintf(stderr, "Error: no files matched --file '%s' in %s.\n",
                         opts.file_filter.c_str(), spec.c_str());
            return 1;
        }
    } else {
        bool has_safetensors = false;
        std::vector<RepoFileEntry> ggufs;
        for (const auto& f : all_files) {
            if (ends_with_ci(f.path, ".safetensors")) has_safetensors = true;
            if (ends_with_ci(f.path, ".gguf")) ggufs.push_back(f);
        }
        if (has_safetensors) {
            for (const auto& f : all_files) {
                if (is_essential_repo_file(f.path)) wanted.push_back(f);
            }
        } else if (ggufs.size() == 1) {
            wanted.push_back(ggufs[0]);
            for (const auto& f : all_files) {
                if (ends_with_ci(f.path, ".json")) wanted.push_back(f);
            }
        } else if (ggufs.size() > 1) {
            std::fprintf(stderr,
                         "Repository %s contains %zu GGUF files. Pick one with --file:\n",
                         spec.c_str(), ggufs.size());
            for (const auto& g : ggufs) {
                std::fprintf(stderr, "  - %-48s (%s)\n", g.path.c_str(), fmt_bytes(g.size).c_str());
            }
            std::fprintf(stderr, "\nExample:\n  mometal pull %s --file %s\n",
                         opts.spec.c_str(), ggufs[0].path.c_str());
            return 1;
        } else {
            for (const auto& f : all_files) {
                if (is_essential_repo_file(f.path)) wanted.push_back(f);
            }
        }
    }

    if (wanted.empty()) {
        std::fprintf(stderr, "Error: no model files found in %s.\n", spec.c_str());
        return 1;
    }

    uint64_t total_bytes = 0;
    for (const auto& f : wanted) total_bytes += f.size;

    const fs::path repo_root = fs::path(hub_dir) / ("models--" + org + "--" + repo);
    const fs::path snap_dir = repo_root / "snapshots" / sha;
    const fs::path refs_dir = repo_root / "refs";

    std::fprintf(stderr, "[pull] %s @ %.12s -> %zu file(s), %s total\n",
                 spec.c_str(), sha.c_str(), wanted.size(), fmt_bytes(total_bytes).c_str());

    // Download smaller config/tokenizer files first, then large weight shards.
    std::stable_sort(wanted.begin(), wanted.end(), [](const RepoFileEntry& a, const RepoFileEntry& b) {
        return a.size < b.size;
    });

    for (size_t i = 0; i < wanted.size(); ++i) {
        const auto& f = wanted[i];
        const std::string dl_url =
            "https://huggingface.co/" + org + "/" + repo + "/resolve/" + sha + "/" + percent_encode_path(f.path);
        const std::string label = "(" + std::to_string(i + 1) + "/" + std::to_string(wanted.size()) + ") " + f.path;
        std::string err;
        if (!download_file_resumable(dl_url, token, snap_dir / f.path, f.size, label, err)) {
            std::fprintf(stderr, "Error downloading %s: %s\n", f.path.c_str(), err.c_str());
            return 1;
        }
    }

    std::error_code ec;
    fs::create_directories(refs_dir, ec);
    if (!ec) {
        const fs::path ref_tmp = refs_dir / (rev + ".tmp");
        const fs::path ref_dst = refs_dir / rev;
        {
            std::ofstream ofs(ref_tmp, std::ios::binary | std::ios::trunc);
            ofs << sha << "\n";
        }
        fs::rename(ref_tmp, ref_dst, ec);
    }

    std::fprintf(stderr, "[pull] Ready: %s\n", snap_dir.string().c_str());
    std::fprintf(stderr, "[pull] Run:   mometal serve %s\n", opts.spec.c_str());
    return 0;
}

} // namespace mi
