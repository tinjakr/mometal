// Feynman-Kac Twisted Sequential Monte Carlo (SMC) Controller & Runtime-Loaded GPU Twist Kernel.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "smc_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>

namespace mi {

namespace {

constexpr uint64_t kMaxShaderBytes = 16ull * 1024ull * 1024ull;

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    ifs.seekg(0, std::ios::end);
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || static_cast<uint64_t>(sz) > kMaxShaderBytes) return {};
    ifs.seekg(0, std::ios::beg);
    std::string out(static_cast<size_t>(sz), '\0');
    ifs.read(out.data(), sz);
    return ifs ? out : std::string{};
}

id<MTLComputePipelineState> make_smc_pipeline(id<MTLDevice> dev,
                                              id<MTLLibrary> lib,
                                              const char* fn_name,
                                              uint32_t imm_mask) {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        std::fprintf(stderr, "[smc] Missing Metal kernel: %s\n", fn_name);
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((imm_mask >> i) & 1u) {
            desc.buffers[i].mutability = MTLMutabilityImmutable;
        }
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
    if (!pso) {
        std::fprintf(stderr, "[smc] Pipeline creation failed for %s: %s\n",
                     fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

inline uint32_t choose_pass1_chunks(uint32_t vocab_size) noexcept {
    if (vocab_size <= 2048u) return 1u;
    const uint32_t c = (vocab_size + 1939u) / 1940u;
    return std::clamp<uint32_t>(c, 1u, SmcController::kMaxPass1Chunks);
}

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

} // namespace

// ============================================================================
// Pure Mathematical & PRNG Primitives
// ============================================================================

float SmcController::philox_gumbel_f32(uint32_t token_idx,
                                       uint32_t particle_idx,
                                       uint32_t step,
                                       uint64_t seed) noexcept {
    uint32_t c0 = token_idx;
    uint32_t c1 = particle_idx;
    uint32_t c2 = step;
    uint32_t c3 = 0x534D4331u; // "SMC1" domain tag (must match shaders/smc_twist.metal)
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    constexpr uint64_t M0 = 0xD2511F53ull;
    constexpr uint64_t M1 = 0xCD9E8D57ull;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    for (uint32_t r = 0u; r < 10u; ++r) {
        const uint64_t p0  = M0 * static_cast<uint64_t>(c0);
        const uint64_t p1  = M1 * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }

    const float q = (static_cast<float>(c0) + 0.5f) * 2.3283064365386963e-10f;
    const float e = (q < 1.0e-3f)
        ? (q * std::fmaf(q, std::fmaf(q, 0.333333343f, 0.5f), 1.0f))
        : (-std::log(std::max(1.0f - q, 1.1920928955e-7f)));
    return -std::log(std::max(e, 1.0e-38f));
}

double SmcController::deterministic_u01(uint64_t seed, uint64_t stream, uint64_t step) noexcept {
    uint64_t h = splitmix64_mix(seed ^ (stream * 0xD6E8FEB86659FD93ull));
    h = splitmix64_mix(h ^ (step * 0xA5A3564E27F8862Dull + 0x165667B19E3779F9ull));
    // 53-bit uniform in [0, 1) (exact dyadic double, strictly < 1.0).
    const uint64_t u53 = h >> 11u;
    return static_cast<double>(u53) * (1.0 / 9007199254740992.0);
}

double SmcController::log_sum_exp(const double* x, uint32_t n) noexcept {
    if (!x || n == 0u) return -std::numeric_limits<double>::infinity();
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < n; ++i) {
        if (std::isfinite(x[i]) && x[i] > mx) mx = x[i];
    }
    if (!std::isfinite(mx)) return -std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        if (std::isfinite(x[i])) s += std::exp(x[i] - mx);
    }
    return mx + std::log(s);
}

double SmcController::compute_ess(const double* log_w, uint32_t n, double* out_norm_w) noexcept {
    if (!log_w || n == 0u) return 0.0;
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < n; ++i) {
        if (std::isfinite(log_w[i]) && log_w[i] > mx) mx = log_w[i];
    }
    if (!std::isfinite(mx)) {
        if (out_norm_w) {
            const double inv = 1.0 / static_cast<double>(n);
            for (uint32_t i = 0u; i < n; ++i) out_norm_w[i] = inv;
        }
        return 0.0;
    }

    double sum = 0.0;
    double tmp[kMaxParticles];
    std::vector<double> dyn;
    double* w = (n <= kMaxParticles) ? tmp : (dyn.resize(n), dyn.data());
    for (uint32_t i = 0u; i < n; ++i) {
        w[i] = std::isfinite(log_w[i]) ? std::exp(log_w[i] - mx) : 0.0;
        sum += w[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        if (out_norm_w) {
            const double inv = 1.0 / static_cast<double>(n);
            for (uint32_t i = 0u; i < n; ++i) out_norm_w[i] = inv;
        }
        return 0.0;
    }

    const double inv_sum = 1.0 / sum;
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const double nw = w[i] * inv_sum;
        if (out_norm_w) out_norm_w[i] = nw;
        sum_sq += nw * nw;
    }
    if (!(sum_sq > 0.0)) return 0.0;
    return std::clamp(1.0 / sum_sq, 1.0, static_cast<double>(n));
}

void SmcController::systematic_resample_counts(const double* norm_w,
                                               uint32_t n,
                                               double u0,
                                               std::vector<uint32_t>& out_counts) {
    out_counts.assign(n, 0u);
    if (!norm_w || n == 0u) return;

    double total = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        if (std::isfinite(norm_w[i]) && norm_w[i] > 0.0) total += norm_w[i];
    }
    if (!(total > 0.0)) {
        std::fill(out_counts.begin(), out_counts.end(), 1u);
        return;
    }

    const double inv_total = 1.0 / total;
    const double u_base = std::clamp(u0, 0.0, std::nextafter(1.0, 0.0));
    const double inv_n  = 1.0 / static_cast<double>(n);

    // Find last positive-weight index so FP rounding near 1.0 can never spill into a zero-weight tail.
    uint32_t last_pos = n - 1u;
    while (last_pos > 0u && !(std::isfinite(norm_w[last_pos]) && norm_w[last_pos] > 0.0)) --last_pos;

    uint32_t j = 0u;
    double cdf = (std::isfinite(norm_w[0]) && norm_w[0] > 0.0) ? (norm_w[0] * inv_total) : 0.0;
    for (uint32_t k = 0u; k < n; ++k) {
        const double u = (u_base + static_cast<double>(k)) * inv_n;
        while (j < last_pos && cdf <= u) {
            ++j;
            if (std::isfinite(norm_w[j]) && norm_w[j] > 0.0) {
                cdf += norm_w[j] * inv_total;
            }
        }
        out_counts[j] += 1u;
    }
}

SmcResamplePlan SmcController::build_minimal_copy_plan(const std::vector<uint32_t>& counts,
                                                       const std::vector<Model::SeqId>* seq_ids,
                                                       double ess_before) {
    SmcResamplePlan plan{};
    plan.resampled  = true;
    plan.ess_before = ess_before;

    const size_t n = counts.size();
    plan.ancestors.assign(n, -1);

    std::vector<uint32_t> rem(n, 0u);
    std::vector<int> dead_slots;
    dead_slots.reserve(n);

    // Pass 1: Every particle j with counts[j] >= 1 survives IN-PLACE (ancestors[j] = j, ZERO copy!).
    // This achieves the global maximum possible number of fixed points S_max = |{j : counts[j] >= 1}|.
    for (size_t j = 0; j < n; ++j) {
        if (counts[j] >= 1u) {
            plan.ancestors[j] = static_cast<int>(j);
            rem[j] = counts[j] - 1u;
            plan.num_survivors += 1;
        } else {
            dead_slots.push_back(static_cast<int>(j));
        }
    }

    // Pass 2: Assign extra offspring copies (counts[j] - 1) strictly into dead slots (counts[i] == 0).
    // Because src sets ({j : counts[j] >= 2}) and dst sets ({i : counts[i] == 0}) are 100% DISJOINT,
    // all resulting clone ops have ZERO write-after-read hazards and can execute in a single blit pass!
    plan.clones.reserve(dead_slots.size());
    size_t d_idx = 0u;
    for (size_t src = 0; src < n && d_idx < dead_slots.size(); ++src) {
        while (rem[src] > 0u && d_idx < dead_slots.size()) {
            const int dst = dead_slots[d_idx++];
            plan.ancestors[static_cast<size_t>(dst)] = static_cast<int>(src);
            SmcCloneOp op{};
            op.dst_particle = dst;
            op.src_particle = static_cast<int>(src);
            if (seq_ids && seq_ids->size() == n) {
                op.dst_seq = (*seq_ids)[static_cast<size_t>(dst)];
                op.src_seq = (*seq_ids)[src];
            }
            plan.clones.push_back(op);
            --rem[src];
        }
    }

    // Defensive fallback if caller passed counts not summing to n.
    for (size_t i = 0; i < n; ++i) {
        if (plan.ancestors[i] < 0) plan.ancestors[i] = static_cast<int>(i);
    }
    plan.num_clones = static_cast<int>(plan.clones.size());
    return plan;
}

// ============================================================================
// SmcController Lifecycle & GPU Runtime Loader
// ============================================================================

SmcController::SmcController(const SmcConfig& cfg) {
    set_config(cfg);
}

SmcController::~SmcController() {
    release_gpu();
}

void SmcController::set_config(const SmcConfig& cfg) {
    cfg_ = cfg;
    cfg_.num_particles = std::clamp<uint32_t>(cfg_.num_particles, 1u, kMaxParticles);
    if (!std::isfinite(cfg_.twist_beta) || cfg_.twist_beta < 0.0f) {
        cfg_.twist_beta = 1.0f;
    }
    if (!std::isfinite(cfg_.temperature)) {
        cfg_.temperature = 1.0f;
    }
    reset(seq_ids_);
}

void SmcController::reset(const std::vector<Model::SeqId>& seq_ids) {
    const uint32_t N = cfg_.num_particles;
    step_               = 0u;
    log_z_checkpoint_   = 0.0;
    resample_count_     = 0u;
    total_clones_       = 0ull;
    ess_sum_            = 0.0;
    min_ess_            = static_cast<double>(N);
    total_gpu_twist_ms_ = 0.0;

    log_w_.assign(N, 0.0);
    cum_log_p_.assign(N, 0.0);
    cum_log_psi_.assign(N, 0.0);
    token_histories_.assign(N, {});

    if (seq_ids.size() == N) {
        seq_ids_ = seq_ids;
    } else {
        seq_ids_.resize(N);
        for (uint32_t i = 0u; i < N; ++i) {
            seq_ids_[i] = static_cast<Model::SeqId>(i);
        }
    }
}

void SmcController::set_seq_ids(const std::vector<Model::SeqId>& seq_ids) {
    if (seq_ids.size() == cfg_.num_particles) {
        seq_ids_ = seq_ids;
    }
}

void SmcController::release_gpu() {
    @autoreleasepool {
        gpu_ready_     = false;
        max_particles_ = 0u;
        pso_pass1_     = nil;
        pso_pass2_     = nil;
        pso_shortlist_ = nil;
        buf_parts_     = nil;
        buf_out_       = nil;
        buf_dummy_u32_ = nil;
    }
}

bool SmcController::init_gpu(id device_id,
                             const std::string& shader_or_metallib_path,
                             uint32_t max_particles,
                             uint32_t max_vocab) {
    @autoreleasepool {
        release_gpu();
        if (!device_id || max_particles == 0u || max_particles > kMaxParticles || max_vocab == 0u) {
            return false;
        }

        id<MTLDevice> dev = device_id;
        id<MTLLibrary> lib = nil;
        NSError* err = nil;

        const bool is_metallib =
            shader_or_metallib_path.size() >= 9u &&
            shader_or_metallib_path.compare(shader_or_metallib_path.size() - 9u, 9u, ".metallib") == 0;

        if (is_metallib) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:shader_or_metallib_path.c_str()]];
            lib = [dev newLibraryWithURL:url error:&err];
        } else {
            const std::string src = read_text_file(shader_or_metallib_path);
            if (src.empty()) {
                std::fprintf(stderr, "[smc] Failed to read shader file: %s\n", shader_or_metallib_path.c_str());
                return false;
            }
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_0;
            // Use precise IEEE FP32 exp/log so GPU twist matches FP64 CPU within < 1e-6 across all shifts.
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
            NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
            lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        }

        if (!lib) {
            std::fprintf(stderr, "[smc] Failed to load Metal library '%s': %s\n",
                         shader_or_metallib_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        return init_gpu_with_library(device_id, lib, max_particles, max_vocab);
    }
}

bool SmcController::init_gpu_with_library(id device_id,
                                          id mtl_library,
                                          uint32_t max_particles,
                                          uint32_t max_vocab) {
    @autoreleasepool {
        release_gpu();
        if (!device_id || !mtl_library || max_particles == 0u || max_particles > kMaxParticles || max_vocab == 0u) {
            return false;
        }
        id<MTLDevice> dev = device_id;
        id<MTLLibrary> lib = mtl_library;

        pso_pass1_     = make_smc_pipeline(dev, lib, "smc_twist_pass1",     0x05u); // buf 0, 2 immutable
        pso_pass2_     = make_smc_pipeline(dev, lib, "smc_twist_pass2",     0x0Bu); // buf 0, 1, 3 immutable
        pso_shortlist_ = make_smc_pipeline(dev, lib, "smc_twist_shortlist", 0x0Bu); // buf 0, 1, 3 immutable

        if (!pso_pass1_ || !pso_pass2_ || !pso_shortlist_) {
            release_gpu();
            return false;
        }

        const MTLResourceOptions priv_opt = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
        const MTLResourceOptions shrd_opt = MTLResourceStorageModeShared  | MTLResourceHazardTrackingModeUntracked;

        buf_parts_     = [dev newBufferWithLength:static_cast<size_t>(max_particles) * kMaxPass1Chunks * sizeof(SmcPass1Out)
                                          options:priv_opt];
        buf_out_       = [dev newBufferWithLength:static_cast<size_t>(max_particles) * sizeof(SmcTwistOut)
                                          options:shrd_opt];
        buf_dummy_u32_ = [dev newBufferWithLength:64u options:shrd_opt];

        if (!buf_parts_ || !buf_out_ || !buf_dummy_u32_) {
            release_gpu();
            return false;
        }
        std::memset([buf_dummy_u32_ contents], 0, [buf_dummy_u32_ length]);

        max_particles_ = max_particles;
        gpu_ready_     = true;
        return true;
    }
}

std::vector<id> SmcController::scratch_buffers() const {
    std::vector<id> out;
    for (id b : {buf_parts_, buf_out_, buf_dummy_u32_}) {
        if (b != nil) out.push_back(b);
    }
    return out;
}

// ============================================================================
// GPU Twist Encoding & Standalone Dispatch
// ============================================================================

void SmcController::encode_twist_gpu(id enc_id,
                                     id logits_buf, size_t logits_off,
                                     uint32_t num_particles,
                                     uint32_t vocab_size,
                                     uint32_t step_idx,
                                     id cand_ids_buf, size_t cand_ids_off) const {
    if (!gpu_ready_ || !enc_id || !logits_buf || num_particles == 0u ||
        num_particles > max_particles_ || vocab_size == 0u) {
        return;
    }
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool greedy = (cfg_.temperature <= 0.0f);
    const bool remap  = (cand_ids_buf != nil);

    SmcTwistParams p{};
    p.V          = vocab_size;
    p.n_chunks   = choose_pass1_chunks(vocab_size);
    p.inv_temp   = greedy ? 1.0f : (1.0f / cfg_.temperature);
    p.twist_beta = cfg_.twist_beta;
    p.step       = step_idx;
    p.seed_lo    = static_cast<uint32_t>(cfg_.seed & 0xFFFFFFFFull);
    p.seed_hi    = static_cast<uint32_t>(cfg_.seed >> 32u);
    p.flags      = (remap ? SMC_FLAG_USE_CAND_IDS : 0u) | (greedy ? SMC_FLAG_GREEDY : 0u);

    id<MTLBuffer> cid_buf = remap ? static_cast<id<MTLBuffer>>(cand_ids_buf)
                                  : static_cast<id<MTLBuffer>>(buf_dummy_u32_);
    const size_t  cid_off = remap ? cand_ids_off : 0u;

    if (vocab_size <= kShortlistThreshold) {
        // Single-pass fused shortlist path: 1 dispatch, 0 barriers, < 0.02 ms!
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_shortlist_];
        [enc setBuffer:(id<MTLBuffer>)logits_buf offset:logits_off atIndex:0];
        [enc setBuffer:cid_buf                   offset:cid_off    atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_out_   offset:0          atIndex:2];
        [enc setBytes:&p                         length:sizeof(p)  atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_particles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        return;
    }

    // Full-vocab 2-pass path: Pass 1 (single DRAM scan) -> barrier -> Pass 2 combine.
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_pass1_];
    [enc setBuffer:(id<MTLBuffer>)logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_parts_ offset:0          atIndex:1];
    [enc setBytes:&p                         length:sizeof(p)  atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(p.n_chunks, num_particles, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_pass2_];
    [enc setBuffer:(id<MTLBuffer>)buf_parts_ offset:0          atIndex:0];
    [enc setBuffer:cid_buf                   offset:cid_off    atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_out_   offset:0          atIndex:2];
    [enc setBytes:&p                         length:sizeof(p)  atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_particles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

bool SmcController::run_twist_gpu(id queue_id,
                                  id logits_buf, size_t logits_off,
                                  uint32_t num_particles,
                                  uint32_t vocab_size,
                                  uint32_t step_idx,
                                  std::vector<SmcTwistOut>& out,
                                  id cand_ids_buf, size_t cand_ids_off,
                                  double* out_ms) const {
    @autoreleasepool {
        if (!gpu_ready_ || !queue_id || !logits_buf || num_particles == 0u ||
            num_particles > max_particles_ || vocab_size == 0u) {
            return false;
        }
        id<MTLCommandQueue> queue = queue_id;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) return false;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;

        encode_twist_gpu(enc, logits_buf, logits_off, num_particles, vocab_size,
                         step_idx, cand_ids_buf, cand_ids_off);
        [enc endEncoding];

        const auto t0 = std::chrono::steady_clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        const auto t1 = std::chrono::steady_clock::now();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            return false;
        }
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        out.resize(num_particles);
        std::memcpy(out.data(), [static_cast<id<MTLBuffer>>(buf_out_) contents],
                    static_cast<size_t>(num_particles) * sizeof(SmcTwistOut));
        return true;
    }
}

// ============================================================================
// Exact FP64 CPU Reference Twist (Bit-Identical Philox Gumbel-Max PRNG)
// ============================================================================

void SmcController::compute_twist_cpu(const float* logits,
                                      uint32_t num_particles,
                                      uint32_t vocab_size,
                                      uint32_t step_idx,
                                      std::vector<SmcTwistOut>& out,
                                      const uint32_t* cand_ids) const {
    out.assign(num_particles, SmcTwistOut{});
    if (!logits || num_particles == 0u || vocab_size == 0u) return;

    const bool   greedy = (cfg_.temperature <= 0.0f);
    const double inv_t  = greedy ? 1.0 : (1.0 / static_cast<double>(cfg_.temperature));
    const double beta   = static_cast<double>(cfg_.twist_beta);
    const float  inv_tf = greedy ? 1.0f : (1.0f / cfg_.temperature);
    const float  betaf  = cfg_.twist_beta;

    for (uint32_t b = 0u; b < num_particles; ++b) {
        const float* row = logits + static_cast<size_t>(b) * static_cast<size_t>(vocab_size);

        bool     any_ok = false;
        bool     g_has  = false;
        double   gmax   = -std::numeric_limits<double>::infinity();
        uint32_t gmi    = 0u;
        float    ggm    = -std::numeric_limits<float>::infinity();
        double   ggz    = -std::numeric_limits<double>::infinity();
        uint32_t ggi    = 0u;

        for (uint32_t i = 0u; i < vocab_size; ++i) {
            const float raw = row[i];
            if (!std::isfinite(raw)) continue;
            const float  vf = raw * inv_tf;
            if (!std::isfinite(vf)) continue;
            const double vd = static_cast<double>(raw) * inv_t;

            if (!any_ok || vd > gmax) {
                gmax   = vd;
                gmi    = i;
                any_ok = true;
            }
            if (!greedy) {
                const float bv = betaf * vf;
                if (std::isfinite(bv) && (!g_has || bv + 23.0f >= ggm)) {
                    const float gs = bv + philox_gumbel_f32(i, b, step_idx, cfg_.seed);
                    if (std::isfinite(gs) && (!g_has || gs > ggm || (gs == ggm && i < ggi))) {
                        ggm   = gs;
                        ggz   = vd;
                        ggi   = i;
                        g_has = true;
                    }
                }
            }
        }

        if (!any_ok) {
            const float neg_inf = -std::numeric_limits<float>::infinity();
            out[b] = SmcTwistOut{neg_inf, neg_inf, neg_inf, neg_inf, 0u, 0u, neg_inf, neg_inf};
            continue;
        }

        double z1 = 0.0;
        double zb = 0.0;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            const float raw = row[i];
            if (!std::isfinite(raw)) continue;
            const float vf = raw * inv_tf;
            if (!std::isfinite(vf)) continue;
            const double d  = static_cast<double>(raw) * inv_t - gmax;
            const double e1 = std::exp(d);
            z1 += e1;
            if (beta == 1.0)      zb += e1;
            else if (beta == 2.0) zb += e1 * e1;
            else                  zb += std::exp(beta * d);
        }

        const double log_z1_s = std::log(z1);
        const double log_zb_s = std::log(zb);
        const double lse1     = gmax + log_z1_s;
        const double lseb     = beta * gmax + log_zb_s;
        const double dlw      = (beta == 1.0) ? 0.0 : (log_zb_s - beta * log_z1_s);

        const bool     use_gumbel = (!greedy && g_has);
        const uint32_t win_idx    = use_gumbel ? ggi : gmi;
        const double   win_z      = use_gumbel ? ggz : gmax;
        const double   dz_win  = win_z - gmax;
        const double   log_p_w = dz_win - log_z1_s;
        const double   log_q_w = beta * dz_win - log_zb_s;

        const size_t cand_base = static_cast<size_t>(b) * static_cast<size_t>(vocab_size);
        const uint32_t out_samp = cand_ids ? cand_ids[cand_base + win_idx] : win_idx;
        const uint32_t out_argm = cand_ids ? cand_ids[cand_base + gmi]     : gmi;

        out[b] = SmcTwistOut{
            static_cast<float>(gmax),
            static_cast<float>(lse1),
            static_cast<float>(lseb),
            static_cast<float>(dlw),
            out_samp,
            out_argm,
            static_cast<float>(log_p_w),
            static_cast<float>(log_q_w)
        };
    }
}

// ============================================================================
// Core SMC Step, External Verifier Hook, ESS Trigger & Minimal-Copy Resampling
// ============================================================================

SmcStepResult SmcController::step_from_twist_out(const SmcTwistOut* twist_out,
                                                 const float* optional_logits_host,
                                                 uint32_t vocab_size,
                                                 double gpu_twist_ms) {
    const uint32_t N = cfg_.num_particles;
    SmcStepResult res{};
    res.step         = step_;
    res.gpu_twist_ms = gpu_twist_ms;
    res.sampled_tokens.resize(N, 0);
    res.argmax_tokens.resize(N, 0);
    res.delta_log_w.assign(N, 0.0);
    res.ext_log_psi.assign(N, 0.0);

    std::vector<float> sampled_lp(N, 0.0f);
    std::vector<float> sampled_lq(N, 0.0f);
    const double beta = static_cast<double>(cfg_.twist_beta);

    for (uint32_t i = 0u; i < N; ++i) {
        const SmcTwistOut& tw = twist_out[i];
        const int tok = static_cast<int>(tw.sampled_id);
        res.sampled_tokens[i] = tok;
        res.argmax_tokens[i]  = static_cast<int>(tw.argmax_id);
        sampled_lp[i]         = tw.sampled_log_p;
        sampled_lq[i]         = tw.sampled_log_q;

        token_histories_[i].push_back(tok);
        const double lp = std::isnan(tw.sampled_log_p)
            ? -std::numeric_limits<double>::infinity()
            : static_cast<double>(tw.sampled_log_p);
        cum_log_p_[i] += lp;
        if (std::isfinite(lp)) {
            cum_log_psi_[i] += (beta - 1.0) * lp;
        } else if (beta != 1.0) {
            cum_log_psi_[i] = -std::numeric_limits<double>::infinity();
        }

        const double dlw = std::isnan(tw.delta_log_w)
            ? -std::numeric_limits<double>::infinity()
            : static_cast<double>(tw.delta_log_w);
        res.delta_log_w[i] = dlw;
    }

    // Optional pluggable external verifier / CFG / reward log-potential hook.
    if (ext_potential_fn_) {
        SmcParticleBatch batch{};
        batch.step            = step_;
        batch.num_particles   = N;
        batch.vocab_size      = vocab_size;
        batch.seq_ids         = &seq_ids_;
        batch.sampled_tokens  = &res.sampled_tokens;
        batch.token_histories = &token_histories_;
        batch.sampled_log_p   = &sampled_lp;
        batch.sampled_log_q   = &sampled_lq;
        batch.cum_log_p       = &cum_log_p_;
        batch.log_weights     = &log_w_;
        batch.logits          = optional_logits_host;

        std::vector<float> ext_f32(N, 0.0f);
        ext_potential_fn_(batch, ext_f32.data());
        for (uint32_t i = 0u; i < N; ++i) {
            const double ep = std::isnan(ext_f32[i])
                ? -std::numeric_limits<double>::infinity()
                : static_cast<double>(ext_f32[i]);
            res.ext_log_psi[i] = ep;
            res.delta_log_w[i] += ep;
            cum_log_psi_[i]    += ep;
        }
    }

    // Update unnormalized log-weights since last resample checkpoint.
    bool has_dead = false;
    for (uint32_t i = 0u; i < N; ++i) {
        if (!std::isfinite(log_w_[i]) || !std::isfinite(res.delta_log_w[i])) {
            log_w_[i] = -std::numeric_limits<double>::infinity();
            has_dead  = true;
        } else {
            log_w_[i] += res.delta_log_w[i];
        }
    }

    // Exact running Feynman-Kac log Z normalizing-constant estimator.
    const double lse       = log_sum_exp(log_w_.data(), N);
    const bool   any_alive = std::isfinite(lse);
    const double log_z_now = any_alive
        ? (log_z_checkpoint_ + lse - std::log(static_cast<double>(N)))
        : -std::numeric_limits<double>::infinity();

    std::vector<double> norm_w(N, 0.0);
    const double ess_now = compute_ess(log_w_.data(), N, norm_w.data());

    // Adaptive ESS resampling trigger.
    bool do_resample = false;
    if (any_alive && N > 1u) {
        if (cfg_.ess_threshold >= 1.0) {
            do_resample = true;
        } else if (cfg_.ess_threshold > 0.0 && ess_now < cfg_.ess_threshold * static_cast<double>(N)) {
            do_resample = true;
        } else if (cfg_.resample_on_dead && has_dead) {
            do_resample = true;
        }
    }

    if (do_resample) {
        log_z_checkpoint_ = log_z_now;
        const double u0 = deterministic_u01(cfg_.seed, 0x52455341504C4531ull, step_);
        std::vector<uint32_t> counts;
        systematic_resample_counts(norm_w.data(), N, u0, counts);
        res.resample_plan = build_minimal_copy_plan(counts, &seq_ids_, ess_now);

        // Apply disjoint in-place clones (dst sets and src sets are strictly disjoint!).
        for (const SmcCloneOp& op : res.resample_plan.clones) {
            const size_t dst = static_cast<size_t>(op.dst_particle);
            const size_t src = static_cast<size_t>(op.src_particle);
            token_histories_[dst] = token_histories_[src];
            cum_log_p_[dst]       = cum_log_p_[src];
            cum_log_psi_[dst]     = cum_log_psi_[src];
        }
        std::fill(log_w_.begin(), log_w_.end(), 0.0);
        resample_count_ += 1u;
        total_clones_   += static_cast<uint64_t>(res.resample_plan.num_clones);
    } else {
        res.resample_plan.resampled     = false;
        res.resample_plan.ess_before    = ess_now;
        res.resample_plan.num_survivors = static_cast<int>(N);
        res.resample_plan.num_clones    = 0;
        res.resample_plan.ancestors.resize(N);
        std::iota(res.resample_plan.ancestors.begin(), res.resample_plan.ancestors.end(), 0);
    }

    res.ess_before_resample = ess_now;
    res.log_z               = log_z_now;
    res.log_weights_after   = log_w_;

    ess_sum_            += ess_now;
    min_ess_             = (step_ == 0u) ? ess_now : std::min(min_ess_, ess_now);
    total_gpu_twist_ms_ += gpu_twist_ms;
    step_               += 1u;
    return res;
}

SmcStepResult SmcController::step_from_logits_cpu(const float* logits,
                                                  uint32_t vocab_size,
                                                  const uint32_t* cand_ids) {
    std::vector<SmcTwistOut> tw;
    compute_twist_cpu(logits, cfg_.num_particles, vocab_size, step_, tw, cand_ids);
    return step_from_twist_out(tw.data(), logits, vocab_size, 0.0);
}

SmcStepResult SmcController::step_from_logits_gpu(id queue,
                                                  id logits_buf, size_t logits_off,
                                                  uint32_t vocab_size,
                                                  id cand_ids_buf, size_t cand_ids_off,
                                                  const float* optional_logits_host) {
    std::vector<SmcTwistOut> tw;
    double ms = 0.0;
    if (!run_twist_gpu(queue, logits_buf, logits_off, cfg_.num_particles, vocab_size,
                       step_, tw, cand_ids_buf, cand_ids_off, &ms)) {
        return SmcStepResult{};
    }
    return step_from_twist_out(tw.data(), optional_logits_host, vocab_size, ms);
}

SmcStepResult SmcController::step_with_log_increments(const int* sampled_tokens,
                                                      const double* delta_log_w,
                                                      const double* sampled_log_p,
                                                      const double* sampled_log_q) {
    const uint32_t N = cfg_.num_particles;
    // Preserve full FP64 delta_log_w precision without FP32 truncation by applying exact FP64 path.
    SmcStepResult res{};
    res.step = step_;
    res.sampled_tokens.resize(N, 0);
    res.argmax_tokens.resize(N, 0);
    res.delta_log_w.assign(N, 0.0);
    res.ext_log_psi.assign(N, 0.0);

    std::vector<float> lp_f(N, 0.0f), lq_f(N, 0.0f);
    for (uint32_t i = 0u; i < N; ++i) {
        const int tok = sampled_tokens ? sampled_tokens[i] : 0;
        res.sampled_tokens[i] = tok;
        res.argmax_tokens[i]  = tok;
        token_histories_[i].push_back(tok);
        const double raw_lp  = sampled_log_p ? sampled_log_p[i] : 0.0;
        const double raw_lq  = sampled_log_q ? sampled_log_q[i] : 0.0;
        const double raw_dlw = delta_log_w ? delta_log_w[i] : 0.0;
        const double lp  = std::isnan(raw_lp)  ? -std::numeric_limits<double>::infinity() : raw_lp;
        const double lq  = std::isnan(raw_lq)  ? -std::numeric_limits<double>::infinity() : raw_lq;
        const double dlw = std::isnan(raw_dlw) ? -std::numeric_limits<double>::infinity() : raw_dlw;
        lp_f[i] = static_cast<float>(lp);
        lq_f[i] = static_cast<float>(lq);
        cum_log_p_[i] = (std::isfinite(cum_log_p_[i]) && std::isfinite(lp))
            ? (cum_log_p_[i] + lp)
            : -std::numeric_limits<double>::infinity();
        cum_log_psi_[i] = (std::isfinite(cum_log_psi_[i]) && std::isfinite(dlw))
            ? (cum_log_psi_[i] + dlw)
            : -std::numeric_limits<double>::infinity();
        res.delta_log_w[i] = dlw;
    }

    if (ext_potential_fn_) {
        SmcParticleBatch batch{};
        batch.step            = step_;
        batch.num_particles   = N;
        batch.vocab_size      = 0u;
        batch.seq_ids         = &seq_ids_;
        batch.sampled_tokens  = &res.sampled_tokens;
        batch.token_histories = &token_histories_;
        batch.sampled_log_p   = &lp_f;
        batch.sampled_log_q   = &lq_f;
        batch.cum_log_p       = &cum_log_p_;
        batch.log_weights     = &log_w_;
        batch.logits          = nullptr;

        std::vector<float> ext_f32(N, 0.0f);
        ext_potential_fn_(batch, ext_f32.data());
        for (uint32_t i = 0u; i < N; ++i) {
            const double ep = std::isnan(ext_f32[i])
                ? -std::numeric_limits<double>::infinity()
                : static_cast<double>(ext_f32[i]);
            res.ext_log_psi[i] = ep;
            res.delta_log_w[i] += ep;
            cum_log_psi_[i]    += ep;
        }
    }

    bool has_dead = false;
    for (uint32_t i = 0u; i < N; ++i) {
        if (!std::isfinite(log_w_[i]) || !std::isfinite(res.delta_log_w[i])) {
            log_w_[i] = -std::numeric_limits<double>::infinity();
            has_dead  = true;
        } else {
            log_w_[i] += res.delta_log_w[i];
        }
    }

    const double lse       = log_sum_exp(log_w_.data(), N);
    const bool   any_alive = std::isfinite(lse);
    const double log_z_now = any_alive
        ? (log_z_checkpoint_ + lse - std::log(static_cast<double>(N)))
        : -std::numeric_limits<double>::infinity();

    std::vector<double> norm_w(N, 0.0);
    const double ess_now = compute_ess(log_w_.data(), N, norm_w.data());

    bool do_resample = false;
    if (any_alive && N > 1u) {
        if (cfg_.ess_threshold >= 1.0) {
            do_resample = true;
        } else if (cfg_.ess_threshold > 0.0 && ess_now < cfg_.ess_threshold * static_cast<double>(N)) {
            do_resample = true;
        } else if (cfg_.resample_on_dead && has_dead) {
            do_resample = true;
        }
    }

    if (do_resample) {
        log_z_checkpoint_ = log_z_now;
        const double u0 = deterministic_u01(cfg_.seed, 0x52455341504C4531ull, step_);
        std::vector<uint32_t> counts;
        systematic_resample_counts(norm_w.data(), N, u0, counts);
        res.resample_plan = build_minimal_copy_plan(counts, &seq_ids_, ess_now);

        for (const SmcCloneOp& op : res.resample_plan.clones) {
            const size_t dst = static_cast<size_t>(op.dst_particle);
            const size_t src = static_cast<size_t>(op.src_particle);
            token_histories_[dst] = token_histories_[src];
            cum_log_p_[dst]       = cum_log_p_[src];
            cum_log_psi_[dst]     = cum_log_psi_[src];
        }
        std::fill(log_w_.begin(), log_w_.end(), 0.0);
        resample_count_ += 1u;
        total_clones_   += static_cast<uint64_t>(res.resample_plan.num_clones);
    } else {
        res.resample_plan.resampled     = false;
        res.resample_plan.ess_before    = ess_now;
        res.resample_plan.num_survivors = static_cast<int>(N);
        res.resample_plan.num_clones    = 0;
        res.resample_plan.ancestors.resize(N);
        std::iota(res.resample_plan.ancestors.begin(), res.resample_plan.ancestors.end(), 0);
    }

    res.ess_before_resample = ess_now;
    res.log_z               = log_z_now;
    res.log_weights_after   = log_w_;

    ess_sum_ += ess_now;
    min_ess_  = (step_ == 0u) ? ess_now : std::min(min_ess_, ess_now);
    step_    += 1u;
    return res;
}

// ============================================================================
// State, Normalizing Constant & Final Trajectory Selection
// ============================================================================

double SmcController::ess() const noexcept {
    return compute_ess(log_w_.data(), cfg_.num_particles, nullptr);
}

double SmcController::log_z() const noexcept {
    const double lse = log_sum_exp(log_w_.data(), cfg_.num_particles);
    if (!std::isfinite(lse)) return -std::numeric_limits<double>::infinity();
    return log_z_checkpoint_ + lse - std::log(static_cast<double>(cfg_.num_particles));
}

std::vector<double> SmcController::normalized_weights() const {
    std::vector<double> nw(cfg_.num_particles, 0.0);
    (void)compute_ess(log_w_.data(), cfg_.num_particles, nw.data());
    return nw;
}

int SmcController::best_particle_map() const noexcept {
    const uint32_t N = cfg_.num_particles;
    if (N == 0u) return 0;
    int best = 0;
    double best_score = cum_log_p_[0] + cum_log_psi_[0];
    for (uint32_t i = 1u; i < N; ++i) {
        const double sc = cum_log_p_[i] + cum_log_psi_[i];
        if (std::isfinite(sc) && (!std::isfinite(best_score) || sc > best_score)) {
            best_score = sc;
            best = static_cast<int>(i);
        }
    }
    return best;
}

int SmcController::sample_final_particle() const noexcept {
    const uint32_t N = cfg_.num_particles;
    if (N <= 1u) return 0;
    const std::vector<double> nw = normalized_weights();
    const double u = deterministic_u01(cfg_.seed, 0x46494E414C534D43ull, step_);
    uint32_t last_pos = N - 1u;
    while (last_pos > 0u && !(std::isfinite(nw[last_pos]) && nw[last_pos] > 0.0)) --last_pos;
    double cdf = 0.0;
    for (uint32_t i = 0u; i < last_pos; ++i) {
        cdf += nw[i];
        if (u < cdf) return static_cast<int>(i);
    }
    return static_cast<int>(last_pos);
}

SmcStats SmcController::stats() const noexcept {
    SmcStats s{};
    s.steps              = step_;
    s.resample_count     = resample_count_;
    s.total_clones       = total_clones_;
    s.mean_ess           = (step_ > 0u) ? (ess_sum_ / static_cast<double>(step_)) : static_cast<double>(cfg_.num_particles);
    s.min_ess            = min_ess_;
    s.log_z              = log_z();
    s.total_gpu_twist_ms = total_gpu_twist_ms_;
    return s;
}

} // namespace mi
