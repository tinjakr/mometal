// GPU tests: shader compilation, then Metal kernels against FP64 CPU references.
// Built by CMake and run by ctest with the shader directory as its argument. No model weights.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "metal_include.hpp"
#include "mometal_fc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                               \
            return false;                                                              \
        }                                                                              \
    } while (0)

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float f16_to_f32(uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

std::string read_text_file(const std::string& path) {
    try {
        return mi::read_metal_source_with_includes(path);
    } catch (...) {
        return {};
    }
}

id<MTLLibrary> compile_metal_file(id<MTLDevice> dev, const std::string& path, bool use_m31,
                                  double& out_ms, std::string& out_err) {
    const std::string src = read_text_file(path);
    if (src.empty()) {
        out_err = "Failed to read file: " + path;
        return nil;
    }
    NSString* ns_src = [[NSString alloc] initWithBytes:src.data()
                                                length:src.size()
                                              encoding:NSUTF8StringEncoding];
    if (!ns_src) {
        out_err = "Invalid UTF-8 in: " + path;
        return nil;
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
    if (use_m31) {
        if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        } else {
            opts.languageVersion = MTLLanguageVersion3_0;
        }
    } else {
        opts.languageVersion = MTLLanguageVersion3_0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
    out_ms = elapsed_ms(t0);
    if (!lib) {
        out_err = err ? std::string([[err localizedDescription] UTF8String]) : "unknown compile error";
        return nil;
    }
    return lib;
}

id<MTLFunction> make_fn(id<MTLLibrary> lib, const char* fn_name,
                        MTLFunctionConstantValues* fcv = nil) {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    NSError* err = nil;
    id<MTLFunction> fn = (fcv != nil)
        ? [lib newFunctionWithName:name constantValues:fcv error:&err]
        : [lib newFunctionWithName:name];
    if ((!fn || fn.functionConstantsDictionary.count > 0) && fcv == nil) {
        MTLFunctionConstantValues* empty = [MTLFunctionConstantValues new];
        fn = [lib newFunctionWithName:name constantValues:empty error:&err];
    }
    if (!fn) {
        std::fprintf(stderr, "  [FAIL] Function '%s' not found: %s\n", fn_name,
                     err ? [[err localizedDescription] UTF8String] : "nil");
        return nil;
    }
    return fn;
}

bool shader_validation_on() {
    const char* v = std::getenv("MTL_SHADER_VALIDATION");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name,
                                     MTLFunctionConstantValues* fcv = nil) {
    id<MTLFunction> fn = make_fn(lib, fn_name, fcv);
    if (!fn) return nil;
    NSError* err = nil;
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.label = fn.name;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
    if (!pso) {
        std::fprintf(stderr, "  [FAIL] PSO '%s' failed: %s\n", fn_name,
                     err ? [[err localizedDescription] UTF8String] : "nil");
        return nil;
    }
    return pso;
}

// Function constant values for offline tfc/tfc_gdn.metal kernels.
MTLFunctionConstantValues* make_gdn_fcv(uint32_t Hk, uint32_t Hv, uint32_t Dv) {
    MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
    [fcv setConstantValue:&Hk type:MTLDataTypeUInt atIndex:mi::fc::FC_GDN_HK];
    [fcv setConstantValue:&Hv type:MTLDataTypeUInt atIndex:mi::fc::FC_GDN_HV];
    [fcv setConstantValue:&Dv type:MTLDataTypeUInt atIndex:mi::fc::FC_HEAD_DIM];
    return fcv;
}

MTLFunctionConstantValues* make_uattn_fcv(uint32_t head_dim, uint32_t gqa_ratio, uint32_t kv_quant) {
    MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
    [fcv setConstantValue:&head_dim type:MTLDataTypeUInt atIndex:20];
    [fcv setConstantValue:&gqa_ratio type:MTLDataTypeUInt atIndex:21];
    [fcv setConstantValue:&kv_quant type:MTLDataTypeUInt atIndex:22];
    return fcv;
}

MTLFunctionConstantValues* make_uattn_p2_fcv(uint32_t head_dim) {
    MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
    [fcv setConstantValue:&head_dim type:MTLDataTypeUInt atIndex:20];
    return fcv;
}

// ============================================================================
// Mirrors of the shader parameter structs in shaders/mometal_abi.h, qwen38.metal and dflash.metal
// ============================================================================
enum UnifiedAttnFlags : uint32_t {
    UATTN_FLAG_HAS_GATE        = 1u << 0,
    UATTN_FLAG_OUT_F16         = 1u << 1,
    UATTN_FLAG_Q_HALF_H8       = 1u << 2,
    UATTN_FLAG_PAGE_COUNTS     = 1u << 3,
    UATTN_FLAG_Q_F16           = 1u << 4,
    UATTN_FLAG_QUEST_PER_QBLOCK = 1u << 5
};

struct UnifiedAttnParams {
    uint32_t Q_batch;
    uint32_t kv_len;
    uint32_t q_start_pos;
    uint32_t num_splits;
    float    scale_log2;
    uint32_t window_size;
    uint32_t sink_tokens;
    uint32_t ring_capacity;
    uint32_t mask_mode;
    uint32_t mask_base_pos;
    uint32_t min_q_pos;
    uint32_t max_q_pos;
    uint32_t use_page_table;
    uint32_t num_active_pages;
    uint32_t page_table_stride;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t flags;
    uint32_t pad0;
};

struct GdnWyParams {
    uint32_t M;
    uint32_t Hk;
    uint32_t Hv;
    uint32_t Dk;
    uint32_t Dv;
    uint32_t num_chunks;
    uint32_t sr_salt;
    uint32_t flags;
};

struct GdnTreeWyParams {
    uint32_t M;
    uint32_t Hk;
    uint32_t Hv;
    uint32_t Dk;
    uint32_t Dv;
    uint32_t v_stride;
    uint32_t v_offset;
    uint32_t slot_base;
    uint32_t out_base;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t  parent[8];
    uint32_t mask[8];
};

struct GdnTreeWyCommitParams {
    uint32_t len;
    uint32_t Hk;
    uint32_t Hv;
    uint32_t Dk;
    uint32_t Dv;
    uint32_t k_slot_base;
    uint32_t u_slot_base;
    uint32_t sr_salt;
    uint16_t path[192];
};

struct DFlashKernelProjConvParams {
    uint32_t M;
    uint32_t D;
    uint32_t group_size;
    uint32_t G;
    uint32_t aligned_q4;
    uint32_t _pad;
};

struct DFlashQkvFusedParams {
    uint32_t M;
    uint32_t K_in;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t N_v;
    uint32_t tiles_q;
    uint32_t tiles_k;
    uint32_t tiles_v;
    uint32_t aligned_mask;
    uint32_t _pad;
};

struct QmmSkNormParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t add_residual;
    uint32_t sk;
    float    eps;
};

struct DualNormParams {
    uint32_t M;
    uint32_t D;
    float    eps;
};

struct QmmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t add_residual;
};

struct ArgmaxOut {
    uint32_t idx;
    float    val;
};

// Packs FP32 KV [kv_len, Hkv, D=256] in a KV_QUANT mode (0 = FP16, 1 = KV8, 2 = KV4)
// and returns the dequantized values as FP64, computed as unified_load_kv_tile computes them.
struct QuantKvPack {
    std::vector<uint8_t>  bytes;
    std::vector<uint16_t> sb_half2; // [kv_len * Hkv * 4 * 2] halfs (scale, bias)
    std::vector<double>   deq;      // [kv_len * Hkv * 256] dequantized FP64
};

QuantKvPack pack_kv_d256(const std::vector<float>& src, uint32_t kv_len, uint32_t Hkv, uint32_t kv_quant) {
    constexpr uint32_t D = 256u;
    QuantKvPack out;
    const size_t n_heads_tot = static_cast<size_t>(kv_len) * Hkv;
    out.deq.resize(n_heads_tot * D);

    if (kv_quant == 0u) {
        out.bytes.resize(n_heads_tot * D * 2u);
        out.sb_half2.resize(8u, 0u); // not read in FP16 mode, but the buffer must not be empty
        uint16_t* dst = reinterpret_cast<uint16_t*>(out.bytes.data());
        for (size_t i = 0; i < n_heads_tot * D; ++i) {
            const uint16_t h = f32_to_f16(src[i]);
            dst[i] = h;
            out.deq[i] = static_cast<double>(f16_to_f32(h));
        }
    } else if (kv_quant == 1u) {
        out.bytes.resize(n_heads_tot * D);
        out.sb_half2.resize(n_heads_tot * 4u * 2u);
        for (size_t h = 0; h < n_heads_tot; ++h) {
            for (uint32_t g = 0; g < 4u; ++g) {
                const size_t base = h * D + g * 64u;
                float mn = src[base], mx = src[base];
                for (uint32_t d = 1; d < 64u; ++d) {
                    mn = std::min(mn, src[base + d]);
                    mx = std::max(mx, src[base + d]);
                }
                const float sc_f = std::max((mx - mn) / 255.0f, 1e-6f);
                const uint16_t sc_h = f32_to_f16(sc_f);
                const uint16_t bi_h = f32_to_f16(mn);
                out.sb_half2[(h * 4u + g) * 2u + 0u] = sc_h;
                out.sb_half2[(h * 4u + g) * 2u + 1u] = bi_h;
                const float sc = f16_to_f32(sc_h);
                const float bi = f16_to_f32(bi_h);
                for (uint32_t d = 0; d < 64u; ++d) {
                    int q = static_cast<int>(std::lround((src[base + d] - bi) / sc));
                    q = std::clamp(q, 0, 255);
                    out.bytes[base + d] = static_cast<uint8_t>(q);
                    // Mirrors fma(half(q), hs, hb) in the shader.
                    const float val = f16_to_f32(f32_to_f16(static_cast<float>(q) * sc + bi));
                    out.deq[base + d] = static_cast<double>(val);
                }
            }
        }
    } else {
        // KV4: 32 bytes per 64-dim group. Byte j (0..31) holds dim j in its low nibble and dim j + 32 in its high one.
        out.bytes.resize(n_heads_tot * 128u);
        out.sb_half2.resize(n_heads_tot * 4u * 2u);
        for (size_t h = 0; h < n_heads_tot; ++h) {
            for (uint32_t g = 0; g < 4u; ++g) {
                const size_t base = h * D + g * 64u;
                float mn = src[base], mx = src[base];
                for (uint32_t d = 1; d < 64u; ++d) {
                    mn = std::min(mn, src[base + d]);
                    mx = std::max(mx, src[base + d]);
                }
                const float sc_f = std::max((mx - mn) / 15.0f, 1e-6f);
                const uint16_t sc_h = f32_to_f16(sc_f);
                const uint16_t bi_h = f32_to_f16(mn);
                out.sb_half2[(h * 4u + g) * 2u + 0u] = sc_h;
                out.sb_half2[(h * 4u + g) * 2u + 1u] = bi_h;
                const float sc = f16_to_f32(sc_h);
                const float bi = f16_to_f32(bi_h);
                uint8_t q64[64];
                for (uint32_t d = 0; d < 64u; ++d) {
                    int q = static_cast<int>(std::lround((src[base + d] - bi) / sc));
                    q = std::clamp(q, 0, 15);
                    q64[d] = static_cast<uint8_t>(q);
                    const float val = f16_to_f32(f32_to_f16(static_cast<float>(q) * sc + bi));
                    out.deq[base + d] = static_cast<double>(val);
                }
                uint8_t* dst_g = out.bytes.data() + h * 128u + g * 32u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    dst_g[j] = static_cast<uint8_t>((q64[j] & 0x0Fu) | ((q64[j + 32u] & 0x0Fu) << 4u));
                }
            }
        }
    }
    return out;
}

// FP64 attention reference for UnifiedAttnParams: causal mask, tree DAG mask or Quest page table.
std::vector<double> cpu_unified_attn_ref(
    const std::vector<float>& Q,
    const std::vector<double>& K_deq,
    const std::vector<double>& V_deq,
    const std::vector<float>& Z_gate,
    const UnifiedAttnParams& p,
    const std::vector<uint32_t>& dag_masks,
    const std::vector<uint32_t>& page_table,
    const std::vector<uint32_t>& page_counts
) {
    const uint32_t M = p.Q_batch;
    const uint32_t Hq = p.num_q_heads;
    const uint32_t Hkv = p.num_kv_heads;
    const uint32_t D = p.head_dim;
    const uint32_t gqa = Hq / Hkv;
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));

    std::vector<double> out(static_cast<size_t>(M) * Hq * D, 0.0);

    auto mask_allows = [&](uint32_t qt, uint32_t kv_pos) -> bool {
        if (p.mask_mode == 1u) {
            const uint32_t q_max_kv = dag_masks[qt * 8u + 0u];
            if (kv_pos > q_max_kv) return false;
            if (kv_pos >= p.mask_base_pos) {
                const uint32_t rel = kv_pos - p.mask_base_pos;
                if (rel >= 192u) return false;
                const uint32_t word = dag_masks[qt * 8u + 2u + (rel >> 5u)];
                if (((word >> (rel & 31u)) & 1u) == 0u) return false;
            }
            return true;
        }
        return kv_pos <= (p.q_start_pos + qt);
    };

    for (uint32_t qt = 0; qt < M; ++qt) {
        for (uint32_t qh = 0; qh < Hq; ++qh) {
            const uint32_t kv_h = qh / gqa;
            std::vector<uint32_t> cand_kv;
            if (p.use_page_table == 1u) {
                const uint32_t np = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u)
                    ? page_counts[kv_h] : p.num_active_pages;
                for (uint32_t pi = 0; pi < np; ++pi) {
                    const uint32_t pg = page_table[kv_h * p.page_table_stride + pi];
                    for (uint32_t off = 0; off < 32u; ++off) {
                        const uint32_t pos = pg * 32u + off;
                        if (pos < p.kv_len && mask_allows(qt, pos)) cand_kv.push_back(pos);
                    }
                }
            } else {
                for (uint32_t pos = 0; pos < p.kv_len; ++pos) {
                    if (mask_allows(qt, pos)) cand_kv.push_back(pos);
                }
            }
            if (cand_kv.empty()) continue;

            const size_t q_base = (static_cast<size_t>(qt) * Hq + qh) * D;
            std::vector<double> logits(cand_kv.size());
            double mx = -1e300;
            for (size_t i = 0; i < cand_kv.size(); ++i) {
                const size_t k_base = (static_cast<size_t>(cand_kv[i]) * Hkv + kv_h) * D;
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += static_cast<double>(Q[q_base + d]) * K_deq[k_base + d];
                }
                logits[i] = dot * scale;
                mx = std::max(mx, logits[i]);
            }
            double sum_w = 0.0;
            std::vector<double> w(cand_kv.size());
            for (size_t i = 0; i < cand_kv.size(); ++i) {
                w[i] = std::exp(logits[i] - mx);
                sum_w += w[i];
            }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < cand_kv.size(); ++i) {
                    const size_t v_base = (static_cast<size_t>(cand_kv[i]) * Hkv + kv_h) * D;
                    acc += (w[i] / sum_w) * V_deq[v_base + d];
                }
                if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                    acc *= sigmoid_f64(static_cast<double>(Z_gate[q_base + d]));
                }
                out[q_base + d] = acc;
            }
        }
    }
    return out;
}

// A random Q4_AFFINE_G64 matrix [N, K] (K % 64 == 0) and its weights in FP64.
struct Q4MatrixPack {
    std::vector<uint32_t> W; // [N * (K/8)]
    std::vector<uint16_t> S; // [N * (K/64)] BF16
    std::vector<uint16_t> B; // [N * (K/64)] BF16
    std::vector<double>   W_f64; // [N * K]
};

Q4MatrixPack make_q4_matrix(uint32_t N, uint32_t K, std::mt19937& rng) {
    Q4MatrixPack out;
    const uint32_t KW = K / 8u;
    const uint32_t KG = K / 64u;
    out.W.assign(static_cast<size_t>(N) * KW, 0u);
    out.S.resize(static_cast<size_t>(N) * KG);
    out.B.resize(static_cast<size_t>(N) * KG);
    out.W_f64.resize(static_cast<size_t>(N) * K);

    std::uniform_real_distribution<float> sc_dist(0.01f, 0.08f);
    std::uniform_real_distribution<float> bi_dist(-0.4f, 0.4f);

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < KG; ++g) {
            const uint16_t sh = f32_to_bf16(sc_dist(rng));
            const uint16_t bh = f32_to_bf16(bi_dist(rng));
            out.S[static_cast<size_t>(n) * KG + g] = sh;
            out.B[static_cast<size_t>(n) * KG + g] = bh;
            const double sc = static_cast<double>(bf16_to_f32(sh));
            const double bi = static_cast<double>(bf16_to_f32(bh));
            for (uint32_t j = 0; j < 64u; ++j) {
                const uint32_t k = g * 64u + j;
                const uint32_t q = rng() & 15u;
                out.W[static_cast<size_t>(n) * KW + (k >> 3u)] |= (q << ((k & 7u) * 4u));
                out.W_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(q) * sc + bi;
            }
        }
    }
    return out;
}

// ============================================================================
// Compile the .metal files (MTLMathModeRelaxed), specialize kernels, reload pipelines from an MTLBinaryArchive
// ============================================================================
bool test_compile_all_and_binary_archive(
    id<MTLDevice> dev,
    id<MTLCommandQueue> q,
    const std::string& shader_dir,
    __strong id<MTLLibrary>& lib_common,
    __strong id<MTLLibrary>& lib_uattn,
    __strong id<MTLLibrary>& lib_qwen38,
    __strong id<MTLLibrary>& lib_dflash,
    __strong id<MTLLibrary>& lib_tfc_gdn
) {
    const bool has_apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
    struct ShaderSpec {
        const char* filename;
        bool use_m31;
    };
    const ShaderSpec specs[8] = {
        {"common.metal",       false},
        {"unified_attn.metal", false},
        {"qwen38.metal",       false},
        {"dflash.metal",       false},
        {"vision.metal",       false},
        {"vision.metal",       true},
        {"inkling2.metal",     false},
        {"tfc/tfc_gdn.metal",  false},
    };
    id<MTLLibrary> libs[8] = {nil, nil, nil, nil, nil, nil, nil, nil};
    for (int i = 0; i < 8; ++i) {
        if (specs[i].use_m31 && !has_apple9) continue;
        double ms = 0.0;
        std::string err;
        libs[i] = compile_metal_file(dev, shader_dir + "/" + specs[i].filename, specs[i].use_m31, ms, err);
        CHECK(libs[i] != nil, "Compile failed for %s (%s): %s",
              specs[i].filename, specs[i].use_m31 ? "m3.1" : "m3.0", err.c_str());
        std::printf("    compile %-18s (%s, MTLMathModeRelaxed): OK (%.1f ms)\n",
                    specs[i].filename, specs[i].use_m31 ? "m3.1" : "m3.0", ms);
    }
    lib_common  = libs[0];
    lib_uattn   = libs[1];
    lib_qwen38  = libs[2];
    lib_dflash  = libs[3];
    lib_tfc_gdn = libs[7];

    // The function-constant specializations of vision.metal (Metal 3.0 and 3.1) and inkling2.metal must compile.
    {
        for (int vi = 4; vi <= 5; ++vi) {
            if (vi == 5 && !has_apple9) continue;
            id<MTLLibrary> vlib = libs[vi];
            for (uint32_t act = 0u; act <= 2u; ++act) {
                MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
                [fcv setConstantValue:&act type:MTLDataTypeUInt atIndex:0];
                id<MTLComputePipelineState> pso = make_pso(dev, vlib, "vis_bf16_gemm_f16x", fcv);
                CHECK(pso != nil, "Failed to specialize vision vis_bf16_gemm_f16x (vi=%d, act=%u)", vi, act);
            }
            for (int add_pos = 0; add_pos <= 1; ++add_pos) {
                MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
                bool b = (add_pos != 0);
                [fcv setConstantValue:&b type:MTLDataTypeBool atIndex:1];
                id<MTLComputePipelineState> pso = make_pso(dev, vlib, "vis_layernorm_f16_unified", fcv);
                CHECK(pso != nil, "Failed to specialize vision vis_layernorm_f16_unified (vi=%d, pos=%d)", vi, add_pos);
                if (add_pos != 0) continue;

                // LayerNorm against an FP64 reference. The kernel reduces each row twice through threadgroup
                // memory, the mean and then the variance, so the rows are run several times: a simdgroup that
                // reads the mean after another one has stored its variance sum gives a row that is far off.
                const uint32_t M = 4096u, D = 1152u;
                struct { uint32_t M, D; float eps; } np{M, D, 1e-6f};
                id<MTLBuffer> bx = [dev newBufferWithLength:static_cast<size_t>(M) * D * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bw = [dev newBufferWithLength:D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bb = [dev newBufferWithLength:D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo = [dev newBufferWithLength:static_cast<size_t>(M) * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                float* x = static_cast<float*>([bx contents]);
                uint16_t* w = static_cast<uint16_t*>([bw contents]);
                uint16_t* bias = static_cast<uint16_t*>([bb contents]);
                for (uint32_t d = 0; d < D; ++d) { w[d] = 0x3F80u; bias[d] = 0u; } // BF16 1.0 and 0.0
                uint64_t rng = 0x9E3779B97F4A7C15ull;
                std::vector<double> mean(M), inv_std(M);
                for (uint32_t r = 0; r < M; ++r) {
                    const float offset = 3.0f + static_cast<float>(r % 7u);
                    double s = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                        const float v = offset + (static_cast<float>((rng >> 40) & 0xFFFFu) / 65535.0f - 0.5f) * 2.0f;
                        x[static_cast<size_t>(r) * D + d] = v;
                        s += v;
                    }
                    mean[r] = s / D;
                    double var = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        const double diff = x[static_cast<size_t>(r) * D + d] - mean[r];
                        var += diff * diff;
                    }
                    inv_std[r] = 1.0 / std::sqrt(var / D + static_cast<double>(np.eps));
                }
                id<MTLCommandQueue> vq = q;
                for (int rep = 0; rep < 8; ++rep) {
                    id<MTLCommandBuffer> cb = [vq commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    bind_buffers(enc, {bx, bw, bb, bo});
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const uint16_t* out = static_cast<const uint16_t*>([bo contents]);
                    uint32_t bad_rows = 0u;
                    double worst = 0.0;
                    for (uint32_t r = 0; r < M; ++r) {
                        double row_err = 0.0;
                        for (uint32_t d = 0; d < D; ++d) {
                            const uint32_t bits = static_cast<uint32_t>(out[static_cast<size_t>(r) * D + d]) << 16;
                            float got;
                            std::memcpy(&got, &bits, sizeof(got));
                            const double want = (x[static_cast<size_t>(r) * D + d] - mean[r]) * inv_std[r];
                            row_err = std::max(row_err, std::abs(static_cast<double>(got) - want));
                        }
                        // BF16 keeps 8 significant bits; |want| stays under 2, so rounding is below 0.01.
                        if (!(row_err <= 0.02)) ++bad_rows;
                        worst = std::max(worst, row_err);
                    }
                    CHECK(bad_rows == 0u, "vis_layernorm_f16_unified (vi=%d): %u of %u rows differ from the FP64 reference "
                          "(worst error %.4f, pass %d)", vi, bad_rows, M, worst, rep);
                }
            }
        }
        id<MTLLibrary> ilib = libs[6];
        for (int flg = 0; flg <= 1; ++flg) {
            bool b = (flg != 0);
            MTLFunctionConstantValues* fcv0 = [MTLFunctionConstantValues new];
            [fcv0 setConstantValue:&b type:MTLDataTypeBool atIndex:0];
            CHECK(make_pso(dev, ilib, "inkling_attn_res_unified", fcv0) != nil,
                  "Failed to specialize inkling_attn_res_unified (norm1=%d)", flg);

            MTLFunctionConstantValues* fcv1 = [MTLFunctionConstantValues new];
            [fcv1 setConstantValue:&b type:MTLDataTypeBool atIndex:1];
            CHECK(make_pso(dev, ilib, "inkling_sconv_unified", fcv1) != nil,
                  "Failed to specialize inkling_sconv_unified (dyn=%d)", flg);

            MTLFunctionConstantValues* fcv2 = [MTLFunctionConstantValues new];
            [fcv2 setConstantValue:&b type:MTLDataTypeBool atIndex:2];
            id<MTLComputePipelineState> pso_qa = make_pso(dev, ilib, "inkling_quant_act_unified", fcv2);
            CHECK(pso_qa != nil, "Failed to specialize inkling_quant_act_unified (mxfp8=%d)", flg);
            if (b) {
                CHECK([pso_qa staticThreadgroupMemoryLength] == 0u,
                      "inkling_quant_act_unified (mxfp8) leaked SRAM: %zu B",
                      [pso_qa staticThreadgroupMemoryLength]);
            }
            CHECK(make_pso(dev, ilib, "inkling_moe_w13_swiglu_unified", fcv2) != nil,
                  "Failed to specialize inkling_moe_w13_swiglu_unified (mxfp8=%d)", flg);
            CHECK(make_pso(dev, ilib, "inkling_moe_w2_combine_unified", fcv2) != nil,
                  "Failed to specialize inkling_moe_w2_combine_unified (mxfp8=%d)", flg);
            CHECK(make_pso(dev, ilib, "inkling_moe_w13_grouped_unified", fcv2) != nil,
                  "Failed to specialize inkling_moe_w13_grouped_unified (mxfp8=%d)", flg);
            CHECK(make_pso(dev, ilib, "inkling_moe_w2_grouped_unified", fcv2) != nil,
                  "Failed to specialize inkling_moe_w2_grouped_unified (mxfp8=%d)", flg);
        }
        std::printf("    vision.metal and inkling2.metal function-constant specializations: OK (10+14 PSOs verified); vis_layernorm parity vs FP64: OK\n");
    }

    // Serialize 3 pipelines to an MTLBinaryArchive file.
    NSString* archive_path = [NSTemporaryDirectory() stringByAppendingPathComponent:
        [NSString stringWithFormat:@"mometal_test_pso_archive_%d.metallib", (int)[[NSProcessInfo processInfo] processIdentifier]]];
    [[NSFileManager defaultManager] removeItemAtPath:archive_path error:nil];
    NSURL* archive_url = [NSURL fileURLWithPath:archive_path];

    MTLBinaryArchiveDescriptor* cold_bdesc = [MTLBinaryArchiveDescriptor new];
    cold_bdesc.url = nil;
    NSError* err = nil;
    id<MTLBinaryArchive> cold_arch = [dev newBinaryArchiveWithDescriptor:cold_bdesc error:&err];
    CHECK(cold_arch != nil, "Failed to create in-memory MTLBinaryArchive: %s",
          err ? [[err localizedDescription] UTF8String] : "nil");

    id<MTLFunction> fns[3] = {
        make_fn(lib_uattn,   "mometal_unified_attn_p1_2d_bq48", make_uattn_fcv(256u, 6u, 0u)),
        make_fn(lib_uattn,   "mometal_unified_attn_p1_m1_reg",  make_uattn_fcv(256u, 6u, 0u)),
        make_fn(lib_tfc_gdn, "tfc_gdn_tree_wy_verify_m8",       make_gdn_fcv(2u, 6u, 128u)),
    };
    for (int i = 0; i < 3; ++i) {
        CHECK(fns[i] != nil, "Failed to specialize archive test function %d", i);
        MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fns[i];
        BOOL added = [cold_arch addComputePipelineFunctionsWithDescriptor:desc error:&err];
        CHECK(added, "addComputePipelineFunctionsWithDescriptor[%d] failed: %s", i,
              err ? [[err localizedDescription] UTF8String] : "nil");
    }

    BOOL serialized = [cold_arch serializeToURL:archive_url error:&err];
    CHECK(serialized, "MTLBinaryArchive serializeToURL failed: %s",
          err ? [[err localizedDescription] UTF8String] : "nil");

    // Reload from disk. With MTLPipelineOptionFailOnBinaryArchiveMiss, all 3 pipelines must come from the archive.
    MTLBinaryArchiveDescriptor* warm_bdesc = [MTLBinaryArchiveDescriptor new];
    warm_bdesc.url = archive_url;
    id<MTLBinaryArchive> warm_arch = [dev newBinaryArchiveWithDescriptor:warm_bdesc error:&err];
    CHECK(warm_arch != nil, "Failed to reload serialized MTLBinaryArchive: %s",
          err ? [[err localizedDescription] UTF8String] : "nil");

    const auto t_warm = std::chrono::steady_clock::now();
    if (!shader_validation_on()) {
        for (int i = 0; i < 3; ++i) {
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fns[i];
            desc.label = fns[i].name;
            desc.binaryArchives = @[warm_arch];
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                              reflection:nil
                                                                                   error:&err];
            CHECK(pso != nil, "MTLBinaryArchive warm hit MISSED for fn[%d]: %s", i,
                  err ? [[err localizedDescription] UTF8String] : "nil");
        }
    }
    const double warm_ms = elapsed_ms(t_warm);
    [[NSFileManager defaultManager] removeItemAtPath:archive_path error:nil];

    std::printf("    MTLBinaryArchive warm reload: 3/3 strict hits (FailOnBinaryArchiveMiss) in %.2f ms\n", warm_ms);
    return true;
}

// ============================================================================
// mometal_unified_attn_p1_2d_bq48 (M=4, 8; KV16/KV8/KV4; causal/tree/Quest; sharp logits)
// ============================================================================
bool test_unified_attn_p1_2d_bq48(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_common) {
    constexpr uint32_t D = 256u;
    constexpr uint32_t Hkv = 2u;
    constexpr uint32_t GQA = 6u;
    constexpr uint32_t Hq = Hkv * GQA;
    constexpr uint32_t KV_LEN = 128u; // 4 pages x 32 tokens (8 BK=16 tiles)
    const float scale_log2 = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;

    id<MTLComputePipelineState> pso_p2 = make_pso(dev, lib_common, "mometal_unified_attn_combine_p2",
                                                  make_uattn_p2_fcv(D));
    CHECK(pso_p2 != nil, "Failed to build mometal_unified_attn_combine_p2");

    std::mt19937 rng(202601u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> K_f32(KV_LEN * Hkv * D), V_f32(KV_LEN * Hkv * D);
    for (float& x : K_f32) x = nd(rng);
    for (float& x : V_f32) x = nd(rng);

    // DAG masks for mask_mode = 1: an 8-node tree that is not in DFS order,
    // parent[8] = {-1, 0, 0, 1, 2, 1, 4, 3}, anchored at mask_base_pos = KV_LEN - 8 = 120.
    const int32_t tree_par[8] = {-1, 0, 0, 1, 2, 1, 4, 3};
    const uint32_t tree_base = KV_LEN - 8u;
    std::vector<uint32_t> dag_masks(8u * 8u, 0u);
    uint32_t anc_bits[8]{};
    uint32_t tree_depth[8]{};
    for (uint32_t u = 0; u < 8u; ++u) {
        if (tree_par[u] < 0) {
            anc_bits[u] = 1u << u;
            tree_depth[u] = 0u;
        } else {
            anc_bits[u] = anc_bits[tree_par[u]] | (1u << u);
            tree_depth[u] = tree_depth[tree_par[u]] + 1u;
        }
        dag_masks[u * 8u + 0u] = tree_base + u;
        dag_masks[u * 8u + 1u] = tree_base + tree_depth[u];
        dag_masks[u * 8u + 2u] = anc_bits[u];
    }

    // Quest page table over 4 pages: kv_h = 0 keeps {0, 2, 3}, kv_h = 1 keeps {1, 3}.
    constexpr uint32_t PT_STRIDE = 4u;
    std::vector<uint32_t> page_table(Hkv * PT_STRIDE, 0u);
    page_table[0 * PT_STRIDE + 0] = 0u;
    page_table[0 * PT_STRIDE + 1] = 2u;
    page_table[0 * PT_STRIDE + 2] = 3u;
    page_table[1 * PT_STRIDE + 0] = 1u;
    page_table[1 * PT_STRIDE + 1] = 3u;
    std::vector<uint32_t> page_counts = {3u, 2u};

    id<MTLBuffer> buf_dag = [dev newBufferWithBytes:dag_masks.data() length:dag_masks.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_pt  = [dev newBufferWithBytes:page_table.data() length:page_table.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_pc  = [dev newBufferWithBytes:page_counts.data() length:page_counts.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];

    double worst_err = 0.0;
    NSUInteger max_sram = 0;

    for (uint32_t kvq = 0u; kvq < 3u; ++kvq) {
        id<MTLComputePipelineState> pso_p1 = make_pso(
            dev, lib_common, "mometal_unified_attn_p1_2d_bq48", make_uattn_fcv(D, GQA, kvq));
        CHECK(pso_p1 != nil, "Failed to specialize p1_2d_bq48 for kv_quant=%u", kvq);
        const NSUInteger sram = pso_p1.staticThreadgroupMemoryLength;
        max_sram = std::max(max_sram, sram);
        if (!shader_validation_on()) {
            CHECK(sram <= 16384u, "p1_2d_bq48 static SRAM %lu B > 16,384 B (kvq=%u)",
                  static_cast<unsigned long>(sram), kvq);
        }

        const QuantKvPack kp = pack_kv_d256(K_f32, KV_LEN, Hkv, kvq);
        const QuantKvPack vp = pack_kv_d256(V_f32, KV_LEN, Hkv, kvq);
        id<MTLBuffer> buf_k  = [dev newBufferWithBytes:kp.bytes.data() length:kp.bytes.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_v  = [dev newBufferWithBytes:vp.bytes.data() length:vp.bytes.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_ks = [dev newBufferWithBytes:kp.sb_half2.data() length:kp.sb_half2.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_vs = [dev newBufferWithBytes:vp.sb_half2.data() length:vp.sb_half2.size() * 2 options:MTLResourceStorageModeShared];

        struct CaseCfg {
            const char* label;
            uint32_t M;
            uint32_t mask_mode;
            uint32_t use_pt;
            uint32_t splits;
            bool sharp;
        };
        const CaseCfg cases[4] = {
            {"M4_causal_s2_sharp", 4u, 0u, 0u, 2u, true},
            {"M8_causal_s1_sharp", 8u, 0u, 0u, 1u, true},
            {"M8_tree_s2",         8u, 1u, 0u, 2u, false},
            {"M8_quest_s2",        8u, 0u, 1u, 2u, false},
        };

        for (const auto& c : cases) {
            std::vector<float> Q_f32(c.M * Hq * D);
            for (float& x : Q_f32) x = nd(rng);
            if (c.sharp) {
                // Align one query head per token with a key (token 73 or 115) to make a sharp logit peak,
                // so that the lazy softmax rescaling (rmax > mp + 4.0) runs.
                for (uint32_t qt = 0; qt < c.M; ++qt) {
                    const uint32_t qh = (qt * 3u) % Hq;
                    const uint32_t kv_h = qh / GQA;
                    const uint32_t target_tok = (qt == 0u) ? 73u : 115u;
                    for (uint32_t d = 0; d < D; ++d) {
                        Q_f32[(qt * Hq + qh) * D + d] =
                            3.0f * static_cast<float>(kp.deq[(target_tok * Hkv + kv_h) * D + d]);
                    }
                }
            }
            std::vector<float> Z_f32(c.M * Hq * D);
            for (float& x : Z_f32) x = nd(rng);

            UnifiedAttnParams p{};
            p.Q_batch = c.M;
            p.kv_len = KV_LEN;
            p.q_start_pos = KV_LEN - c.M;
            p.num_splits = c.splits;
            p.scale_log2 = scale_log2;
            p.mask_mode = c.mask_mode;
            p.mask_base_pos = tree_base;
            p.min_q_pos = p.q_start_pos;
            p.max_q_pos = KV_LEN - 1u;
            p.use_page_table = c.use_pt;
            p.num_active_pages = 3u;
            p.page_table_stride = PT_STRIDE;
            p.num_q_heads = Hq;
            p.num_kv_heads = Hkv;
            p.head_dim = D;
            p.flags = (c.use_pt ? UATTN_FLAG_PAGE_COUNTS : 0u) | UATTN_FLAG_HAS_GATE;

            id<MTLBuffer> buf_q = [dev newBufferWithBytes:Q_f32.data() length:Q_f32.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_z = [dev newBufferWithBytes:Z_f32.data() length:Z_f32.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_out = [dev newBufferWithLength:static_cast<size_t>(c.M) * Hq * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_part_o = (c.splits > 1u)
                ? [dev newBufferWithLength:static_cast<size_t>(c.M) * Hq * c.splits * D * 2 options:MTLResourceStorageModeShared]
                : buf_out;
            id<MTLBuffer> buf_part_lse = [dev newBufferWithLength:static_cast<size_t>(c.M) * Hq * c.splits * 4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_p1];
            bind_buffers(enc, {buf_q, buf_k, buf_v, buf_ks, buf_vs, buf_z, buf_part_o, buf_part_lse});
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            bind_buffers(enc, {buf_dag, buf_pt, buf_pc, buf_dummy, buf_dummy}, 9);
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(c.M * GQA, 48u), Hkv, c.splits)
                threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];

            if (c.splits > 1u) {
                [enc setComputePipelineState:pso_p2];
                bind_buffers(enc, {buf_part_o, buf_part_lse, buf_z, buf_out});
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, c.M, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "p1_2d_bq48 CB failed (kvq=%u %s)", kvq, c.label);

            const std::vector<double> ref = cpu_unified_attn_ref(
                Q_f32, kp.deq, vp.deq, Z_f32, p, dag_masks, page_table, page_counts);
            const float* got = reinterpret_cast<const float*>(buf_out.contents);
            double max_err = 0.0;
            uint32_t nans = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(got[i])) { ++nans; continue; }
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
            }
            worst_err = std::max(worst_err, max_err);
            CHECK(nans == 0u, "p1_2d_bq48 produced %u NaNs (kvq=%u %s)", nans, kvq, c.label);
            CHECK(max_err < 2e-3, "p1_2d_bq48 max_err=%.3e >= 2e-3 (kvq=%u %s)", max_err, kvq, c.label);
        }
    }

    std::printf("    mometal_unified_attn_p1_2d_bq48 (12 configs: KV16/8/4 x M4/8 x causal/tree/Quest/sharp): worst_max_err=%.3e (<2e-3), SRAM=%lu B (<=16384 B), 0 NaNs\n",
                worst_err, static_cast<unsigned long>(max_sram));
    return true;
}

// ============================================================================
// mometal_unified_attn_p1_m1_reg (M=1, KV16/KV8/KV4) against an FP64 CPU reference
// ============================================================================
bool test_unified_attn_p1_m1_reg(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_common) {
    constexpr uint32_t D = 256u;
    constexpr uint32_t Hkv = 2u;
    constexpr uint32_t GQA = 6u;
    constexpr uint32_t Hq = Hkv * GQA;
    constexpr uint32_t KV_LEN = 144u; // 9 BK=16 tiles
    const float scale_log2 = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;

    id<MTLComputePipelineState> pso_p2 = make_pso(dev, lib_common, "mometal_unified_attn_combine_p2",
                                                  make_uattn_p2_fcv(D));
    CHECK(pso_p2 != nil, "Failed to build combine_p2");

    std::mt19937 rng(303601u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> K_f32(KV_LEN * Hkv * D), V_f32(KV_LEN * Hkv * D);
    for (float& x : K_f32) x = nd(rng);
    for (float& x : V_f32) x = nd(rng);
    std::vector<float> Q_f32(Hq * D), Z_f32(Hq * D);
    for (float& x : Q_f32) x = nd(rng);
    for (float& x : Z_f32) x = nd(rng);

    id<MTLBuffer> buf_dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    const std::vector<uint32_t> empty_u32;

    double worst_err = 0.0;
    NSUInteger max_sram = 0;

    for (uint32_t kvq = 0u; kvq < 3u; ++kvq) {
        id<MTLComputePipelineState> pso_m1 = make_pso(
            dev, lib_common, "mometal_unified_attn_p1_m1_reg", make_uattn_fcv(D, GQA, kvq));
        CHECK(pso_m1 != nil, "Failed to specialize p1_m1_reg for kvq=%u", kvq);
        max_sram = std::max(max_sram, pso_m1.staticThreadgroupMemoryLength);
        if (!shader_validation_on()) {
            CHECK(pso_m1.staticThreadgroupMemoryLength <= 10240u,
                  "p1_m1_reg SRAM %lu B > 10,240 B (3 TGs/core cap)",
                  static_cast<unsigned long>(pso_m1.staticThreadgroupMemoryLength));
        }

        const QuantKvPack kp = pack_kv_d256(K_f32, KV_LEN, Hkv, kvq);
        const QuantKvPack vp = pack_kv_d256(V_f32, KV_LEN, Hkv, kvq);

        // Align query head 2 with key token 107 to make a sharp logit peak.
        std::vector<float> Q_cur = Q_f32;
        for (uint32_t d = 0; d < D; ++d) {
            Q_cur[2u * D + d] = 3.2f * static_cast<float>(kp.deq[(107u * Hkv + 0u) * D + d]);
        }

        id<MTLBuffer> buf_q  = [dev newBufferWithBytes:Q_cur.data() length:Q_cur.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_z  = [dev newBufferWithBytes:Z_f32.data() length:Z_f32.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_k  = [dev newBufferWithBytes:kp.bytes.data() length:kp.bytes.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_v  = [dev newBufferWithBytes:vp.bytes.data() length:vp.bytes.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_ks = [dev newBufferWithBytes:kp.sb_half2.data() length:kp.sb_half2.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_vs = [dev newBufferWithBytes:vp.sb_half2.data() length:vp.sb_half2.size() * 2 options:MTLResourceStorageModeShared];

        const uint32_t split_list[2] = {1u, 4u};
        for (uint32_t splits : split_list) {
            UnifiedAttnParams p{};
            p.Q_batch = 1u;
            p.kv_len = KV_LEN;
            p.q_start_pos = KV_LEN - 1u;
            p.num_splits = splits;
            p.scale_log2 = scale_log2;
            p.mask_mode = 0u;
            p.min_q_pos = p.q_start_pos;
            p.max_q_pos = KV_LEN - 1u;
            p.num_q_heads = Hq;
            p.num_kv_heads = Hkv;
            p.head_dim = D;
            p.flags = UATTN_FLAG_HAS_GATE;

            id<MTLBuffer> buf_out = [dev newBufferWithLength:Hq * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_part_o = (splits > 1u)
                ? [dev newBufferWithLength:Hq * splits * D * 2 options:MTLResourceStorageModeShared]
                : buf_out;
            id<MTLBuffer> buf_part_lse = [dev newBufferWithLength:Hq * splits * 4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_m1];
            bind_buffers(enc, {buf_q, buf_k, buf_v, buf_ks, buf_vs, buf_z, buf_part_o, buf_part_lse});
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            bind_buffers(enc, {buf_dummy, buf_dummy, buf_dummy, buf_dummy, buf_dummy}, 9);
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(GQA, 8u), Hkv, splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (splits > 1u) {
                [enc setComputePipelineState:pso_p2];
                bind_buffers(enc, {buf_part_o, buf_part_lse, buf_z, buf_out});
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "p1_m1_reg CB failed (kvq=%u s=%u)", kvq, splits);

            const std::vector<double> ref = cpu_unified_attn_ref(
                Q_cur, kp.deq, vp.deq, Z_f32, p, empty_u32, empty_u32, empty_u32);
            const float* got = reinterpret_cast<const float*>(buf_out.contents);
            double max_err = 0.0;
            uint32_t nans = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(got[i])) { ++nans; continue; }
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
            }
            worst_err = std::max(worst_err, max_err);
            CHECK(nans == 0u, "p1_m1_reg produced %u NaNs (kvq=%u s=%u)", nans, kvq, splits);
            CHECK(max_err < 1e-3, "p1_m1_reg max_err=%.3e >= 1e-3 (kvq=%u s=%u)", max_err, kvq, splits);
        }
    }

    std::printf("    mometal_unified_attn_p1_m1_reg (KV16/8/4 x splits={1,4} + gate + sharp): worst_max_err=%.3e (<1e-3), SRAM=%lu B, 0 NaNs\n",
                worst_err, static_cast<unsigned long>(max_sram));
    return true;
}

// ============================================================================
// Generated chunkwise WY factor + recurrence (M=128, colinear keys with beta=1.9, g=0)
// ============================================================================
bool test_gdn_wy_chunk_prefill_m128(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_tfc_gdn) {
    constexpr uint32_t M = 128u;
    constexpr uint32_t Hk = 2u;
    constexpr uint32_t Hv = 6u;
    constexpr uint32_t Dk = 128u;
    constexpr uint32_t Dv = 128u;
    constexpr uint32_t NUM_CHUNKS = 2u;

    MTLFunctionConstantValues* fcv = make_gdn_fcv(Hk, Hv, Dv);
    id<MTLComputePipelineState> pso_fac = make_pso(dev, lib_tfc_gdn, "tfc_gdn_wy_factor_f16", fcv);
    id<MTLComputePipelineState> pso_rec = make_pso(dev, lib_tfc_gdn, "tfc_gdn_wy_recurrence_f16_bf16", fcv);
    CHECK(pso_fac != nil && pso_rec != nil, "Failed to build GDN WY chunk PSOs");
    if (!shader_validation_on()) {
        CHECK(pso_fac.staticThreadgroupMemoryLength <= 16384u && pso_rec.staticThreadgroupMemoryLength <= 16384u,
              "GDN WY chunk SRAM exceeded 16 KiB: fac=%lu rec=%lu",
              static_cast<unsigned long>(pso_fac.staticThreadgroupMemoryLength),
              static_cast<unsigned long>(pso_rec.staticThreadgroupMemoryLength));
    }

    std::mt19937 rng(404601u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> g_dist(0.85f, 0.995f);
    std::uniform_real_distribution<float> b_dist(0.15f, 1.35f);

    std::vector<uint16_t> q_h(M * Hk * Dk), k_h(M * Hk * Dk), v_h(M * Hv * Dv);
    std::vector<float> g_f(M * Hv), beta_f(M * Hv);
    std::vector<uint16_t> st_in(Hv * Dv * Dk);

    for (uint16_t& s : st_in) s = f32_to_bf16(0.1f * nd(rng));

    // One unit vector per key head. The nearly colinear keys with beta = 1.9 are built from it.
    std::vector<float> colin_k(Hk * Dk);
    for (uint32_t hk = 0; hk < Hk; ++hk) {
        double nrm = 0.0;
        for (uint32_t d = 0; d < Dk; ++d) {
            colin_k[hk * Dk + d] = nd(rng);
            nrm += colin_k[hk * Dk + d] * colin_k[hk * Dk + d];
        }
        nrm = std::sqrt(nrm);
        for (uint32_t d = 0; d < Dk; ++d) colin_k[hk * Dk + d] /= static_cast<float>(nrm);
    }

    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t hk = 0; hk < Hk; ++hk) {
            std::vector<float> kv(Dk), qv(Dk);
            double kn = 0.0, qn = 0.0;
            const bool adv = (hk == 0u && t >= 16u && t < 32u) || (hk == 1u && t >= 70u && t < 86u);
            for (uint32_t d = 0; d < Dk; ++d) {
                kv[d] = adv ? (colin_k[hk * Dk + d] + 0.04f * nd(rng)) : nd(rng);
                qv[d] = nd(rng);
                kn += kv[d] * kv[d];
                qn += qv[d] * qv[d];
            }
            const float inv_k = 1.0f / static_cast<float>(std::sqrt(kn));
            const float inv_q = (1.0f / std::sqrt(static_cast<float>(Dk))) / static_cast<float>(std::sqrt(qn));
            for (uint32_t d = 0; d < Dk; ++d) {
                k_h[(t * Hk + hk) * Dk + d] = f32_to_f16(kv[d] * inv_k);
                q_h[(t * Hk + hk) * Dk + d] = f32_to_f16(qv[d] * inv_q);
            }
        }
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            const uint32_t hk = hv / (Hv / Hk);
            const bool adv = (hk == 0u && t >= 16u && t < 32u) || (hk == 1u && t >= 70u && t < 86u);
            g_f[t * Hv + hv] = ((t == 40u && hv == 0u) || (t == 96u && hv == 4u)) ? 0.0f : g_dist(rng);
            beta_f[t * Hv + hv] = adv ? 1.90f : b_dist(rng);
            for (uint32_t d = 0; d < Dv; ++d) {
                v_h[(t * Hv + hv) * Dv + d] = f32_to_f16(0.5f * nd(rng));
            }
        }
    }

    GdnWyParams p{};
    p.M = M; p.Hk = Hk; p.Hv = Hv; p.Dk = Dk; p.Dv = Dv;
    p.num_chunks = NUM_CHUNKS; p.sr_salt = 17u; p.flags = 0u;

    id<MTLBuffer> b_q = [dev newBufferWithBytes:q_h.data() length:q_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_k = [dev newBufferWithBytes:k_h.data() length:k_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_v = [dev newBufferWithBytes:v_h.data() length:v_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_g = [dev newBufferWithBytes:g_f.data() length:g_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_b = [dev newBufferWithBytes:beta_f.data() length:beta_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_W = [dev newBufferWithLength:static_cast<size_t>(NUM_CHUNKS) * Hv * 64u * Dk * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_Ut = [dev newBufferWithLength:static_cast<size_t>(NUM_CHUNKS) * Hv * 64u * Dv * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_M = [dev newBufferWithLength:static_cast<size_t>(NUM_CHUNKS) * Hv * 64u * 64u * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dec = [dev newBufferWithLength:static_cast<size_t>(NUM_CHUNKS) * Hv * 132u * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_sin = [dev newBufferWithBytes:st_in.data() length:st_in.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_yout = [dev newBufferWithLength:static_cast<size_t>(M) * Hv * Dv * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_sout = [dev newBufferWithLength:static_cast<size_t>(Hv) * Dv * Dk * 2 options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_fac];
    bind_buffers(enc, {b_q, b_k, b_v, b_g, b_b, b_W, b_Ut, b_M, b_dec});
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(Hv, NUM_CHUNKS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:pso_rec];
    bind_buffers(enc, {b_q, b_k, b_W, b_Ut, b_M, b_dec, b_sin, b_yout, b_sout});
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(Dv, 32u), Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "GDN WY chunk CB failed");

    // Serial FP64 reference across M = 128 tokens
    std::vector<double> y_ref(M * Hv * Dv, 0.0);
    std::vector<double> s_ref(Hv * Dv * Dk, 0.0);
    for (uint32_t hv = 0; hv < Hv; ++hv) {
        const uint32_t hk = hv / (Hv / Hk);
        std::vector<double> S(Dv * Dk);
        for (uint32_t i = 0; i < Dv * Dk; ++i) {
            S[i] = static_cast<double>(bf16_to_f32(st_in[hv * Dv * Dk + i]));
        }
        std::vector<double> kt(Dk), qt(Dk), vt(Dv), u(Dv);
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t d = 0; d < Dk; ++d) {
                kt[d] = static_cast<double>(f16_to_f32(k_h[(t * Hk + hk) * Dk + d]));
                qt[d] = static_cast<double>(f16_to_f32(q_h[(t * Hk + hk) * Dk + d]));
            }
            for (uint32_t d = 0; d < Dv; ++d) {
                vt[d] = static_cast<double>(f16_to_f32(v_h[(t * Hv + hv) * Dv + d]));
            }
            const double gt = static_cast<double>(g_f[t * Hv + hv]);
            const double bt = static_cast<double>(beta_f[t * Hv + hv]);
            for (uint32_t r = 0; r < Dv; ++r) {
                double sk = 0.0;
                for (uint32_t c = 0; c < Dk; ++c) {
                    S[r * Dk + c] *= gt;
                    sk += S[r * Dk + c] * kt[c];
                }
                u[r] = bt * (vt[r] - sk);
                double yv = 0.0;
                for (uint32_t c = 0; c < Dk; ++c) {
                    S[r * Dk + c] += u[r] * kt[c];
                    yv += S[r * Dk + c] * qt[c];
                }
                y_ref[(t * Hv + hv) * Dv + r] = yv;
            }
        }
        std::copy(S.begin(), S.end(), s_ref.begin() + hv * Dv * Dk);
    }

    const uint16_t* got_y = reinterpret_cast<const uint16_t*>(b_yout.contents);
    const uint16_t* got_s = reinterpret_cast<const uint16_t*>(b_sout.contents);

    double sq_err_y = 0.0, sq_ref_y = 0.0;
    uint32_t nans_y = 0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const float v = f16_to_f32(got_y[i]);
        if (!std::isfinite(v)) { ++nans_y; continue; }
        const double d = static_cast<double>(v) - y_ref[i];
        sq_err_y += d * d;
        sq_ref_y += y_ref[i] * y_ref[i];
    }
    const double rel_rmse_y = std::sqrt(sq_err_y / std::max(sq_ref_y, 1e-12));

    double sq_err_s = 0.0, sq_ref_s = 0.0;
    uint32_t nans_s = 0;
    for (size_t i = 0; i < s_ref.size(); ++i) {
        const float v = bf16_to_f32(got_s[i]);
        if (!std::isfinite(v)) { ++nans_s; continue; }
        const double d = static_cast<double>(v) - s_ref[i];
        sq_err_s += d * d;
        sq_ref_s += s_ref[i] * s_ref[i];
    }
    const double rel_rmse_s = std::sqrt(sq_err_s / std::max(sq_ref_s, 1e-12));

    CHECK(nans_y == 0u && nans_s == 0u, "GDN WY chunk produced NaNs: y=%u s=%u", nans_y, nans_s);
    CHECK(rel_rmse_y < 1e-3, "GDN WY chunk y_out relRMSE=%.3e >= 1e-3", rel_rmse_y);
    CHECK(rel_rmse_s < 4e-3, "GDN WY chunk BF16 state_out relRMSE=%.3e >= 4e-3", rel_rmse_s);

    // The mean of state_out over 16 stochastic-rounding salts must be within 1e-3 relative RMSE of the FP64 reference.
    std::vector<double> avg_s(s_ref.size(), 0.0);
    constexpr int K_AVG = 16;
    for (int k = 0; k < K_AVG; ++k) {
        p.sr_salt = 500u + static_cast<uint32_t>(k);
        id<MTLCommandBuffer> cbk = [q commandBuffer];
        id<MTLComputeCommandEncoder> enck = [cbk computeCommandEncoder];
        [enck setComputePipelineState:pso_rec];
        bind_buffers(enck, {b_q, b_k, b_W, b_Ut, b_M, b_dec, b_sin, b_yout, b_sout});
        [enck setBytes:&p length:sizeof(p) atIndex:9];
        [enck dispatchThreadgroups:MTLSizeMake(ceil_div(Dv, 32u), Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enck endEncoding];
        [cbk commit];
        [cbk waitUntilCompleted];
        const uint16_t* gs = reinterpret_cast<const uint16_t*>(b_sout.contents);
        for (size_t i = 0; i < avg_s.size(); ++i) avg_s[i] += static_cast<double>(bf16_to_f32(gs[i]));
    }
    double sq_ae = 0.0;
    for (size_t i = 0; i < avg_s.size(); ++i) {
        const double d = (avg_s[i] / K_AVG) - s_ref[i];
        sq_ae += d * d;
    }
    const double sr_mean_rmse = std::sqrt(sq_ae / std::max(sq_ref_s, 1e-12));
    CHECK(sr_mean_rmse < 1e-3, "GDN WY chunk 16-salt SR mean state_out relRMSE=%.3e >= 1e-3", sr_mean_rmse);

    std::printf("    generated gdn_wy_chunk (M=128, colinear beta=1.9, g=0 resets): y_relRMSE=%.3e (<1e-3), state_bf16=%.3e (16-salt SR mean=%.3e <1e-3), 0 NaNs\n",
                rel_rmse_y, rel_rmse_s, sr_mean_rmse);
    return true;
}

// ============================================================================
// Defect #50: Production tfc_gdn_tree_wy_verify_m8 + generated Tree-WY commit
// ============================================================================
bool test_gdn_tree_wy_verify_and_commit(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_qwen38, id<MTLLibrary> lib_tfc_gdn) {
    (void)lib_qwen38;
    constexpr uint32_t M = 8u;
    constexpr uint32_t Hk = 2u;
    constexpr uint32_t Hv = 6u;
    constexpr uint32_t Dk = 128u;
    constexpr uint32_t Dv = 128u;

    id<MTLComputePipelineState> pso_ver = make_pso(dev, lib_tfc_gdn, "tfc_gdn_tree_wy_verify_m8", make_gdn_fcv(Hk, Hv, Dv));
    id<MTLComputePipelineState> pso_com = make_pso(dev, lib_tfc_gdn, "tfc_gdn_tree_wy_commit", make_gdn_fcv(Hk, Hv, Dv));
    CHECK(pso_ver != nil && pso_com != nil, "Failed to build production TFC GDN tree WY PSOs");
    // A tree that is not in DFS order. Paths: 0->1->3->7, 0->2->4->6, 0->1->5.
    const int32_t par[8] = {-1, 0, 0, 1, 2, 1, 4, 3};

    std::mt19937 rng(505601u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> g_dist(0.80f, 0.99f);
    std::uniform_real_distribution<float> b_dist(0.20f, 1.40f);

    std::vector<float> q_f(M * Hk * Dk), k_f(M * Hk * Dk), v_f(M * Hv * Dv);
    std::vector<float> g_f(M * Hv), beta_f(M * Hv);
    std::vector<uint16_t> st_in(Hv * Dv * Dk);
    for (uint16_t& s : st_in) s = f32_to_bf16(0.15f * nd(rng));

    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t hk = 0; hk < Hk; ++hk) {
            double kn = 0.0, qn = 0.0;
            for (uint32_t d = 0; d < Dk; ++d) {
                k_f[(t * Hk + hk) * Dk + d] = nd(rng);
                q_f[(t * Hk + hk) * Dk + d] = nd(rng);
                kn += k_f[(t * Hk + hk) * Dk + d] * k_f[(t * Hk + hk) * Dk + d];
                qn += q_f[(t * Hk + hk) * Dk + d] * q_f[(t * Hk + hk) * Dk + d];
            }
            const float ik = 1.0f / static_cast<float>(std::sqrt(kn));
            const float iq = (1.0f / std::sqrt(static_cast<float>(Dk))) / static_cast<float>(std::sqrt(qn));
            for (uint32_t d = 0; d < Dk; ++d) {
                k_f[(t * Hk + hk) * Dk + d] *= ik;
                q_f[(t * Hk + hk) * Dk + d] *= iq;
            }
        }
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            // g = 0 resets the state at node 3 (hv 0..2) and at node 2 (hv 3..5).
            const bool reset = (t == 3u && hv < 3u) || (t == 2u && hv >= 3u);
            g_f[t * Hv + hv] = reset ? 0.0f : g_dist(rng);
            beta_f[t * Hv + hv] = (t == 1u || t == 3u || t == 7u) ? 1.85f : b_dist(rng);
            for (uint32_t d = 0; d < Dv; ++d) {
                v_f[(t * Hv + hv) * Dv + d] = 0.6f * nd(rng);
            }
        }
    }

    GdnTreeWyParams vp{};
    vp.M = M; vp.Hk = Hk; vp.Hv = Hv; vp.Dk = Dk; vp.Dv = Dv;
    vp.v_stride = Hv * Dv; vp.v_offset = 0u; vp.slot_base = 0u; vp.out_base = 0u;
    for (uint32_t i = 0; i < 8u; ++i) { vp.parent[i] = par[i]; vp.mask[i] = 0u; } // mask 0: the kernel builds it

    id<MTLBuffer> b_q = [dev newBufferWithBytes:q_f.data() length:q_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_k = [dev newBufferWithBytes:k_f.data() length:k_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_v = [dev newBufferWithBytes:v_f.data() length:v_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_g = [dev newBufferWithBytes:g_f.data() length:g_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_b = [dev newBufferWithBytes:beta_f.data() length:beta_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_sin = [dev newBufferWithBytes:st_in.data() length:st_in.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y = [dev newBufferWithLength:M * Hv * Dv * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_u = [dev newBufferWithLength:M * Hv * Dv * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_gam = [dev newBufferWithLength:M * Hv * 8 options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_ver];
    bind_buffers(enc, {b_q, b_k, b_v, b_g, b_b, b_sin, b_y, b_u, b_gam});
    [enc setBytes:&vp length:sizeof(vp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(Dv, 32u), Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "gdn_tree_wy_verify_m8 CB failed");

    // FP64 reference: the tree recurrence, node by node
    std::vector<std::vector<double>> node_S(M, std::vector<double>(Hv * Dv * Dk, 0.0));
    std::vector<double> y_ref(M * Hv * Dv, 0.0);
    for (uint32_t u = 0; u < M; ++u) {
        const int32_t pu = par[u];
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            const uint32_t hk = hv / (Hv / Hk);
            const double gt = static_cast<double>(g_f[u * Hv + hv]);
            const double bt = static_cast<double>(beta_f[u * Hv + hv]);
            for (uint32_t r = 0; r < Dv; ++r) {
                double sk = 0.0;
                for (uint32_t c = 0; c < Dk; ++c) {
                    const size_t sidx = (hv * Dv + r) * Dk + c;
                    const double s_prev = (pu < 0)
                        ? static_cast<double>(bf16_to_f32(st_in[sidx]))
                        : node_S[static_cast<size_t>(pu)][sidx];
                    const double s_dec = gt * s_prev;
                    node_S[u][sidx] = s_dec;
                    sk += s_dec * static_cast<double>(k_f[(u * Hk + hk) * Dk + c]);
                }
                const double uv = bt * (static_cast<double>(v_f[(u * Hv + hv) * Dv + r]) - sk);
                double yv = 0.0;
                for (uint32_t c = 0; c < Dk; ++c) {
                    const size_t sidx = (hv * Dv + r) * Dk + c;
                    node_S[u][sidx] += uv * static_cast<double>(k_f[(u * Hk + hk) * Dk + c]);
                    yv += node_S[u][sidx] * static_cast<double>(q_f[(u * Hk + hk) * Dk + c]);
                }
                y_ref[(u * Hv + hv) * Dv + r] = yv;
            }
        }
    }

    const float* got_y = reinterpret_cast<const float*>(b_y.contents);
    double sq_ey = 0.0, sq_ry = 0.0;
    uint32_t nans_y = 0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        if (!std::isfinite(got_y[i])) { ++nans_y; continue; }
        const double d = static_cast<double>(got_y[i]) - y_ref[i];
        sq_ey += d * d;
        sq_ry += y_ref[i] * y_ref[i];
    }
    const double rel_rmse_y = std::sqrt(sq_ey / std::max(sq_ry, 1e-12));
    CHECK(nans_y == 0u, "gdn_tree_wy_verify_m8 produced %u NaNs", nans_y);
    CHECK(rel_rmse_y < 1e-3, "gdn_tree_wy_verify_m8 y_out relRMSE=%.3e >= 1e-3", rel_rmse_y);

    // The generated commit on both length-4 paths, one of them in place (state_in == state_out).
    const uint16_t paths[2][4] = {
        {0, 1, 3, 7}, // g=0 at node 3 for hv 0..2
        {0, 2, 4, 6}, // g=0 at node 2 for hv 3..5
    };
    double worst_commit_rmse = 0.0;
    for (int pi = 0; pi < 2; ++pi) {
        // pi == 1 commits in place (state_in == state_out); pi == 0 writes to a separate buffer.
        id<MTLBuffer> b_sc = [dev newBufferWithBytes:st_in.data() length:st_in.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_so = (pi == 1)
            ? b_sc
            : [dev newBufferWithLength:st_in.size() * 2 options:MTLResourceStorageModeShared];

        GdnTreeWyCommitParams cp{};
        cp.len = 4u; cp.Hk = Hk; cp.Hv = Hv; cp.Dk = Dk; cp.Dv = Dv;
        cp.k_slot_base = 0u; cp.u_slot_base = 0u; cp.sr_salt = 101u + static_cast<uint32_t>(pi);
        for (int r = 0; r < 4; ++r) cp.path[r] = paths[pi][r];

        id<MTLCommandBuffer> cbc = [q commandBuffer];
        id<MTLComputeCommandEncoder> encc = [cbc computeCommandEncoder];
        [encc setComputePipelineState:pso_com];
        bind_buffers(encc, {b_k, b_u, b_gam, b_sc, b_so});
        [encc setBytes:&cp length:sizeof(cp) atIndex:5];
        [encc dispatchThreadgroups:MTLSizeMake(ceil_div(Dv, 32u), Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encc endEncoding];
        [cbc commit];
        [cbc waitUntilCompleted];
        CHECK(cbc.status == MTLCommandBufferStatusCompleted, "gdn_tree_wy_commit CB failed (path %d)", pi);

        const uint16_t leaf = paths[pi][3];
        const uint16_t* got_s = reinterpret_cast<const uint16_t*>(b_so.contents);
        double sq_e = 0.0, sq_r = 0.0;
        uint32_t nans_s = 0;
        for (size_t i = 0; i < node_S[leaf].size(); ++i) {
            const float v = bf16_to_f32(got_s[i]);
            if (!std::isfinite(v)) { ++nans_s; continue; }
            const double d = static_cast<double>(v) - node_S[leaf][i];
            sq_e += d * d;
            sq_r += node_S[leaf][i] * node_S[leaf][i];
        }
        // state_out is BF16 with stochastic rounding, so a single draw gets the looser 4e-3 bound.
        const double rmse = std::sqrt(sq_e / std::max(sq_r, 1e-12));
        worst_commit_rmse = std::max(worst_commit_rmse, rmse);
        CHECK(nans_s == 0u, "gdn_tree_wy_commit produced %u NaNs (path %d)", nans_s, pi);
        CHECK(rmse < 4e-3, "gdn_tree_wy_commit BF16 relRMSE=%.3e >= 4e-3 (path %d)", rmse, pi);

        // The mean over 16 stochastic-rounding salts must be within 1e-3 relative RMSE of the FP64 reference.
        if (pi == 0) {
            std::vector<double> avg_s(node_S[leaf].size(), 0.0);
            constexpr int K_AVG = 16;
            for (int k = 0; k < K_AVG; ++k) {
                cp.sr_salt = 1000u + static_cast<uint32_t>(k);
                id<MTLCommandBuffer> cbk = [q commandBuffer];
                id<MTLComputeCommandEncoder> enck = [cbk computeCommandEncoder];
                [enck setComputePipelineState:pso_com];
                bind_buffers(enck, {b_k, b_u, b_gam, b_sc, b_so});
                [enck setBytes:&cp length:sizeof(cp) atIndex:5];
                [enck dispatchThreadgroups:MTLSizeMake(ceil_div(Dv, 32u), Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enck endEncoding];
                [cbk commit];
                [cbk waitUntilCompleted];
                const uint16_t* gs = reinterpret_cast<const uint16_t*>(b_so.contents);
                for (size_t i = 0; i < avg_s.size(); ++i) avg_s[i] += static_cast<double>(bf16_to_f32(gs[i]));
            }
            double sq_ae = 0.0;
            for (size_t i = 0; i < avg_s.size(); ++i) {
                const double d = (avg_s[i] / K_AVG) - node_S[leaf][i];
                sq_ae += d * d;
            }
            const double sr_mean_rmse = std::sqrt(sq_ae / std::max(sq_r, 1e-12));
            CHECK(sr_mean_rmse < 1e-3, "gdn_tree_wy_commit 16-salt SR mean relRMSE=%.3e >= 1e-3", sr_mean_rmse);
        }
    }

    std::printf("    tfc_gdn_tree_wy_verify_m8 + commit (non-DFS + g=0 + in-place): y_relRMSE=%.3e (<1e-3), commit_bf16_relRMSE=%.3e (16-salt SR mean <1e-3), 0 NaNs\n",
                rel_rmse_y, worst_commit_rmse);
    return true;
}

// ============================================================================
// Offline specialized DFlash kernel-proj conv prep and fused Q/K/V GEMM
// ============================================================================
bool test_dflash_fused_parity(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_dflash) {
    std::mt19937 rng(606601u);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    CHECK(lib_dflash != nil, "dflash library is nil");

    // --- offline specialized dflash kernel-proj conv prep (U and A16) ---
    {
        auto mk_kp = [&](bool aligned) {
            MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
            uint32_t D_fc = 512u, GS_fc = 16u;
            [fcv setConstantValue:&D_fc type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_D];
            [fcv setConstantValue:&GS_fc type:MTLDataTypeUInt atIndex:mi::fc::FC_CONV_WIDTH];
            [fcv setConstantValue:&aligned type:MTLDataTypeBool atIndex:mi::fc::FC_ALIGNED16];
            return make_pso(dev, lib_dflash, "dflash_kernel_proj_conv_prep_f16", fcv);
        };
        id<MTLComputePipelineState> pso_kp_al[2] = { mk_kp(false), mk_kp(true) };
        CHECK(pso_kp_al[0] != nil && pso_kp_al[1] != nil, "Failed to build offline dflash kernel-proj conv prep PSOs");

        constexpr uint32_t M = 8u;
        constexpr uint32_t D = 512u;
        constexpr uint32_t GS = 16u;
        constexpr uint32_t G = D / GS; // 32
        const Q4MatrixPack Wp = make_q4_matrix(4u * G, D, rng);

        std::vector<uint16_t> base_k(2u * 2u * D);
        std::vector<uint16_t> X(M * D);
        for (uint16_t& h : base_k) h = f32_to_f16(0.3f * nd(rng));
        for (uint16_t& h : X) h = f32_to_f16(0.5f * nd(rng));

        // FP64 reference
        std::vector<double> dyn_ref(M * 4u * G, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < 4u * G; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < D; ++k) {
                    acc += Wp.W_f64[static_cast<size_t>(n) * D + k] * static_cast<double>(f16_to_f32(X[m * D + k]));
                }
                dyn_ref[m * 4u * G + n] = acc;
            }
        }
        std::vector<double> y_ref(M * D, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < D; ++c) {
                const uint32_t grp = c / GS;
                const double k0 = static_cast<double>(f16_to_f32(base_k[c])) + dyn_ref[m * 4u * G + 0u * G + grp];
                const double k1 = static_cast<double>(f16_to_f32(base_k[D + c])) + dyn_ref[m * 4u * G + 1u * G + grp];
                const double cur = static_cast<double>(f16_to_f32(X[m * D + c]));
                const double prev = (m > 0u) ? static_cast<double>(f16_to_f32(X[(m - 1u) * D + c])) : 0.0;
                y_ref[m * D + c] = cur * k0 + prev * k1;
            }
        }

        id<MTLBuffer> b_W = [dev newBufferWithBytes:Wp.W.data() length:Wp.W.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_S = [dev newBufferWithBytes:Wp.S.data() length:Wp.S.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_B = [dev newBufferWithBytes:Wp.B.data() length:Wp.B.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bk = [dev newBufferWithBytes:base_k.data() length:base_k.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_X = [dev newBufferWithBytes:X.data() length:X.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dyn = [dev newBufferWithLength:M * 4u * G * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Y = [dev newBufferWithLength:M * D * 2 options:MTLResourceStorageModeShared];

        double worst_dyn_rmse = 0.0, worst_y_rmse = 0.0;
        for (uint32_t al = 0u; al <= 1u; ++al) {
            DFlashKernelProjConvParams p{M, D, GS, G, al, 0u};
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_kp_al[al]];
            bind_buffers(enc, {b_W, b_S, b_B, b_bk, b_X, b_dyn, b_Y});
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(G, 2u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "dflash kernel-proj conv prep CB failed (aligned=%u)", al);

            const float* gdyn = reinterpret_cast<const float*>(b_dyn.contents);
            const uint16_t* gy = reinterpret_cast<const uint16_t*>(b_Y.contents);
            double ed = 0.0, rd = 0.0, ey = 0.0, ry = 0.0;
            for (size_t i = 0; i < dyn_ref.size(); ++i) {
                CHECK(std::isfinite(gdyn[i]), "dflash_kp dyn_out NaN at %zu", i);
                const double d = static_cast<double>(gdyn[i]) - dyn_ref[i];
                ed += d * d; rd += dyn_ref[i] * dyn_ref[i];
            }
            for (size_t i = 0; i < y_ref.size(); ++i) {
                const float v = f16_to_f32(gy[i]);
                CHECK(std::isfinite(v), "dflash_kp Y NaN at %zu", i);
                const double d = static_cast<double>(v) - y_ref[i];
                ey += d * d; ry += y_ref[i] * y_ref[i];
            }
            worst_dyn_rmse = std::max(worst_dyn_rmse, std::sqrt(ed / std::max(rd, 1e-12)));
            worst_y_rmse   = std::max(worst_y_rmse,   std::sqrt(ey / std::max(ry, 1e-12)));
        }
        CHECK(worst_dyn_rmse < 1e-3 && worst_y_rmse < 1e-3,
              "dflash kernel-proj conv prep parity failed: dyn=%.3e y=%.3e", worst_dyn_rmse, worst_y_rmse);
        std::printf("    generated dflash kp_conv_prep (U + A16): dyn_relRMSE=%.3e, Y_relRMSE=%.3e, 0 NaNs\n",
                    worst_dyn_rmse, worst_y_rmse);
    }

    // --- offline specialized dflash fused Q/K/V GEMM (full QKV A16 and U, KV-only A16) ---
    {
        auto mk_qkv = [&](uint32_t nq, bool aligned) {
            MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
            uint32_t K_fc = 512u, Nkv_fc = 128u;
            [fcv setConstantValue:&K_fc type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_K];
            [fcv setConstantValue:&nq type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_N];
            [fcv setConstantValue:&Nkv_fc type:MTLDataTypeUInt atIndex:mi::fc::FC_DIM_INTER];
            [fcv setConstantValue:&aligned type:MTLDataTypeBool atIndex:mi::fc::FC_ALIGNED16];
            return make_pso(dev, lib_dflash, "dflash_qkv_fused_q4_f16x", fcv);
        };
        id<MTLComputePipelineState> pso_qkv_mode[3] = {
            mk_qkv(128u, true),
            mk_qkv(128u, false),
            mk_qkv(0u, true),
        };
        CHECK(pso_qkv_mode[0] != nil && pso_qkv_mode[1] != nil && pso_qkv_mode[2] != nil,
              "Failed to build offline dflash fused Q/K/V PSOs");

        // N_k = N_v = 128 (was 64): the generator only takes head_dim 128, so one KV head is 128 wide.
        constexpr uint32_t M = 7u;
        constexpr uint32_t K_in = 512u;
        constexpr uint32_t N_q = 128u, N_k = 128u, N_v = 128u;
        const Q4MatrixPack Wq = make_q4_matrix(N_q, K_in, rng);
        const Q4MatrixPack Wk = make_q4_matrix(N_k, K_in, rng);
        const Q4MatrixPack Wv = make_q4_matrix(N_v, K_in, rng);

        std::vector<uint16_t> X(M * K_in);
        for (uint16_t& h : X) h = f32_to_f16(0.5f * nd(rng));

        auto cpu_gemm = [&](const Q4MatrixPack& W, uint32_t N) -> std::vector<double> {
            std::vector<double> out(M * N, 0.0);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K_in; ++k) {
                        acc += W.W_f64[static_cast<size_t>(n) * K_in + k] * static_cast<double>(f16_to_f32(X[m * K_in + k]));
                    }
                    out[m * N + n] = acc;
                }
            }
            return out;
        };
        const std::vector<double> ref_q = cpu_gemm(Wq, N_q);
        const std::vector<double> ref_k = cpu_gemm(Wk, N_k);
        const std::vector<double> ref_v = cpu_gemm(Wv, N_v);

        id<MTLBuffer> b_Wq = [dev newBufferWithBytes:Wq.W.data() length:Wq.W.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Sq = [dev newBufferWithBytes:Wq.S.data() length:Wq.S.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Bq = [dev newBufferWithBytes:Wq.B.data() length:Wq.B.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Wk = [dev newBufferWithBytes:Wk.W.data() length:Wk.W.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Sk = [dev newBufferWithBytes:Wk.S.data() length:Wk.S.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Bk = [dev newBufferWithBytes:Wk.B.data() length:Wk.B.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Wv = [dev newBufferWithBytes:Wv.W.data() length:Wv.W.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Sv = [dev newBufferWithBytes:Wv.S.data() length:Wv.S.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Bv = [dev newBufferWithBytes:Wv.B.data() length:Wv.B.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_X  = [dev newBufferWithBytes:X.data() length:X.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Yq = [dev newBufferWithLength:M * N_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Yk = [dev newBufferWithLength:M * N_k * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Yv = [dev newBufferWithLength:M * N_v * 4 options:MTLResourceStorageModeShared];

        double worst_rmse = 0.0;
        for (int mode = 0; mode < 3; ++mode) {
            // Modes: 0 = full QKV, aligned_mask 7; 1 = full QKV, aligned_mask 0; 2 = KV only (N_q = 0), aligned_mask 7.
            const bool kv_only = (mode == 2);
            const uint32_t nq = kv_only ? 0u : N_q;
            const uint32_t tq = ceil_div(nq, 32u);
            const uint32_t tk = ceil_div(N_k, 32u);
            const uint32_t tv = ceil_div(N_v, 32u);
            DFlashQkvFusedParams p{M, K_in, nq, N_k, N_v, tq, tk, tv, (mode == 1) ? 0u : 7u, 0u};

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_qkv_mode[mode]];
            bind_buffers(enc, {b_Wq, b_Sq, b_Bq, b_Wk, b_Sk, b_Bk, b_Wv, b_Sv, b_Bv, b_X, b_Yq, b_Yk, b_Yv});
            [enc setBytes:&p length:sizeof(p) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(tq + tk + tv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "dflash fused Q/K/V CB failed (mode=%d)", mode);

            auto check_mat = [&](const float* got, const std::vector<double>& ref, const char* tag) -> bool {
                double se = 0.0, sr = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    CHECK(std::isfinite(got[i]), "dflash_qkv_fused %s NaN at %zu", tag, i);
                    const double d = static_cast<double>(got[i]) - ref[i];
                    se += d * d; sr += ref[i] * ref[i];
                }
                const double rmse = std::sqrt(se / std::max(sr, 1e-12));
                worst_rmse = std::max(worst_rmse, rmse);
                CHECK(rmse < 1e-3, "dflash_qkv_fused %s relRMSE=%.3e >= 1e-3 (mode=%d)", tag, rmse, mode);
                return true;
            };
            if (!kv_only && !check_mat(reinterpret_cast<const float*>(b_Yq.contents), ref_q, "Yq")) return false;
            if (!check_mat(reinterpret_cast<const float*>(b_Yk.contents), ref_k, "Yk")) return false;
            if (!check_mat(reinterpret_cast<const float*>(b_Yv.contents), ref_v, "Yv")) return false;
        }
        std::printf("    generated dflash qkv_fused (M=7, N=128/128/128, full QKV A16+U + KV-only A16): worst_relRMSE=%.3e, 0 NaNs\n",
                    worst_rmse);
    }
    return true;
}

// ============================================================================
// Parity across threadgroup sizes clamped to the pipeline maximum
// (mma_qmm8_sk_reduce_rmsnorm_f16_unified with and without FC_COMMON_DUAL, rmsnorm_f32_bf16w_unified)
// ============================================================================
bool test_clamped_tg_sk_reduce_and_dual_norm(
    id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_common
) {
    auto make_common_dual_fcv = [](bool out_f16, bool is_dual) -> MTLFunctionConstantValues* {
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&out_f16 type:MTLDataTypeBool atIndex:3];
        [fcv setConstantValue:&is_dual type:MTLDataTypeBool atIndex:4];
        return fcv;
    };
    id<MTLComputePipelineState> pso_sk_norm = make_pso(dev, lib_common, "mma_qmm8_sk_reduce_rmsnorm_f16_unified",
                                                       make_common_dual_fcv(true, false));
    id<MTLComputePipelineState> pso_sk_dual = make_pso(dev, lib_common, "mma_qmm8_sk_reduce_rmsnorm_f16_unified",
                                                       make_common_dual_fcv(true, true));
    id<MTLComputePipelineState> pso_rmsnorm = make_pso(dev, lib_common, "rmsnorm_f32_bf16w_unified",
                                                       make_common_dual_fcv(true, true));
    CHECK(pso_sk_norm != nil && pso_sk_dual != nil && pso_rmsnorm != nil,
          "Failed to create PSOs for clamped-TG parity test");

    constexpr uint32_t SK = 8u;
    constexpr float EPS = 1e-6f;
    const uint32_t dims[2] = {5120u, 2048u};
    const uint32_t ms[2]   = {1u, 4u};
    const uint32_t desired_tgs[5] = {1024u, 896u, 832u, 512u, 256u};

    std::mt19937 rng(707601u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_real_distribution<float> wd(0.5f, 1.5f);

    double worst_f32_ref = 0.0;
    double worst_f16_ref = 0.0;
    double worst_f32_tg  = 0.0;
    double worst_f16_tg  = 0.0;

    auto clamped_tg = [](id<MTLComputePipelineState> pso, uint32_t desired) -> uint32_t {
        const uint32_t max_tg = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
        const uint32_t cap = std::max<uint32_t>(32u, max_tg & ~31u);
        return std::min<uint32_t>(desired, cap);
    };

    auto check_f32 = [&](const float* got, const std::vector<double>& ref,
                         const std::vector<float>* base, const char* tag,
                         uint32_t D, uint32_t M, uint32_t tg) -> bool {
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::isfinite(got[i]), "%s non-finite FP32 at %zu (D=%u M=%u TG=%u)", tag, i, D, M, tg);
            const double d_ref = std::fabs(static_cast<double>(got[i]) - ref[i]);
            worst_f32_ref = std::max(worst_f32_ref, d_ref);
            CHECK(d_ref <= 1e-4, "%s FP32 ref diff %.3e > 1e-4 at %zu (D=%u M=%u TG=%u)", tag, d_ref, i, D, M, tg);
            if (base != nullptr) {
                const double d_tg = std::fabs(static_cast<double>(got[i]) - static_cast<double>((*base)[i]));
                worst_f32_tg = std::max(worst_f32_tg, d_tg);
                CHECK(d_tg <= 1e-4, "%s FP32 cross-TG diff %.3e > 1e-4 at %zu (D=%u M=%u TG=%u)", tag, d_tg, i, D, M, tg);
            }
        }
        return true;
    };

    auto check_f16 = [&](const uint16_t* got, const std::vector<double>& ref,
                         const std::vector<float>* base, const char* tag,
                         uint32_t D, uint32_t M, uint32_t tg) -> bool {
        for (size_t i = 0; i < ref.size(); ++i) {
            const float v = f16_to_f32(got[i]);
            CHECK(std::isfinite(v), "%s non-finite FP16 at %zu (D=%u M=%u TG=%u)", tag, i, D, M, tg);
            const double d_ref = std::fabs(static_cast<double>(v) - ref[i]);
            worst_f16_ref = std::max(worst_f16_ref, d_ref);
            CHECK(d_ref <= 5e-3, "%s FP16 ref diff %.3e > 5e-3 at %zu (D=%u M=%u TG=%u)", tag, d_ref, i, D, M, tg);
            if (base != nullptr) {
                const double d_tg = std::fabs(static_cast<double>(v) - static_cast<double>((*base)[i]));
                worst_f16_tg = std::max(worst_f16_tg, d_tg);
                CHECK(d_tg <= 5e-3, "%s FP16 cross-TG diff %.3e > 5e-3 at %zu (D=%u M=%u TG=%u)", tag, d_tg, i, D, M, tg);
            }
        }
        return true;
    };

    for (uint32_t D : dims) {
        std::vector<uint16_t> norm_w(D);
        for (uint16_t& w : norm_w) w = f32_to_bf16(wd(rng));
        id<MTLBuffer> b_nw = [dev newBufferWithBytes:norm_w.data()
                                              length:norm_w.size() * sizeof(uint16_t)
                                             options:MTLResourceStorageModeShared];

        for (uint32_t M : ms) {
            const size_t n_el = static_cast<size_t>(M) * D;
            std::vector<float> partY(static_cast<size_t>(SK) * n_el);
            std::vector<float> hid_init(n_el);
            std::vector<float> x_dual(n_el);
            for (float& v : partY)    v = 0.25f * nd(rng);
            for (float& v : hid_init) v = nd(rng);
            for (float& v : x_dual)   v = nd(rng);

            // FP64 references
            std::vector<double> ref_hid(n_el, 0.0);
            std::vector<double> ref_sk_norm(n_el, 0.0);
            std::vector<double> ref_dual(n_el, 0.0);
            for (uint32_t r = 0; r < M; ++r) {
                double sq_sk = 0.0, sq_du = 0.0;
                for (uint32_t c = 0; c < D; ++c) {
                    const size_t idx = static_cast<size_t>(r) * D + c;
                    double acc = static_cast<double>(hid_init[idx]);
                    for (uint32_t s = 0; s < SK; ++s) {
                        acc += static_cast<double>(partY[static_cast<size_t>(s) * n_el + idx]);
                    }
                    ref_hid[idx] = acc;
                    sq_sk += acc * acc;
                    const double xd = static_cast<double>(x_dual[idx]);
                    sq_du += xd * xd;
                }
                const double inv_sk = 1.0 / std::sqrt(sq_sk / static_cast<double>(D) + static_cast<double>(EPS));
                const double inv_du = 1.0 / std::sqrt(sq_du / static_cast<double>(D) + static_cast<double>(EPS));
                for (uint32_t c = 0; c < D; ++c) {
                    const size_t idx = static_cast<size_t>(r) * D + c;
                    const double wf = static_cast<double>(bf16_to_f32(norm_w[c]));
                    ref_sk_norm[idx] = ref_hid[idx] * inv_sk * wf;
                    ref_dual[idx]    = static_cast<double>(x_dual[idx]) * inv_du * wf;
                }
            }

            id<MTLBuffer> b_partY = [dev newBufferWithBytes:partY.data()
                                                     length:partY.size() * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_hid   = [dev newBufferWithLength:n_el * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_x     = [dev newBufferWithBytes:x_dual.data()
                                                     length:x_dual.size() * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out32 = [dev newBufferWithLength:n_el * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out16 = [dev newBufferWithLength:n_el * sizeof(uint16_t)
                                                     options:MTLResourceStorageModeShared];

            QmmSkNormParams skp{M, D, D, 1u, SK, EPS};
            DualNormParams  dnp{M, D, EPS};

            // (1) mma_qmm8_sk_reduce_rmsnorm_f16_unified, FP16 output
            {
                std::vector<float> base_hid(n_el), base_nrm(n_el);
                for (int ti = 0; ti < 5; ++ti) {
                    const uint32_t tg = clamped_tg(pso_sk_norm, desired_tgs[ti]);
                    std::memcpy(b_hid.contents, hid_init.data(), n_el * sizeof(float));
                    std::fill_n(reinterpret_cast<uint16_t*>(b_out16.contents), n_el, static_cast<uint16_t>(0x7E00u));

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_sk_norm];
                    bind_buffers(enc, {b_partY, b_hid, b_nw, b_out16});
                    [enc setBytes:&skp length:sizeof(skp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    CHECK(cb.status == MTLCommandBufferStatusCompleted,
                          "mma_qmm8_sk_reduce_rmsnorm_f16 CB failed (D=%u M=%u TG=%u)", D, M, tg);

                    const float* gh = reinterpret_cast<const float*>(b_hid.contents);
                    const uint16_t* gn = reinterpret_cast<const uint16_t*>(b_out16.contents);
                    if (!check_f32(gh, ref_hid, (ti == 0) ? nullptr : &base_hid,
                                   "sk_reduce_rmsnorm.hid", D, M, tg)) return false;
                    if (!check_f16(gn, ref_sk_norm, (ti == 0) ? nullptr : &base_nrm,
                                   "sk_reduce_rmsnorm.normed", D, M, tg)) return false;
                    if (ti == 0) {
                        std::memcpy(base_hid.data(), gh, n_el * sizeof(float));
                        for (size_t i = 0; i < n_el; ++i) base_nrm[i] = f16_to_f32(gn[i]);
                    }
                }
            }

            // (2) mma_qmm8_sk_reduce_rmsnorm_f16_unified with FC_COMMON_DUAL: FP16 and FP32 outputs
            {
                std::vector<float> base_hid(n_el), base_o32(n_el), base_o16(n_el);
                for (int ti = 0; ti < 5; ++ti) {
                    const uint32_t tg = clamped_tg(pso_sk_dual, desired_tgs[ti]);
                    std::memcpy(b_hid.contents, hid_init.data(), n_el * sizeof(float));
                    std::fill_n(reinterpret_cast<float*>(b_out32.contents), n_el,
                                std::numeric_limits<float>::quiet_NaN());
                    std::fill_n(reinterpret_cast<uint16_t*>(b_out16.contents), n_el, static_cast<uint16_t>(0x7E00u));

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_sk_dual];
                    bind_buffers(enc, {b_partY, b_hid, b_nw, b_out16});
                    [enc setBytes:&skp length:sizeof(skp) atIndex:4];
                    [enc setBuffer:b_out32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    CHECK(cb.status == MTLCommandBufferStatusCompleted,
                          "mma_qmm8_sk_reduce_dual_norm_f16 CB failed (D=%u M=%u TG=%u)", D, M, tg);

                    const float* gh = reinterpret_cast<const float*>(b_hid.contents);
                    const float* g32 = reinterpret_cast<const float*>(b_out32.contents);
                    const uint16_t* g16 = reinterpret_cast<const uint16_t*>(b_out16.contents);
                    if (!check_f32(gh, ref_hid, (ti == 0) ? nullptr : &base_hid,
                                   "sk_reduce_dual.hid", D, M, tg)) return false;
                    if (!check_f32(g32, ref_sk_norm, (ti == 0) ? nullptr : &base_o32,
                                   "sk_reduce_dual.out_f32", D, M, tg)) return false;
                    if (!check_f16(g16, ref_sk_norm, (ti == 0) ? nullptr : &base_o16,
                                   "sk_reduce_dual.out_f16", D, M, tg)) return false;
                    if (ti == 0) {
                        std::memcpy(base_hid.data(), gh, n_el * sizeof(float));
                        std::memcpy(base_o32.data(), g32, n_el * sizeof(float));
                        for (size_t i = 0; i < n_el; ++i) base_o16[i] = f16_to_f32(g16[i]);
                    }
                }
            }

            // (3) rmsnorm_f32_bf16w_unified with FC_COMMON_DUAL
            {
                std::vector<float> base_o32(n_el), base_o16(n_el);
                for (int ti = 0; ti < 5; ++ti) {
                    const uint32_t tg = clamped_tg(pso_rmsnorm, desired_tgs[ti]);
                    std::fill_n(reinterpret_cast<float*>(b_out32.contents), n_el,
                                std::numeric_limits<float>::quiet_NaN());
                    std::fill_n(reinterpret_cast<uint16_t*>(b_out16.contents), n_el, static_cast<uint16_t>(0x7E00u));

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_rmsnorm];
                    bind_buffers(enc, {b_x, b_nw, b_out32});
                    [enc setBytes:&dnp length:sizeof(dnp) atIndex:3];
                    [enc setBuffer:b_out16 offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    CHECK(cb.status == MTLCommandBufferStatusCompleted,
                          "rmsnorm_f32_bf16w_dual CB failed (D=%u M=%u TG=%u)", D, M, tg);

                    const float* g32 = reinterpret_cast<const float*>(b_out32.contents);
                    const uint16_t* g16 = reinterpret_cast<const uint16_t*>(b_out16.contents);
                    if (!check_f32(g32, ref_dual, (ti == 0) ? nullptr : &base_o32,
                                   "rmsnorm_dual.out_f32", D, M, tg)) return false;
                    if (!check_f16(g16, ref_dual, (ti == 0) ? nullptr : &base_o16,
                                   "rmsnorm_dual.out_f16", D, M, tg)) return false;
                    if (ti == 0) {
                        std::memcpy(base_o32.data(), g32, n_el * sizeof(float));
                        for (size_t i = 0; i < n_el; ++i) base_o16[i] = f16_to_f32(g16[i]);
                    }
                }
            }
        }
    }

    std::printf("    clamped-TG parity (3 kernels x D={5120,2048} x M={1,4} x TG={1024,896,832,512,256}): "
                "ref_f32=%.2e ref_f16=%.2e tg_f32=%.2e tg_f16=%.2e, 0 NaNs\n",
                worst_f32_ref, worst_f16_ref, worst_f32_tg, worst_f16_tg);
    return true;
}

// ============================================================================
// Metal 4 mpp::tensor_ops::matmul2d Q4 GEMM parity (tiled, swiglu, lmhead_max)
// ============================================================================
bool test_metal4_matmul2d_q4_parity(
    id<MTLDevice> dev, id<MTLCommandQueue> q, const std::string& shader_dir
) {
    bool supports_m4 = false;
    if (@available(macOS 26.0, *)) {
        const bool apple9  = [dev supportsFamily:MTLGPUFamilyApple9];
        const bool apple10 = [dev supportsFamily:static_cast<MTLGPUFamily>(1010)];
        supports_m4 = (apple9 || apple10);
    }
    if (!supports_m4) {
        std::printf("    [SKIP] Metal 4 matmul2d requires macOS 26+ Apple9/Apple10\n");
        return true;
    }

    // Compile shaders/m4_matmul.metal with MTLLanguageVersion4_0 and MTLMathModeRelaxed.
    const std::string m4_path = shader_dir + "/m4_matmul.metal";
    const std::string m4_src = read_text_file(m4_path);
    CHECK(!m4_src.empty(), "Failed to read Metal 4 shader: %s", m4_path.c_str());

    id<MTLLibrary> lib_m4 = nil;
    double compile_ms = 0.0;
    if (@available(macOS 26.0, *)) {
        NSString* ns_src = [[NSString alloc] initWithBytes:m4_src.data()
                                                    length:m4_src.size()
                                                  encoding:NSUTF8StringEncoding];
        CHECK(ns_src != nil, "Invalid UTF-8 in %s", m4_path.c_str());

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeRelaxed;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
#if defined(__MAC_26_0)
        opts.languageVersion = MTLLanguageVersion4_0;
#else
        opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) | 0u);
#endif
        const auto t0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        lib_m4 = [dev newLibraryWithSource:ns_src options:opts error:&err];
        compile_ms = elapsed_ms(t0);
        CHECK(lib_m4 != nil, "Failed to compile %s with MTLLanguageVersion4_0: %s",
              m4_path.c_str(), err ? [[err localizedDescription] UTF8String] : "nil");
    }
    std::printf("    compile m4_matmul.metal (MTLLanguageVersion4_0, Relaxed): OK (%.1f ms)\n", compile_ms);

    struct M4Q4HostMat {
        uint32_t N, K, KW, KG;
        std::vector<uint32_t> W;
        std::vector<uint16_t> S;
        std::vector<uint16_t> B;
        std::vector<double>   W_f64;
    };

    auto make_m4_q4_mat = [](uint32_t N, uint32_t K, uint64_t seed, bool include_huge_scales) -> M4Q4HostMat {
        M4Q4HostMat m{};
        m.N = N; m.K = K;
        m.KW = (K + 7u) >> 3;
        m.KG = (K + 63u) >> 6;
        m.W.assign(static_cast<size_t>(N) * m.KW, 0u);
        m.S.assign(static_cast<size_t>(N) * m.KG, 0u);
        m.B.assign(static_cast<size_t>(N) * m.KG, 0u);
        m.W_f64.assign(static_cast<size_t>(N) * K, 0.0);

        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<uint32_t> qdist(0u, 15u);
        std::uniform_real_distribution<float> bdist(-1.0f, 1.0f);

        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t g = 0; g < m.KG; ++g) {
                float sc = 0.0f;
                float bi = 0.0f;
                if (include_huge_scales && (g == m.KG - 1u) && (n % 4u == 0u)) {
                    sc = 80.0f;
                    bi = -600.0f; // (1024 + q) * 80 overflows FP16: the kernel must subtract 1024 before it scales
                } else if (g % 2u == 0u) {
                    sc = 0.002f + 0.001f * static_cast<float>(n % 5u);
                    bi = -7.5f * sc + 0.0005f * bdist(rng);
                } else {
                    sc = 0.15f + 0.05f * static_cast<float>(n % 3u);
                    bi = -7.5f * sc + 0.05f * bdist(rng);
                }
                const uint16_t sb = f32_to_bf16(sc);
                const uint16_t bb = f32_to_bf16(bi);
                m.S[static_cast<size_t>(n) * m.KG + g] = sb;
                m.B[static_cast<size_t>(n) * m.KG + g] = bb;
                const double sc_d = static_cast<double>(bf16_to_f32(sb));
                const double bi_d = static_cast<double>(bf16_to_f32(bb));

                const uint32_t k_beg = g * 64u;
                const uint32_t k_end = std::min<uint32_t>(K, k_beg + 64u);
                for (uint32_t k = k_beg; k < k_end; ++k) {
                    const uint32_t qv = qdist(rng);
                    m.W[static_cast<size_t>(n) * m.KW + (k >> 3)] |= (qv << ((k & 7u) * 4u));
                    m.W_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(qv) * sc_d + bi_d;
                }
            }
        }
        return m;
    };

    struct M4Case {
        const char* label;
        bool        aligned16;
        uint32_t    M, N, K;
        uint32_t    add_residual;
        bool        huge_scales;
        uint64_t    seed_base;
    };
    const M4Case cases[2] = {
        {"unaligned_odd_addres", false, 71u, 83u,  195u, 1u, false, 808100ull},
        {"aligned16_c01_sc80",   true,  64u, 128u, 256u, 0u, true,  202601ull},
    };

    for (const auto& c : cases) {
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        bool fc_aligned = c.aligned16;
        [fcv setConstantValue:&fc_aligned type:MTLDataTypeBool atIndex:30];

        id<MTLComputePipelineState> pso_tiled  = make_pso(dev, lib_m4, "qmm_q4_g64_tiled_f16x_m4", fcv);
        id<MTLComputePipelineState> pso_swiglu = make_pso(dev, lib_m4, "qmm_q4_g64_swiglu_f16x_m4", fcv);
        id<MTLComputePipelineState> pso_lmmax  = make_pso(dev, lib_m4, "qmm_q4_g64_tiled_lmhead_max_f16x_m4", fcv);
        CHECK(pso_tiled != nil && pso_swiglu != nil && pso_lmmax != nil,
              "Failed to build Metal 4 Q4 PSOs (%s)", c.label);

        std::mt19937_64 rng(c.seed_base);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        std::vector<uint16_t> X_h(static_cast<size_t>(c.M) * c.K);
        std::vector<double>   X_f64(static_cast<size_t>(c.M) * c.K);
        for (uint32_t m = 0; m < c.M; ++m) {
            for (uint32_t k = 0; k < c.K; ++k) {
                const float scale_x = (c.huge_scales && k >= c.K - 64u) ? 0.0015f : 0.25f;
                const uint16_t xh = f32_to_f16(xdist(rng) * scale_x);
                X_h[static_cast<size_t>(m) * c.K + k] = xh;
                X_f64[static_cast<size_t>(m) * c.K + k] = static_cast<double>(f16_to_f32(xh));
            }
        }

        const M4Q4HostMat W1 = make_m4_q4_mat(c.N, c.K, c.huge_scales ? 101ull : (c.seed_base + 11ull), c.huge_scales);
        const M4Q4HostMat W2 = make_m4_q4_mat(c.N, c.K, c.huge_scales ? 202ull : (c.seed_base + 22ull), c.huge_scales);

        std::vector<float> Y_init(static_cast<size_t>(c.M) * c.N, 0.0f);
        if (c.add_residual != 0u) {
            for (float& v : Y_init) v = 0.5f * xdist(rng);
        }

        // FP64 references
        std::vector<double> Y1_raw(static_cast<size_t>(c.M) * c.N, 0.0);
        std::vector<double> Y1_tiled_ref(static_cast<size_t>(c.M) * c.N, 0.0);
        std::vector<double> Swi_ref(static_cast<size_t>(c.M) * c.N, 0.0);
        for (uint32_t m = 0; m < c.M; ++m) {
            for (uint32_t n = 0; n < c.N; ++n) {
                double acc1 = 0.0, acc2 = 0.0;
                for (uint32_t k = 0; k < c.K; ++k) {
                    const double xv = X_f64[static_cast<size_t>(m) * c.K + k];
                    acc1 += xv * W1.W_f64[static_cast<size_t>(n) * c.K + k];
                    acc2 += xv * W2.W_f64[static_cast<size_t>(n) * c.K + k];
                }
                const size_t idx = static_cast<size_t>(m) * c.N + n;
                Y1_raw[idx] = acc1;
                Y1_tiled_ref[idx] = (c.add_residual != 0u) ? (static_cast<double>(Y_init[idx]) + acc1) : acc1;
                const double silu = acc1 / (1.0 + std::exp(-acc1));
                Swi_ref[idx] = silu * acc2;
            }
        }

        const uint32_t n_tiles = ceil_div(c.N, 64u);
        id<MTLBuffer> bW1 = [dev newBufferWithBytes:W1.W.data() length:W1.W.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS1 = [dev newBufferWithBytes:W1.S.data() length:W1.S.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB1 = [dev newBufferWithBytes:W1.B.data() length:W1.B.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2 = [dev newBufferWithBytes:W2.W.data() length:W2.W.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS2 = [dev newBufferWithBytes:W2.S.data() length:W2.S.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB2 = [dev newBufferWithBytes:W2.B.data() length:W2.B.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX  = [dev newBufferWithBytes:X_h.data()  length:X_h.size() * 2  options:MTLResourceStorageModeShared];

        id<MTLBuffer> bY_tiled  = [dev newBufferWithLength:static_cast<size_t>(c.M) * c.N * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        if (c.add_residual != 0u) {
            std::memcpy(bY_tiled.contents, Y_init.data(), Y_init.size() * sizeof(float));
        } else {
            std::fill_n(reinterpret_cast<float*>(bY_tiled.contents), static_cast<size_t>(c.M) * c.N,
                        std::numeric_limits<float>::quiet_NaN());
        }
        id<MTLBuffer> bY_swiglu = [dev newBufferWithLength:static_cast<size_t>(c.M) * c.N * sizeof(uint16_t)
                                                   options:MTLResourceStorageModeShared];
        std::fill_n(reinterpret_cast<uint16_t*>(bY_swiglu.contents), static_cast<size_t>(c.M) * c.N,
                    static_cast<uint16_t>(0x7E00u));
        id<MTLBuffer> bParts    = [dev newBufferWithLength:static_cast<size_t>(c.M) * n_tiles * sizeof(ArgmaxOut)
                                                   options:MTLResourceStorageModeShared];
        std::memset(bParts.contents, 0xFF, static_cast<size_t>(c.M) * n_tiles * sizeof(ArgmaxOut));

        const QmmParams qp{c.M, c.N, c.K, c.add_residual};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // (a) qmm_q4_g64_tiled_f16x_m4
        [enc setComputePipelineState:pso_tiled];
        bind_buffers(enc, {bW1, bS1, bB1, bX, bY_tiled});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(c.N, 64u), ceil_div(c.M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // (b) qmm_q4_g64_swiglu_f16x_m4
        [enc setComputePipelineState:pso_swiglu];
        bind_buffers(enc, {bW1, bS1, bB1, bW2, bS2, bB2, bX, bY_swiglu});
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(c.N, 32u), ceil_div(c.M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // (c) qmm_q4_g64_tiled_lmhead_max_f16x_m4
        [enc setComputePipelineState:pso_lmmax];
        bind_buffers(enc, {bW1, bS1, bB1, bX, bParts});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, ceil_div(c.M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted && !cb.error,
              "Metal 4 Q4 CB failed (%s): %s", c.label,
              cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");

        // Verify tiled
        const float* yt = reinterpret_cast<const float*>(bY_tiled.contents);
        double sq_err = 0.0, sq_ref = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(c.M) * c.N; ++i) {
            CHECK(std::isfinite(yt[i]), "m4 tiled NaN/Inf at %zu (%s)", i, c.label);
            const double d = static_cast<double>(yt[i]) - Y1_tiled_ref[i];
            sq_err += d * d;
            sq_ref += Y1_tiled_ref[i] * Y1_tiled_ref[i];
        }
        const double rmse_tiled = std::sqrt(sq_err / std::max(sq_ref, 1e-18));

        // Verify swiglu
        const uint16_t* ys = reinterpret_cast<const uint16_t*>(bY_swiglu.contents);
        double sw_err = 0.0, sw_ref = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(c.M) * c.N; ++i) {
            const float vf = f16_to_f32(ys[i]);
            CHECK(std::isfinite(vf), "m4 swiglu NaN/Inf at %zu (%s)", i, c.label);
            const double d = static_cast<double>(vf) - Swi_ref[i];
            sw_err += d * d;
            sw_ref += Swi_ref[i] * Swi_ref[i];
        }
        const double rmse_swiglu = std::sqrt(sw_err / std::max(sw_ref, 1e-18));

        // Verify lmhead_max
        const ArgmaxOut* parts = reinterpret_cast<const ArgmaxOut*>(bParts.contents);
        double lm_err = 0.0, lm_ref = 0.0;
        uint32_t idx_matches = 0u;
        for (uint32_t m = 0; m < c.M; ++m) {
            for (uint32_t nt = 0; nt < n_tiles; ++nt) {
                uint32_t ref_i = nt * 64u;
                double ref_v = -1e300;
                for (uint32_t n = nt * 64u; n < std::min<uint32_t>(c.N, (nt + 1u) * 64u); ++n) {
                    const double v = Y1_raw[static_cast<size_t>(m) * c.N + n];
                    if (v > ref_v) {
                        ref_v = v;
                        ref_i = n;
                    }
                }
                const ArgmaxOut got = parts[static_cast<size_t>(m) * n_tiles + nt];
                CHECK(std::isfinite(got.val), "m4 lmhead_max NaN/Inf at (%u,%u) (%s)", m, nt, c.label);
                const double d = static_cast<double>(got.val) - ref_v;
                lm_err += d * d;
                lm_ref += ref_v * ref_v;
                if (got.idx == ref_i) ++idx_matches;
            }
        }
        const double rmse_lm = std::sqrt(lm_err / std::max(lm_ref, 1e-18));

        std::printf("    m4_matmul [%s] (M=%u N=%u K=%u aligned=%d add=%u): "
                    "tiled=%.3e, swiglu=%.3e, lmhead_max=%.3e (idx %u/%u), 0 NaNs\n",
                    c.label, c.M, c.N, c.K, c.aligned16 ? 1 : 0, c.add_residual,
                    rmse_tiled, rmse_swiglu, rmse_lm, idx_matches, c.M * n_tiles);

        CHECK(rmse_tiled < 1e-3, "m4 tiled relRMSE=%.3e >= 1e-3 (%s)", rmse_tiled, c.label);
        CHECK(rmse_swiglu < 1e-3, "m4 swiglu relRMSE=%.3e >= 1e-3 (%s)", rmse_swiglu, c.label);
        CHECK(rmse_lm < 1e-3, "m4 lmhead_max relRMSE=%.3e >= 1e-3 (%s)", rmse_lm, c.label);
        CHECK(idx_matches == c.M * n_tiles, "m4 lmhead_max argmax mismatch %u/%u (%s)",
              idx_matches, c.M * n_tiles, c.label);
    }

    return true;
}

// ============================================================================
// mometal_unified_attn_p1_reg4d (M=1..8, KV16/8/4, causal/DAG/Quest, overflow guard)
// + multi-row QMV (FC_COMMON_MR = 2, 3 linear/Split-K; 2, 3, 4 SwiGLU) against an FP64 CPU reference
// ============================================================================
bool test_reg4d_parity(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_uattn) {
    struct KvSlabTableTest {
        uint64_t k_slab[32]  = {};
        uint64_t v_slab[32]  = {};
        uint64_t ks_slab[32] = {};
        uint64_t vs_slab[32] = {};
    };

    // Part A: mometal_unified_attn_p1_reg4d for KV16/KV8/KV4, M in {1, 2, 4, 5, 6, 8}, causal/DAG/Quest, overflow guard
    constexpr uint32_t D = 256u, Hkv = 2u, GQA = 6u, Hq = Hkv * GQA;
    constexpr uint32_t KV_LEN = 160u; // 5 pages of 32 tokens = 10 BK=16 tiles
    constexpr uint32_t PAGES  = KV_LEN / 32u;
    const float scale_log2 = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;

    id<MTLComputePipelineState> pso_p2 = make_pso(dev, lib_uattn, "mometal_unified_attn_combine_p2", make_uattn_p2_fcv(D));
    CHECK(pso_p2 != nil, "Failed to build combine_p2 for reg4d test");

    std::mt19937 rng(904411u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> K_f32(KV_LEN * Hkv * D), V_f32(KV_LEN * Hkv * D);
    for (float& x : K_f32) x = nd(rng);
    for (float& x : V_f32) x = nd(rng);
    std::vector<float> Q_f32(8u * Hq * D), Z_f32(8u * Hq * D);
    for (float& x : Q_f32) x = nd(rng);
    for (float& x : Z_f32) x = nd(rng);

    auto pack_paged_slab = [&](const std::vector<float>& src, uint32_t kv_len, uint32_t kvq,
                               std::vector<uint8_t>& slab_bytes, std::vector<uint16_t>& slab_sb,
                               std::vector<double>& deq_out) {
        const QuantKvPack flat = pack_kv_d256(src, kv_len, Hkv, kvq);
        deq_out = flat.deq;
        const uint32_t n_pages = ceil_div(kv_len, 32u);
        const size_t row_bytes = (kvq == 0u) ? (D * 2u) : ((kvq == 1u) ? D : (D / 2u));
        slab_bytes.assign(static_cast<size_t>(n_pages) * Hkv * 32u * row_bytes, 0u);
        slab_sb.assign(static_cast<size_t>(n_pages) * Hkv * 32u * 4u * 2u, 0u);
        for (uint32_t t = 0; t < kv_len; ++t) {
            const uint32_t pg = t >> 5, off = t & 31u;
            for (uint32_t h = 0; h < Hkv; ++h) {
                const size_t src_row = static_cast<size_t>(t) * Hkv + h;
                const size_t dst_row = (static_cast<size_t>(pg) * Hkv + h) * 32u + off;
                std::memcpy(slab_bytes.data() + dst_row * row_bytes,
                            flat.bytes.data() + src_row * row_bytes, row_bytes);
                if (kvq != 0u) {
                    std::memcpy(slab_sb.data() + dst_row * 8u,
                                flat.sb_half2.data() + src_row * 8u, 8u * sizeof(uint16_t));
                }
            }
        }
    };

    id<MTLBuffer> buf_dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    std::vector<uint32_t> phys_pt(PAGES);
    for (uint32_t i = 0; i < PAGES; ++i) phys_pt[i] = i;
    id<MTLBuffer> buf_phys_pt = [dev newBufferWithBytes:phys_pt.data() length:phys_pt.size() * 4 options:MTLResourceStorageModeShared];

    const uint32_t mask_base = KV_LEN - 8u;
    std::vector<uint32_t> dag(8u * 8u, 0u);
    const uint32_t dag_bits[8]  = {0x01u, 0x03u, 0x07u, 0x0Fu, 0x1Fu, 0x21u, 0x61u, 0xE1u};
    const uint32_t dag_depth[8] = {0u, 1u, 2u, 3u, 4u, 1u, 2u, 3u};
    for (uint32_t m = 0; m < 8u; ++m) {
        dag[m * 8u + 0u] = mask_base + m;
        dag[m * 8u + 1u] = mask_base + dag_depth[m];
        dag[m * 8u + 2u] = dag_bits[m];
    }
    id<MTLBuffer> buf_dag = [dev newBufferWithBytes:dag.data() length:dag.size() * 4 options:MTLResourceStorageModeShared];

    const uint32_t q_stride = 8u;
    std::vector<uint32_t> q_pt(Hkv * q_stride, 0u);
    std::vector<uint32_t> q_cnt = {3u, 3u};
    q_pt[0 * q_stride + 0] = 0u; q_pt[0 * q_stride + 1] = 2u; q_pt[0 * q_stride + 2] = 4u;
    q_pt[1 * q_stride + 0] = 1u; q_pt[1 * q_stride + 1] = 3u; q_pt[1 * q_stride + 2] = 4u;
    id<MTLBuffer> buf_qpt = [dev newBufferWithBytes:q_pt.data() length:q_pt.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_qcn = [dev newBufferWithBytes:q_cnt.data() length:q_cnt.size() * 4 options:MTLResourceStorageModeShared];

    struct Reg4DCase { uint32_t M, nq8; uint32_t splits, mask_mode; bool quest; const char* tag; };
    const Reg4DCase cases[] = {
        {1u, 1u, 1u, 0u, false, "M1_NQ1_s1"},
        {1u, 1u, 4u, 0u, false, "M1_NQ1_s4"},
        {2u, 2u, 4u, 0u, false, "M2_NQ2_s4"},
        {4u, 3u, 4u, 0u, false, "M4_NQ3_s4"},
        {5u, 2u, 4u, 0u, false, "M5_2xNQ2_s4"},
        {6u, 3u, 4u, 0u, false, "M6_2xNQ3_s4"},
        {8u, 3u, 4u, 0u, false, "M8_2xNQ3_causal"},
        {8u, 3u, 4u, 1u, false, "M8_2xNQ3_dag"},
        {4u, 3u, 2u, 0u, true,  "M4_NQ3_quest"},
    };

    double worst_attn_err = 0.0;
    NSUInteger max_reg4d_sram = 0;
    const std::vector<uint32_t> empty_u32;

    for (uint32_t kvq = 0u; kvq < 3u; ++kvq) {
        std::vector<uint8_t> k_slab, v_slab;
        std::vector<uint16_t> ks_slab, vs_slab;
        std::vector<double> k_deq, v_deq;
        pack_paged_slab(K_f32, KV_LEN, kvq, k_slab, ks_slab, k_deq);
        pack_paged_slab(V_f32, KV_LEN, kvq, v_slab, vs_slab, v_deq);
        id<MTLBuffer> bk  = [dev newBufferWithBytes:k_slab.data() length:k_slab.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv  = [dev newBufferWithBytes:v_slab.data() length:v_slab.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bks = [dev newBufferWithBytes:ks_slab.data() length:ks_slab.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bvs = [dev newBufferWithBytes:vs_slab.data() length:vs_slab.size() * 2 options:MTLResourceStorageModeShared];
        KvSlabTableTest tbl{};
        tbl.k_slab[0] = [bk gpuAddress]; tbl.v_slab[0] = [bv gpuAddress];
        tbl.ks_slab[0] = [bks gpuAddress]; tbl.vs_slab[0] = [bvs gpuAddress];
        id<MTLBuffer> btbl = [dev newBufferWithBytes:&tbl length:sizeof(tbl) options:MTLResourceStorageModeShared];

        for (const auto& c : cases) {
            MTLFunctionConstantValues* fcv = make_uattn_fcv(D, GQA, kvq);
            const char* reg4d_fn = (c.nq8 == 1u) ? "mometal_unified_attn_p1_reg4d_nq1"
                                 : (c.nq8 == 2u) ? "mometal_unified_attn_p1_reg4d_nq2"
                                                 : "mometal_unified_attn_p1_reg4d_nq3";
            id<MTLComputePipelineState> pso = make_pso(dev, lib_uattn, reg4d_fn, fcv);
            CHECK(pso != nil, "Failed to specialize p1_reg4d (%s kvq=%u)", c.tag, kvq);
            max_reg4d_sram = std::max(max_reg4d_sram, pso.staticThreadgroupMemoryLength);
            CHECK(pso.staticThreadgroupMemoryLength <= 8192u,
                  "p1_reg4d SRAM %lu B > 8,192 B (%s)", static_cast<unsigned long>(pso.staticThreadgroupMemoryLength), c.tag);

            UnifiedAttnParams p{};
            p.Q_batch = c.M;
            p.kv_len = KV_LEN;
            p.q_start_pos = (c.mask_mode == 1u) ? mask_base : (KV_LEN - c.M);
            p.num_splits = c.splits;
            p.scale_log2 = scale_log2;
            p.mask_mode = c.mask_mode;
            p.mask_base_pos = (c.mask_mode == 1u) ? mask_base : p.q_start_pos;
            p.min_q_pos = p.q_start_pos;
            p.max_q_pos = KV_LEN - 1u;
            p.use_page_table = c.quest ? 3u : 2u;
            p.num_active_pages = c.quest ? 3u : 0u;
            p.page_table_stride = c.quest ? q_stride : 0u;
            p.num_q_heads = Hq; p.num_kv_heads = Hkv; p.head_dim = D;
            p.flags = UATTN_FLAG_HAS_GATE | (c.quest ? UATTN_FLAG_PAGE_COUNTS : 0u);

            std::vector<float> q_sub(Q_f32.begin(), Q_f32.begin() + static_cast<size_t>(c.M) * Hq * D);
            std::vector<float> z_sub(Z_f32.begin(), Z_f32.begin() + static_cast<size_t>(c.M) * Hq * D);
            id<MTLBuffer> bq = [dev newBufferWithBytes:q_sub.data() length:q_sub.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bz = [dev newBufferWithBytes:z_sub.data() length:z_sub.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bout = [dev newBufferWithLength:c.M * Hq * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bpo  = (c.splits > 1u) ? [dev newBufferWithLength:c.M * Hq * c.splits * D * 2 options:MTLResourceStorageModeShared] : bout;
            id<MTLBuffer> blse = [dev newBufferWithLength:c.M * Hq * c.splits * 4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:bk usage:MTLResourceUsageRead]; [enc useResource:bv usage:MTLResourceUsageRead];
            [enc useResource:bks usage:MTLResourceUsageRead]; [enc useResource:bvs usage:MTLResourceUsageRead];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:btbl offset:0 atIndex:1]; [enc setBuffer:buf_phys_pt offset:0 atIndex:2];
            [enc setBuffer:buf_dummy offset:0 atIndex:3]; [enc setBuffer:buf_dummy offset:0 atIndex:4]; [enc setBuffer:bz offset:0 atIndex:5];
            [enc setBuffer:bpo offset:0 atIndex:6]; [enc setBuffer:blse offset:0 atIndex:7]; [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc setBuffer:(c.mask_mode == 1u ? buf_dag : buf_dummy) offset:0 atIndex:9];
            [enc setBuffer:(c.quest ? buf_qpt : buf_dummy) offset:0 atIndex:10];
            [enc setBuffer:(c.quest ? buf_qcn : buf_dummy) offset:0 atIndex:11];
            [enc setBuffer:buf_dummy offset:0 atIndex:12]; [enc setBuffer:buf_dummy offset:0 atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(c.M * GQA, c.nq8 * 8u), Hkv, c.splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (c.splits > 1u) {
                [enc setComputePipelineState:pso_p2];
                [enc setBuffer:bpo offset:0 atIndex:0]; [enc setBuffer:blse offset:0 atIndex:1];
                [enc setBuffer:bz offset:0 atIndex:2];  [enc setBuffer:bout offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, c.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "p1_reg4d CB failed (%s kvq=%u)", c.tag, kvq);

            UnifiedAttnParams p_ref = p;
            p_ref.use_page_table = c.quest ? 1u : 0u;
            const std::vector<double> ref = cpu_unified_attn_ref(
                q_sub, k_deq, v_deq, z_sub, p_ref,
                c.mask_mode == 1u ? dag : empty_u32,
                c.quest ? q_pt : empty_u32,
                c.quest ? q_cnt : empty_u32);
            const float* got = reinterpret_cast<const float*>(bout.contents);
            double max_err = 0.0; uint32_t nans = 0u;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(got[i])) { ++nans; continue; }
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
            }
            worst_attn_err = std::max(worst_attn_err, max_err);
            CHECK(nans == 0u, "p1_reg4d produced %u NaNs (%s kvq=%u)", nans, c.tag, kvq);
            CHECK(max_err < 2e-3, "p1_reg4d max_err=%.3e >= 2e-3 (%s kvq=%u)", max_err, c.tag, kvq);
        }
    }

    // Overflow guard: KV_LEN = 1024, one split, Q = 0, K = 0, V = 80. An FP16 sum of 80 * 1024 = 81,920 would overflow.
    {
        constexpr uint32_t KV_OVF = 1024u, P_OVF = KV_OVF / 32u;
        std::vector<float> k_zero(KV_OVF * Hkv * D, 0.0f), v_big(KV_OVF * Hkv * D, 80.0f);
        std::vector<uint8_t> ks_b, vs_b; std::vector<uint16_t> ks_sb, vs_sb; std::vector<double> kd, vd;
        pack_paged_slab(k_zero, KV_OVF, 0u, ks_b, ks_sb, kd);
        pack_paged_slab(v_big,  KV_OVF, 0u, vs_b, vs_sb, vd);
        id<MTLBuffer> bk = [dev newBufferWithBytes:ks_b.data() length:ks_b.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv = [dev newBufferWithBytes:vs_b.data() length:vs_b.size() options:MTLResourceStorageModeShared];
        KvSlabTableTest tbl{}; tbl.k_slab[0] = [bk gpuAddress]; tbl.v_slab[0] = [bv gpuAddress];
        id<MTLBuffer> btbl = [dev newBufferWithBytes:&tbl length:sizeof(tbl) options:MTLResourceStorageModeShared];
        std::vector<uint32_t> pt_ovf(P_OVF); for (uint32_t i = 0; i < P_OVF; ++i) pt_ovf[i] = i;
        id<MTLBuffer> bpt = [dev newBufferWithBytes:pt_ovf.data() length:pt_ovf.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bq  = [dev newBufferWithLength:Hq * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo  = [dev newBufferWithLength:Hq * D * 4 options:MTLResourceStorageModeShared];
        MTLFunctionConstantValues* fcv = make_uattn_fcv(D, GQA, 0u);
        id<MTLComputePipelineState> pso = make_pso(dev, lib_uattn, "mometal_unified_attn_p1_reg4d_nq1", fcv);
        UnifiedAttnParams p{}; p.Q_batch = 1u; p.kv_len = KV_OVF; p.q_start_pos = KV_OVF - 1u; p.num_splits = 1u;
        p.scale_log2 = scale_log2; p.use_page_table = 2u; p.num_q_heads = Hq; p.num_kv_heads = Hkv; p.head_dim = D;
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc useResource:bk usage:MTLResourceUsageRead]; [enc useResource:bv usage:MTLResourceUsageRead];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:btbl offset:0 atIndex:1]; [enc setBuffer:bpt offset:0 atIndex:2];
        [enc setBuffer:buf_dummy offset:0 atIndex:3]; [enc setBuffer:buf_dummy offset:0 atIndex:4]; [enc setBuffer:buf_dummy offset:0 atIndex:5];
        [enc setBuffer:bo offset:0 atIndex:6]; [enc setBuffer:buf_dummy offset:0 atIndex:7]; [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc setBuffer:buf_dummy offset:0 atIndex:9]; [enc setBuffer:buf_dummy offset:0 atIndex:10];
        [enc setBuffer:buf_dummy offset:0 atIndex:11]; [enc setBuffer:buf_dummy offset:0 atIndex:12]; [enc setBuffer:buf_dummy offset:0 atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(1, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const float* got = reinterpret_cast<const float*>(bo.contents);
        double ovf_err = 0.0;
        for (uint32_t i = 0; i < Hq * D; ++i) {
            CHECK(std::isfinite(got[i]), "p1_reg4d HALF_O overflowed to Inf/NaN on uniform 1024x80 test");
            ovf_err = std::max(ovf_err, std::fabs(static_cast<double>(got[i]) - 80.0));
        }
        CHECK(ovf_err < 1e-3, "p1_reg4d FP32 uniform 1024x80 err=%.4e >= 1e-3", ovf_err);
    }

    std::printf("    p1_reg4d (27 configs: KV16/8/4 x M1..8 x causal/DAG/Quest + 1024x80 FP32 uniform): worst=%.3e (<2e-3), SRAM=%lu B\n",
                worst_attn_err, static_cast<unsigned long>(max_reg4d_sram));
    return true;
}

static bool test_lmhead_max_m16_parity(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib_common) {
    struct ArgmaxOutHost { uint32_t idx; float val; };
    struct QmmParamsHost { uint32_t M, N, K, add_residual; };
    const uint32_t K = 512u, N = 160u;
    const uint32_t KW = K >> 3, KG = K >> 6;
    const uint32_t n_tg = (N + 31u) / 32u;

    std::mt19937_64 rng(0x351616ull);
    std::uniform_int_distribution<uint32_t> qdist(0u, 15u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint32_t> W(size_t(N) * KW, 0u);
    std::vector<uint16_t> S(size_t(N) * KG, 0u);
    std::vector<uint16_t> B(size_t(N) * KG, 0u);
    std::vector<double> W_f64(size_t(N) * K, 0.0);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < KG; ++g) {
            const float sc = 0.03f + 0.01f * static_cast<float>(n % 5u);
            const float bi = -7.5f * sc + 0.02f * fdist(rng);
            const uint16_t sb = f32_to_bf16(sc), bb = f32_to_bf16(bi);
            S[size_t(n) * KG + g] = sb;
            B[size_t(n) * KG + g] = bb;
            const double sd = bf16_to_f32(sb), bd = bf16_to_f32(bb);
            for (uint32_t j = 0; j < 64u; ++j) {
                const uint32_t k = g * 64u + j;
                const uint32_t qv = qdist(rng);
                W[size_t(n) * KW + (k >> 3)] |= (qv << ((k & 7u) * 4u));
                W_f64[size_t(n) * K + k] = sd * static_cast<double>(qv) + bd;
            }
        }
    }

    id<MTLBuffer> buf_w = [dev newBufferWithBytes:W.data() length:W.size() * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_s = [dev newBufferWithBytes:S.data() length:S.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_b = [dev newBufferWithBytes:B.data() length:B.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_y = [dev newBufferWithLength:16u * N * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_p = [dev newBufferWithLength:16u * n_tg * sizeof(ArgmaxOutHost) options:MTLResourceStorageModeShared];

    double worst_err = 0.0;
    for (int aligned = 0; aligned <= 1; ++aligned) {
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        bool a16 = (aligned != 0);
        [fcv setConstantValue:&a16 type:MTLDataTypeBool atIndex:0];
        id<MTLComputePipelineState> pso = make_pso(dev, lib_common, "mma_qmm16_lmhead_max_f16x_unified", fcv);
        CHECK(pso != nil && pso.maxTotalThreadsPerThreadgroup >= 256u,
              "mma_qmm16_lmhead_max_f16x_unified failed to build (a16=%d)", aligned);

        for (uint32_t M : {9u, 12u, 16u}) {
            std::vector<uint16_t> X_h(size_t(M) * K);
            std::vector<double> X_d(size_t(M) * K);
            for (size_t i = 0; i < X_h.size(); ++i) {
                const float v = fdist(rng);
                X_h[i] = f32_to_f16(v);
                X_d[i] = f16_to_f32(X_h[i]);
            }
            id<MTLBuffer> buf_x = [dev newBufferWithBytes:X_h.data() length:X_h.size() * 2u options:MTLResourceStorageModeShared];

            std::vector<double> ref(size_t(M) * N, 0.0);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += X_d[size_t(m) * K + k] * W_f64[size_t(n) * K + k];
                    ref[size_t(m) * N + n] = acc;
                }

            for (uint32_t skip = 0u; skip <= 1u; ++skip) {
                std::fill_n(reinterpret_cast<float*>(buf_y.contents), 16u * N, -777.0f);
                const QmmParamsHost qp{M, N, K, skip};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_w offset:0 atIndex:0];
                [enc setBuffer:buf_s offset:0 atIndex:1];
                [enc setBuffer:buf_b offset:0 atIndex:2];
                [enc setBuffer:buf_x offset:0 atIndex:3];
                [enc setBuffer:buf_y offset:0 atIndex:4];
                [enc setBuffer:buf_p offset:0 atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const float* got_y = reinterpret_cast<const float*>(buf_y.contents);
                const ArgmaxOutHost* got_p = reinterpret_cast<const ArgmaxOutHost*>(buf_p.contents);
                if (skip == 0u) {
                    for (size_t i = 0; i < size_t(M) * N; ++i) {
                        const double err = std::fabs(static_cast<double>(got_y[i]) - ref[i]);
                        worst_err = std::max(worst_err, err);
                    }
                } else {
                    for (size_t i = 0; i < size_t(M) * N; ++i)
                        CHECK(got_y[i] == -777.0f, "skip_logits=1 wrote to Y[%zu]", i);
                }
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t tg = 0; tg < n_tg; ++tg) {
                        uint32_t best_i = tg * 32u;
                        double best_v = -1e30;
                        for (uint32_t n = tg * 32u; n < std::min(N, (tg + 1u) * 32u); ++n) {
                            if (ref[size_t(m) * N + n] > best_v) { best_v = ref[size_t(m) * N + n]; best_i = n; }
                        }
                        const ArgmaxOutHost& p = got_p[size_t(m) * n_tg + tg];
                        CHECK(p.idx == best_i, "lmhead_max_m16 argmax mismatch (a16=%d M=%u skip=%u m=%u tg=%u): got=%u ref=%u",
                              aligned, M, skip, m, tg, p.idx, best_i);
                        worst_err = std::max(worst_err, std::fabs(static_cast<double>(p.val) - best_v));
                    }
                }
            }
        }
    }
    CHECK(worst_err < 1e-2, "mma_qmm16_lmhead_max_f16x_unified max_err=%.4e >= 1e-2", worst_err);
    std::printf("    mma_qmm16_lmhead_max_f16x_unified (M=9,12,16 x a16=0/1 x skip=0/1): max_err=%.3e, argmax exact 100%%\n", worst_err);
    return true;
}

template <typename Fn>
void run_test(const char* name, Fn&& fn) {
    std::printf("[RUN ] %s\n", name);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = fn();
    const double ms = elapsed_ms(t0);
    if (ok) {
        g_passed++;
        std::printf("[PASS] %s (%.2f ms)\n", name, ms);
    } else {
        g_failed++;
        std::printf("[FAIL] %s (%.2f ms)\n", name, ms);
    }
}

// ============================================================================
// Defect #50: 512-thread (<16u>) vs 1024-thread (<32u>) delta-rule twins parity (qwen4_batch.metal)
// ============================================================================
bool test_q4b_gdn_512t_twins_parity(id<MTLDevice> dev, id<MTLCommandQueue> q, const std::string& shader_dir) {
    double cms = 0.0;
    std::string cerr;
    id<MTLLibrary> lib_q4b = compile_metal_file(dev, shader_dir + "/qwen4_batch.metal", false, cms, cerr);
    CHECK(lib_q4b != nil, "Failed to compile qwen4_batch.metal: %s", cerr.c_str());

    constexpr uint32_t B = 2u, S = 4u, Hk = 2u, Hv = 4u, Dk = 128u, Dv = 128u;
    MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
    uint32_t u_hk = Hk, u_hv = Hv;
    bool b_sig = true;
    [fcv setConstantValue:&u_hk type:MTLDataTypeUInt atIndex:mi::fc::FC_GDN_HK];
    [fcv setConstantValue:&u_hv type:MTLDataTypeUInt atIndex:mi::fc::FC_GDN_HV];
    [fcv setConstantValue:&b_sig type:MTLDataTypeBool atIndex:mi::fc::FC_GATE_SIGMOID];

    id<MTLComputePipelineState> p_rec32 = make_pso(dev, lib_q4b, "q4b_gdn_recurrence_batch_1024", fcv);
    id<MTLComputePipelineState> p_rec16 = make_pso(dev, lib_q4b, "q4b_gdn_recurrence_batch_512", fcv);
    id<MTLComputePipelineState> p_ver32 = make_pso(dev, lib_q4b, "q4b_gdn_rec_verify_batch_1024", fcv);
    id<MTLComputePipelineState> p_ver16 = make_pso(dev, lib_q4b, "q4b_gdn_rec_verify_batch_512", fcv);
    id<MTLComputePipelineState> p_com32 = make_pso(dev, lib_q4b, "q4b_gdn_commit_batch_1024", fcv);
    id<MTLComputePipelineState> p_com16 = make_pso(dev, lib_q4b, "q4b_gdn_commit_batch_512", fcv);
    CHECK(p_rec32 && p_rec16 && p_ver32 && p_ver16 && p_com32 && p_com16,
          "Failed to build 512t/1024t GDN twin PSOs");

    struct Q4bSlotPtrsHost { uint64_t slot[16]; };
    struct Q4bGdnParamsHost { uint32_t B, Dk, Dv, conv_off, ssm_off; float eps_qk, eps_norm; uint32_t S; };
    struct Q4bGdnCommitHost { uint32_t B, S, Dk, Dv, conv_off, ssm_off, keep[16]; };

    uint64_t rng = 0x51251200ABCDEF01ull;
    auto rf = [&]() {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= (z >> 31);
        return (static_cast<float>(z & 0xFFFFu) / 32767.5f - 1.0f) * 0.25f;
    };
    const size_t M = B * S;
    std::vector<float> qv(M * Hk * Dk), kv(M * Hk * Dk), vv(M * Hv * Dv), zv(M * Hv * Dv);
    std::vector<float> gv(M * Hv), bv(M * Hv);
    std::vector<uint16_t> nw(Dv);
    for (float& x : qv) x = rf();
    for (float& x : kv) x = rf();
    for (float& x : vv) x = rf();
    for (float& x : zv) x = rf();
    for (float& x : gv) x = -0.1f - std::fabs(rf());
    for (float& x : bv) x = 0.05f + std::fabs(rf());
    for (uint16_t& x : nw) x = f32_to_bf16(1.0f + rf() * 0.1f);

    const size_t ssm_floats = static_cast<size_t>(Hv) * Dk * Dv;
    std::vector<float> init_s0(ssm_floats), init_s1(ssm_floats);
    for (float& x : init_s0) x = rf() * 0.1f;
    for (float& x : init_s1) x = rf() * 0.1f;

    auto mk = [&](const void* ptr, size_t n) {
        return [dev newBufferWithBytes:ptr length:n options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> bq = mk(qv.data(), qv.size() * 4), bk = mk(kv.data(), kv.size() * 4);
    id<MTLBuffer> bv_buf = mk(vv.data(), vv.size() * 4), bz = mk(zv.data(), zv.size() * 4);
    id<MTLBuffer> bg = mk(gv.data(), gv.size() * 4), bb = mk(bv.data(), bv.size() * 4);
    id<MTLBuffer> bnw = mk(nw.data(), nw.size() * 2);

    auto run_pair = [&](id<MTLComputePipelineState> p32, id<MTLComputePipelineState> p16, int mode) -> double {
        id<MTLBuffer> s32_0 = mk(init_s0.data(), ssm_floats * 4), s32_1 = mk(init_s1.data(), ssm_floats * 4);
        id<MTLBuffer> s16_0 = mk(init_s0.data(), ssm_floats * 4), s16_1 = mk(init_s1.data(), ssm_floats * 4);
        id<MTLBuffer> o32 = [dev newBufferWithLength:M * Hv * Dv * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> o16 = [dev newBufferWithLength:M * Hv * Dv * 2 options:MTLResourceStorageModeShared];
        std::memset(o32.contents, 0, o32.length);
        std::memset(o16.contents, 0, o16.length);

        auto go = [&](id<MTLComputePipelineState> pso, uint32_t tg, id<MTLBuffer> sl0, id<MTLBuffer> sl1, id<MTLBuffer> ob) {
            Q4bSlotPtrsHost sp{};
            sp.slot[0] = sl0.gpuAddress;
            sp.slot[1] = sl1.gpuAddress;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:sl0 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
            [enc useResource:sl1 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
            [enc setComputePipelineState:pso];
            if (mode == 2) {
                Q4bGdnCommitHost cp{B, S, Dk, Dv, 0u, 0u, {3u, 2u}};
                bind_buffers(enc, {bk, bv_buf, bg, bb});
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            } else {
                Q4bGdnParamsHost gp{B, Dk, Dv, 0u, 0u, 1e-6f, 1e-6f, (mode == 0) ? 1u : S};
                bind_buffers(enc, {bq, bk, bv_buf, bg, bb, bz, bnw});
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                [enc setBuffer:ob offset:0 atIndex:8];
                [enc setBytes:&gp length:sizeof(gp) atIndex:9];
            }
            [enc dispatchThreadgroups:MTLSizeMake(Hv, B, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        go(p32, 1024u, s32_0, s32_1, o32);
        go(p16, 512u,  s16_0, s16_1, o16);

        double max_d = 0.0;
        if (mode != 2) {
            const size_t n_out = ((mode == 0) ? B : M) * Hv * Dv;
            const __fp16* a = reinterpret_cast<const __fp16*>(o32.contents);
            const __fp16* b = reinterpret_cast<const __fp16*>(o16.contents);
            for (size_t i = 0; i < n_out; ++i) max_d = std::max(max_d, std::fabs(double(a[i]) - double(b[i])));
        }
        const float* a0 = reinterpret_cast<const float*>(s32_0.contents);
        const float* b0 = reinterpret_cast<const float*>(s16_0.contents);
        const float* a1 = reinterpret_cast<const float*>(s32_1.contents);
        const float* b1 = reinterpret_cast<const float*>(s16_1.contents);
        for (size_t i = 0; i < ssm_floats; ++i) {
            max_d = std::max(max_d, std::fabs(double(a0[i]) - double(b0[i])));
            max_d = std::max(max_d, std::fabs(double(a1[i]) - double(b1[i])));
        }
        return max_d;
    };

    const double d_rec = run_pair(p_rec32, p_rec16, 0);
    const double d_ver = run_pair(p_ver32, p_ver16, 1);
    const double d_com = run_pair(p_com32, p_com16, 2);
    CHECK(d_rec < 1e-4 && d_ver < 1e-4 && d_com < 1e-4,
          "512t vs 1024t GDN twins diverged: rec=%.3e ver=%.3e com=%.3e", d_rec, d_ver, d_com);
    std::printf("    512t vs 1024t GDN twins parity: rec=%.2e ver=%.2e com=%.2e\n", d_rec, d_ver, d_com);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string shader_dir = (argc > 1) ? std::string(argv[1]) : std::string("shaders");
        mi::MetalContext ctx;
        id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
        if (!dev) {
            std::fprintf(stderr, "FATAL: No Metal GPU device available.\n");
            return 1;
        }
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.queue();
        if (!q) {
            std::fprintf(stderr, "FATAL: Failed to create MTLCommandQueue.\n");
            return 1;
        }

        std::printf("=== GPU kernel tests: parity against FP64 references ===\n");
        std::printf("Device: %s\n", [[dev name] UTF8String]);

        id<MTLLibrary> lib_common  = nil;
        id<MTLLibrary> lib_uattn   = nil;
        id<MTLLibrary> lib_qwen38  = nil;
        id<MTLLibrary> lib_dflash  = nil;
        id<MTLLibrary> lib_tfc_gdn = nil;

        run_test("1. Compile every .metal shader (MTLMathModeRelaxed) + vision LayerNorm parity + MTLBinaryArchive warm hit", [&]() {
            return test_compile_all_and_binary_archive(dev, q, shader_dir, lib_common, lib_uattn, lib_qwen38, lib_dflash, lib_tfc_gdn);
        });

        if (lib_common && lib_uattn && lib_qwen38 && lib_dflash && lib_tfc_gdn) {
            run_test("2. mometal_unified_attn_p1_2d_bq48 (M=4/8, KV16/8/4, causal/tree/Quest, sharp, SRAM<=16KiB)", [&]() {
                return test_unified_attn_p1_2d_bq48(dev, q, lib_uattn);
            });
            run_test("3. mometal_unified_attn_p1_m1_reg (M=1, KV16/8/4, splits=1/4, gate, sharp)", [&]() {
                return test_unified_attn_p1_m1_reg(dev, q, lib_uattn);
            });
            run_test("4. Offline TFC GDN WY chunk factor + recurrence (M=128, colinear beta=1.9, g=0)", [&]() {
                return test_gdn_wy_chunk_prefill_m128(dev, q, lib_tfc_gdn);
            });
            run_test("5. Production tfc_gdn_tree_wy_verify_m8 + offline TFC commit (non-DFS tree + g=0 + in-place)", [&]() {
                return test_gdn_tree_wy_verify_and_commit(dev, q, lib_qwen38, lib_tfc_gdn);
            });
            run_test("6. Offline dflash kp_conv_prep + qkv_fused parity", [&]() {
                return test_dflash_fused_parity(dev, q, lib_dflash);
            });
            run_test("7. Apple7/Apple8 clamped-TG parity (sk_reduce_rmsnorm, sk_reduce_dual_norm, rmsnorm_dual)", [&]() {
                return test_clamped_tg_sk_reduce_and_dual_norm(dev, q, lib_common);
            });
            run_test("8. Metal 4 mpp::tensor_ops::matmul2d Q4 GEMM parity (tiled, swiglu, lmhead_max)", [&]() {
                return test_metal4_matmul2d_q4_parity(dev, q, shader_dir);
            });
            run_test("9. mometal_unified_attn_p1_reg4d (M=1..8, KV16/8/4, causal/DAG/Quest/overflow) + qmv_mr (M=2..4)", [&]() {
                return test_reg4d_parity(dev, q, lib_uattn);
            });
            run_test("10. mma_qmm16_lmhead_max_f16x_unified (M=9,12,16 x a16=0/1 x skip_logits=0/1)", [&]() {
                return test_lmhead_max_m16_parity(dev, q, lib_common);
            });
            run_test("11. Defect #50: 512-thread (<16u>) vs 1024-thread (<32u>) delta-rule GDN twins parity", [&]() {
                return test_q4b_gdn_512t_twins_parity(dev, q, shader_dir);
            });
        } else {
            std::fprintf(stderr, "Skipping kernel execution tests due to shader compile failure.\n");
            g_failed += 9;
        }

        std::printf("=== GPU Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
        return (g_failed == 0) ? 0 : 1;
    }
}
