// macOS 27+ e5bundle FLAT single-copy path e2e test.
//
// Usage: flat_e2e <mlmodelc_dir> <artifact_weights.bin> <src_flat.bin> <M> <x_seed>
//
// 1. Parses the source .mlmodelc with the REAL parse_source_4bit (ane_share.mm).
// 2. mmaps the ANED-materialized e5 weights.bin, parses sections with the REAL
//    parse_e5_weight_sections, and binds it with the REAL verify_and_bind_e5_flat
//    (fail-closed bit-exact fingerprint verify of all 16 linears).
// 3. Compiles the real shaders/common.metal and dispatches the new flat kernels
//    (ane_flat_gateup_tiled -> swiglu_f32_to_f16 -> ane_flat_down_tiled_sk ->
//    mma_qmm8_sk_reduce) exactly like Qwen38Model::encode_mlp_q4.
// 4. Compares against an FP32 CPU reference that mirrors the GPU arithmetic
//    (fp16-rounded scale/weights/act, fp32 accumulation).
//
// Build (from repo root):
//   clang++ -O2 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
//     -I src scripts/flat_e2e.mm src/metal_ctx.mm -o /tmp/flat_e2e_test

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/mman.h>
#include <unistd.h>

#include "metal_ctx.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// Pull in the real ANE-share implementation (anonymous-namespace helpers included).
#include "ane_share.mm"

namespace fs = std::filesystem;
using namespace mi;

namespace mi {
// Stub for the symbol metal_ctx.mm needs (real one lives in safetensors.mm).
std::string read_file_to_string(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
} // namespace mi

// Must match common.metal / qwen38.mm layout exactly.
struct AneShareParams {
    uint32_t M;
    uint32_t HID;
    uint32_t INTER;
    uint32_t SUB;
    uint32_t DK;
    uint32_t n_subblocks;
    uint32_t lin_base_w[16];
    uint32_t lin_chunk_w[16];
    uint32_t lin_hdr_w[16];
    uint32_t ane_flat;
    uint32_t lin_flat_base_w[16];
};
struct QmmSkParams { uint32_t M, N, K, add_residual, sk; };

static uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
static _Float16 r16(float v) { return (_Float16)v; }

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 6) {
            std::fprintf(stderr, "usage: %s <mlmodelc_dir> <artifact> <src_flat.bin> <M> <x_seed>\n", argv[0]);
            return 2;
        }
        std::string mdir = argv[1];
        std::string art  = argv[2];
        std::string srcp = argv[3];
        uint32_t M       = (uint32_t)atoi(argv[4]);
        uint64_t seed    = (uint64_t)strtoull(argv[5], nullptr, 10);
        const uint32_t HID = 5120, INTER = 17408;

        MetalContext ctx;
        id<MTLDevice> dev = ctx.device();
        if (!dev) { std::fprintf(stderr, "no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = ctx.queue();
        long page_sz = sysconf(_SC_PAGESIZE);

        // ---- 1. Parse source model (REAL parser) ----
        ParsedMlpSource src;
        if (!parse_source_4bit(mdir, HID, INTER, src)) {
            std::fprintf(stderr, "[FAIL] parse_source_4bit(%s)\n", mdir.c_str());
            return 1;
        }
        std::fprintf(stderr, "[ok] source: n_linears=%u hid=%u inter=%u sub=%u dk=%u nsb=%u lut4=%d nonuniform=%d\n",
                     src.n_linears, src.hidden_size, src.intermediate_size, src.sub_size,
                     src.dk_size, src.n_subblocks, (int)src.is_lut4, (int)src.is_nonuniform_lut);

        // ---- 2. Parse + bind the e5 artifact (REAL code) ----
        int fd = open(art.c_str(), O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "[FAIL] open artifact\n"); return 1; }
        struct stat st{};
        fstat(fd, &st);
        size_t fsz = (size_t)st.st_size;
        size_t asz = ((fsz + (size_t)page_sz - 1) / (size_t)page_sz) * (size_t)page_sz;
        void* aptr = mmap(nullptr, asz, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (aptr == MAP_FAILED) { std::fprintf(stderr, "[FAIL] mmap artifact\n"); return 1; }
        std::vector<E5Section> secs;
        std::string why;
        if (!parse_e5_weight_sections((const uint8_t*)aptr, fsz, secs, why)) {
            std::fprintf(stderr, "[FAIL] parse_e5_weight_sections: %s\n", why.c_str());
            return 1;
        }
        std::fprintf(stderr, "[ok] artifact sections: %zu\n", secs.size());

        AneShareLayer layer;
        if (!verify_and_bind_e5_flat(dev, ctx, (size_t)page_sz, mdir, src, art, secs, layer)) {
            std::fprintf(stderr, "[FAIL] verify_and_bind_e5_flat (bit-exact check failed)\n");
            return 1;
        }
        std::fprintf(stderr, "[ok] flat bind: 16 linears bit-exact, payload word bases:");
        for (int i = 0; i < 16; ++i) std::fprintf(stderr, " %u", layer.lin_flat_base_w[i]);
        std::fprintf(stderr, "\n");

        // ---- 3. Compile shaders + build buffers ----
        fs::path sh = fs::path(__FILE__).parent_path().parent_path() / "shaders" / "common.metal";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:slurp(sh.string()).c_str()]
                                                 options:nil error:&err];
        if (!lib) { std::fprintf(stderr, "[FAIL] shader compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        const uint32_t SUB = src.sub_size, DK = src.dk_size;
        auto pso = [&](const char* name) -> id<MTLComputePipelineState> {
            uint32_t fc[6] = {HID, INTER, SUB, DK, (uint32_t)src.n_subblocks, 0};
            MTLFunctionConstantValues* cvs = [[MTLFunctionConstantValues alloc] init];
            for (int i = 0; i < 5; ++i) [cvs setConstantValue:&fc[i] type:MTLDataTypeUInt atIndex:i];
            NSError* e2 = nil;
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                            constantValues:cvs error:&e2];
            if (!fn) { std::fprintf(stderr, "[FAIL] func %s: %s\n", name, e2.localizedDescription.UTF8String); exit(1); }
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!p) { std::fprintf(stderr, "[FAIL] pso %s: %s\n", name, e2.localizedDescription.UTF8String); exit(1); }
            return p;
        };
        id<MTLComputePipelineState> p_gu  = pso("ane_flat_gateup_tiled");
        id<MTLComputePipelineState> p_sw  = pso("swiglu_f32_to_f16");
        id<MTLComputePipelineState> p_dn  = pso("ane_flat_down_tiled_sk");
        id<MTLComputePipelineState> p_red = pso("mma_qmm8_sk_reduce");

        const uint32_t n_q = 2u * src.n_subblocks;
        uint32_t sk = 1;
        for (uint32_t cand : {n_q, n_q / 2u, 2u, 1u})
            if (cand >= 1u && cand <= n_q && n_q % cand == 0u) { sk = cand; break; }
        std::fprintf(stderr, "[ok] dispatch: M=%u sk=%u (n_q=%u)\n", M, sk, n_q);

        id<MTLBuffer> buf_x   = ctx.alloc_shared((size_t)M * HID * sizeof(_Float16));
        id<MTLBuffer> buf_act = ctx.alloc_private((size_t)M * INTER * sizeof(_Float16));
        id<MTLBuffer> buf_g   = ctx.alloc_shared((size_t)M * INTER * sizeof(float));
        id<MTLBuffer> buf_u   = ctx.alloc_private((size_t)M * INTER * sizeof(float));
        id<MTLBuffer> buf_part = ctx.alloc_private((size_t)sk * M * HID * sizeof(float));
        id<MTLBuffer> buf_y   = ctx.alloc_shared((size_t)M * HID * sizeof(float));

        // Deterministic input
        std::vector<float> x(M * (size_t)HID);
        uint64_t s = seed;
        auto rnd = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (float)((s >> 33) & 0xFFFFFF) / (float)(1 << 24) * 2.0f - 1.0f; };
        for (auto& v : x) v = rnd() * 0.25f;
        std::vector<_Float16> x16(x.size());
        for (size_t i = 0; i < x.size(); ++i) x16[i] = r16(x[i]);
        memcpy([buf_x contents], x16.data(), x16.size() * sizeof(_Float16));

        AneShareParams ap{};
        ap.M = M; ap.HID = HID; ap.INTER = INTER; ap.SUB = SUB;
        ap.DK = DK; ap.n_subblocks = src.n_subblocks;
        ap.ane_flat = 1;
        memcpy(ap.lin_flat_base_w, layer.lin_flat_base_w, sizeof(ap.lin_flat_base_w));

        uint32_t m_tiles = ceil_div(M, 64u);
        uint32_t n_elem  = M * INTER;
        QmmSkParams sp{M, HID, INTER, 0, sk};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_gu];
        [enc setBuffer:layer.hwx_buf offset:0 atIndex:0];
        [enc setBuffer:layer.buf_scales_offs offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBuffer:buf_g offset:0 atIndex:3];
        [enc setBuffer:buf_u offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(INTER, 64u), m_tiles, 2u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_sw];
        [enc setBuffer:buf_g offset:0 atIndex:0];
        [enc setBuffer:buf_u offset:0 atIndex:1];
        [enc setBuffer:buf_act offset:0 atIndex:2];
        [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_dn];
        [enc setBuffer:layer.hwx_buf offset:0 atIndex:0];
        [enc setBuffer:layer.buf_scales_offs offset:0 atIndex:1];
        [enc setBuffer:buf_act offset:0 atIndex:2];
        [enc setBuffer:buf_part offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(HID, 64u), m_tiles, sk)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:buf_part offset:0 atIndex:0];
        [enc setBuffer:buf_y offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(M * HID, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { std::fprintf(stderr, "[FAIL] %s\n", cb.error.localizedDescription.UTF8String); return 1; }
        std::fprintf(stderr, "[ok] gpu done\n");

        // ---- 4. CPU reference (mirrors GPU arithmetic) ----
        std::ifstream sf(srcp, std::ios::binary);
        if (!sf) { std::fprintf(stderr, "[FAIL] open src_flat.bin\n"); return 1; }
        auto rd = [&](void* p, size_t n) { sf.read((char*)p, (std::streamsize)n); return (bool)sf; };

        std::vector<std::vector<uint8_t>> pays(16);
        std::vector<std::vector<float>> scs(16);
        std::vector<std::pair<uint32_t, uint32_t>> dims(16);
        for (uint32_t li = 0; li < 16; ++li) {
            uint32_t O, K;
            if (!rd(&O, 4) || !rd(&K, 4)) { std::fprintf(stderr, "[FAIL] src hdr li=%u\n", li); return 1; }
            dims[li] = {O, K};
            pays[li].resize((size_t)O * K / 2);
            scs[li].resize(O);
            if (!rd(pays[li].data(), pays[li].size()) || !rd(scs[li].data(), O * 4)) {
                std::fprintf(stderr, "[FAIL] src data li=%u\n", li); return 1;
            }
        }
        // GPU decode: w = q * round_fp16(sc) + (1024 - 1032) * round_fp16(sc) -> (q) * sc16
        auto dq16 = [&](uint32_t li, uint32_t o, uint32_t k) -> float {
            uint32_t K = dims[li].second;
            uint8_t b = pays[li][(size_t)o * (K / 2) + (k >> 1)];
            uint32_t n = (k & 1u) ? (b >> 4) : (b & 0xFu);
            int16_t qv = (n >= 8u) ? (int16_t)n - 16 : (int16_t)n;
            return (float)qv * (float)r16(scs[li][o]);
        };

        std::vector<float> gate(M * (size_t)INTER), up(M * (size_t)INTER);
        for (uint32_t m = 0; m < M; ++m) {
            const _Float16* xm = x16.data() + m * HID;
            for (uint32_t sb = 0; sb < src.n_subblocks; ++sb) {
                for (uint32_t o = 0; o < SUB; ++o) {
                    float g = 0, u = 0;
                    for (uint32_t k = 0; k < HID; ++k) {
                        g += dq16(4 * sb + 0, o, k) * (float)xm[k];
                        u += dq16(4 * sb + 1, o, k) * (float)xm[k];
                    }
                    gate[m * (size_t)INTER + sb * SUB + o] = g;
                    up[m * (size_t)INTER + sb * SUB + o]   = u;
                }
            }
        }
        std::vector<float> act(M * (size_t)INTER);
        for (size_t i = 0; i < act.size(); ++i) {
            float g = gate[i];
            float s_ = 1.0f / (1.0f + expf(-g));
            act[i] = (float)r16(g * s_ * up[i]);  // kernel: _Float16(silu_f32(gate)*up)
        }
        std::vector<float> ref(M * (size_t)HID, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t sb = 0; sb < src.n_subblocks; ++sb) {
                for (uint32_t o = 0; o < HID; ++o) {
                    float acc = 0;
                    for (uint32_t k = 0; k < DK; ++k)
                        acc += dq16(4 * sb + 2, o, k) * act[m * (size_t)INTER + sb * SUB + k]
                             + dq16(4 * sb + 3, o, k) * act[m * (size_t)INTER + sb * SUB + DK + k];
                    ref[m * (size_t)HID + o] += acc;
                }
            }
        }

        std::fprintf(stderr, "[ok] cpu ref done\n");
        // ---- 5. Compare ----
        const float* yout = (const float*)[buf_y contents];
        float max_err = 0, max_ref = 0;
        size_t worst = 0;
        for (size_t i = 0; i < (size_t)M * HID; ++i) {
            float e = fabsf(yout[i] - ref[i]);
            if (e > max_err) { max_err = e; worst = i; }
            if (fabsf(ref[i]) > max_ref) max_ref = fabsf(ref[i]);
        }
        std::fprintf(stderr, "[result] M=%u  max_abs_err=%.6g  max_ref=%.6g  rel=%.4g  worst_idx=%zu\n",
                     M, max_err, max_ref, max_err / (max_ref + 1e-30f), worst);
        const float* gg = (const float*)[buf_g contents];
        float ge = 0;
        for (size_t i = 0; i < (size_t)M * INTER; i += 97) ge = fmaxf(ge, fabsf(gg[i] - gate[i]));
        std::fprintf(stderr, "[result] gate spot max_abs_err=%.6g\n", ge);
        bool pass = (max_err / (max_ref + 1e-30f) < 5e-3f) && (ge < 5e-3f * max_ref);
        std::fprintf(stderr, pass ? "[PASS] flat e5 path: GPU matches CPU reference\n"
                                  : "[FAIL] flat e5 path: GPU diverges from CPU reference\n");

        // ---- 6. Optional: Tier-1 manifest rebind via the REAL AneShareManager ----
        if (argc > 6) {
            const std::string mgr_dir = argv[6];
            AneShareManager mgr(ctx, mgr_dir, "flat_e2e", 1, HID, INTER);
            bool mok = mgr.shared_count() == 1 && mgr.has_layer(0) && mgr.layer(0).is_flat;
            std::fprintf(stderr, "%s manager manifest rebind: shared=%d is_flat=%d (%.1f ms)\n",
                         mok ? "[PASS]" : "[FAIL]", mgr.shared_count(),
                         (int)mgr.layer(0).is_flat, mgr.load_time_ms());
            if (!mok) return 1;
        }
        return pass ? 0 : 1;
    }
}
