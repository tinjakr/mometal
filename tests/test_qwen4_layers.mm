// Qwen4-35B-A3B branch check against mlx-lm reference activations: the Gated DeltaNet of layer 0 and the attention of
// layer 3 on the p_chat prompt (31 tokens), and the LM head with its argmax. x = L<i>.attn_hc.mixed (as half) ->
// L<i>.gdn.out / L<i>.attn.out for the prefill rows, then the two greedy decode steps dec0 / dec1 continuing from that
// state. Three schedules: the whole prefill at once, one token at a time, and uneven chunks (2, 1, 5, rest). Each output is compared with the float32 reference (refdump_f32);
// the bar is mlx-lm's own bf16 run (refdump) on the same tensor, also measured against the float32 reference.
// Loads the weights of these two layers and lm_head only (SafetensorsStore::load_dir_only).
//
// Build (from the repository root):
//   cmake --build build --target test_qwen4_layers
// Run:
//   build/test_qwen4_layers MODEL_DIR REFDUMP_F32_DIR REFDUMP_BF16_DIR
// Exit status 0 when every engine error (max abs and relative L2) is at most the bf16 error on the same tensor.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "qwen4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

// The model's parts (MoE, hyper-connections, PLE) are not needed: this test never constructs Qwen4Model. Without them,
// these stand-ins satisfy qwen4.mm's references; a build that links the parts defines QWEN4_TEST_LINK_PARTS to drop them.
#ifndef QWEN4_TEST_LINK_PARTS
namespace q4m {
struct HyperConn::Impl {};
struct Moe::Impl {};
struct Ple::Impl {};
[[noreturn]] static void no_part() { throw std::runtime_error("test_qwen4_layers: the model parts are not linked"); }
HcWeights load_hc(const mi::SafetensorsStore&, const std::string&) { no_part(); }
HyperConn::HyperConn() {}
HyperConn::~HyperConn() {}
void HyperConn::init(id<MTLDevice>, const Dims&) { no_part(); }
void HyperConn::encode_tile(id<MTLComputeCommandEncoder>, id, id, uint32_t) { no_part(); }
void HyperConn::encode_mix(id<MTLComputeCommandEncoder>, const HcWeights&, id, id, id, uint32_t) { no_part(); }
void HyperConn::encode_inject(id<MTLComputeCommandEncoder>, id, id, id, uint32_t) { no_part(); }
void HyperConn::encode_final(id<MTLComputeCommandEncoder>, const HcWeights&, id, id, uint32_t) { no_part(); }
MoeWeights load_moe(const mi::SafetensorsStore&, const std::string&) { no_part(); }
Moe::Moe() {}
Moe::~Moe() {}
void Moe::init(id<MTLDevice>, const Dims&) { no_part(); }
void Moe::encode(id<MTLComputeCommandEncoder>, const MoeWeights&, id, id, uint32_t) { no_part(); }
bool Moe::metal4_nax_active() const noexcept { return false; }
Ple::Ple() {}
Ple::~Ple() {}
void Ple::init(id<MTLDevice>, const std::string&, const mi::SafetensorsStore&, const PleConfig&, const Dims&) {
    no_part();
}
void Ple::reset() { no_part(); }
void Ple::prepare(const int*, uint32_t) { no_part(); }
void Ple::encode(id<MTLComputeCommandEncoder>, id, uint32_t) { no_part(); }
size_t Ple::conv_state_bytes() const { no_part(); }
id Ple::conv_state_buf() const { no_part(); }
void Ple::get_host_state(std::vector<int64_t>&, bool&) const { no_part(); }
void Ple::set_host_state(const std::vector<int64_t>&, bool) { no_part(); }
}  // namespace q4m
#endif

namespace {

std::vector<float> read_f32(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    if (bytes != n * 4) throw std::runtime_error(path + ": " + std::to_string(bytes) + " bytes, expected " + std::to_string(n * 4));
    std::vector<float> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

struct Err {
    double max_abs = 0.0, rel_l2 = 0.0;
};
Err compare(const float* a, const float* ref, size_t n) {
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
        mx = std::max(mx, std::fabs(d));
        if (!std::isfinite(a[i])) mx = INFINITY;
    }
    return {mx, std::sqrt(num / std::max(den, 1e-300))};
}

struct Report {
    int fails = 0;
    void row(const std::string& what, const Err& eng, const Err& bf) {
        const bool ok = eng.max_abs <= bf.max_abs && eng.rel_l2 <= bf.rel_l2;
        if (!ok) ++fails;
        std::printf("  %-34s engine max %.3e rel %.3e | mlx bf16 max %.3e rel %.3e  %s\n", what.c_str(), eng.max_abs, eng.rel_l2,
                    bf.max_abs, bf.rel_l2, ok ? "ok" : "FAIL");
    }
};

struct Ref {
    std::string f32_dir, bf16_dir;
    std::vector<float> f32(const std::string& key, size_t n) const { return read_f32(f32_dir + "/p_chat/" + key + ".f32", n); }
    std::vector<float> bf16(const std::string& key, size_t n) const { return read_f32(bf16_dir + "/p_chat/" + key + ".f32", n); }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s MODEL_DIR REFDUMP_F32_DIR REFDUMP_BF16_DIR\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        try {
            const std::string model_dir = argv[1];
            const Ref ref{argv[2], argv[3]};
            mi::MetalContext ctx;
            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
            id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();

            mi::SafetensorsStore st;
            st.load_dir_only(ctx.device(), model_dir, {"model.layers.0.linear_attn.", "model.layers.3.self_attn.", "lm_head."}, true,
                             true);
            const q4m::GdnWeights gw = q4m::load_gdn(st, "model.layers.0.linear_attn");
            const q4m::AttnWeights aw = q4m::load_attn(st, "model.layers.3.self_attn");
            const q4m::Q4W lm = q4m::load_q4w(st, "lm_head");
            q4m::BranchDims bd;   // the Qwen4-35B-A3B defaults (config.json text_config)
            q4m::Branches br;
            br.init(dev, bd, {&gw.qkv, &gw.z, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o}, &lm, ctx.estimated_gpu_cores(),
                    ctx.estimated_bandwidth_gbs());

            const uint32_t D = bd.D, T = 31;   // p_chat prefill rows
            id<MTLBuffer> xb = [dev newBufferWithLength:size_t(bd.max_rows) * D * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> yb = [dev newBufferWithLength:size_t(bd.max_rows) * D * 4 options:MTLResourceStorageModeShared];
            auto set_x = [&](const float* src, uint32_t M) {
                _Float16* xp = static_cast<_Float16*>([xb contents]);
                for (size_t i = 0; i < size_t(M) * D; ++i) xp[i] = static_cast<_Float16>(src[i]);
            };
            double last_gpu_ms = 0.0;
            // One branch call on M rows of x; copies y out.
            auto run = [&](const std::function<void(id<MTLComputeCommandEncoder>, uint32_t)>& enc_fn, const float* x, uint32_t M,
                           float* y_out) {
                set_x(x, M);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                enc_fn(enc, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error(std::string("command buffer failed: ") +
                                             (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown"));
                last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                std::memcpy(y_out, [yb contents], size_t(M) * D * 4);
            };

            Report rep;
            const std::vector<std::vector<uint32_t>> schedules = {{T}, std::vector<uint32_t>(T, 1u), {2, 1, 5, T - 8}};
            const char* sched_name[3] = {"batch M=31", "token by token M=1", "chunks 2,1,5,23"};
            for (int layer : {0, 3}) {
                const bool attn = (layer == 3);
                const std::string L = "L" + std::to_string(layer), br_key = attn ? ".attn" : ".gdn";
                const std::vector<float> x = ref.f32(L + ".attn_hc.mixed", size_t(T) * D);
                const std::vector<float> x_in = ref.f32(L + br_key + ".in", size_t(T) * D);
                const std::vector<float> y_ref = ref.f32(L + br_key + ".out", size_t(T) * D);
                const std::vector<float> y_bf = ref.bf16(L + br_key + ".out", size_t(T) * D);
                std::vector<float> xd[2], yd_ref[2], yd_bf[2];
                for (int s = 0; s < 2; ++s) {
                    const std::string k = "dec" + std::to_string(s) + "." + L;
                    xd[s] = ref.f32(k + ".attn_hc.mixed", D);
                    yd_ref[s] = ref.f32(k + br_key + ".out", D);
                    yd_bf[s] = ref.bf16(k + br_key + ".out", D);
                }
                const Err same_in = compare(x_in.data(), x.data(), x.size());
                std::printf("%s (%s): branch input = attn_hc.mixed: max diff %.1e\n", L.c_str(), attn ? "attention" : "Gated DeltaNet",
                            same_in.max_abs);
                for (int sc = 0; sc < 3; ++sc) {
                    q4m::GdnState gs = br.new_gdn_state();
                    q4m::KvCache kv = br.new_kv_cache();
                    uint32_t pos = 0;
                    auto step = [&](const float* xs, uint32_t M, float* ys) {
                        run(
                            [&](id<MTLComputeCommandEncoder> enc, uint32_t m) {
                                if (attn) br.encode_attn(enc, aw, kv, xb, yb, m, pos);
                                else br.encode_gdn(enc, gw, gs, xb, yb, m);
                            },
                            xs, M, ys);
                        pos += M;
                    };
                    std::vector<float> y(size_t(T) * D), yd(D);
                    for (uint32_t done = 0, i = 0; done < T; done += schedules[sc][i], ++i)
                        step(x.data() + size_t(done) * D, schedules[sc][i], y.data() + size_t(done) * D);
                    std::printf(" %s\n", sched_name[sc]);
                    rep.row(L + br_key + ".out (prefill rows)", compare(y.data(), y_ref.data(), y.size()),
                            compare(y_bf.data(), y_ref.data(), y.size()));
                    for (int s = 0; s < 2; ++s) {
                        step(xd[s].data(), 1, yd.data());
                        rep.row("dec" + std::to_string(s) + "." + L + br_key + ".out", compare(yd.data(), yd_ref[s].data(), D),
                                compare(yd_bf[s].data(), yd_ref[s].data(), D));
                    }
                }
            }

            // LM head on the final mixer output of the two decode steps: logits against decode_logits, argmax against
            // decode_argmax. The row copy that feeds the final mixer: exact.
            {
                const uint32_t V = lm.out;
                const std::vector<float> lg_ref = ref.f32("decode_logits", size_t(16) * V);
                const std::vector<float> lg_bf = ref.bf16("decode_logits", size_t(16) * V);
                std::vector<int32_t> am_ref(16);
                {
                    std::ifstream f(ref.f32_dir + "/p_chat/decode_argmax.i32", std::ios::binary);
                    f.read(reinterpret_cast<char*>(am_ref.data()), 16 * 4);
                    if (!f) throw std::runtime_error("cannot read decode_argmax.i32");
                }
                id<MTLBuffer> lb = [dev newBufferWithLength:size_t(V) * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> ab = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                std::printf("LM head (lm_head on dec<s>.final_mixer.mixed)\n");
                for (int s = 0; s < 2; ++s) {
                    const std::vector<float> xf = ref.f32("dec" + std::to_string(s) + ".final_mixer.mixed", D);
                    set_x(xf.data(), 1);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    br.encode_head_argmax(enc, lm, xb, 0, lb, ab);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("LM head command buffer failed");
                    const float* lg = static_cast<const float*>([lb contents]);
                    const uint32_t am = *static_cast<const uint32_t*>([ab contents]);
                    uint32_t am_cpu = 0;
                    for (uint32_t i = 1; i < V; ++i) if (lg[i] > lg[am_cpu]) am_cpu = i;
                    rep.row("decode_logits[" + std::to_string(s) + "]", compare(lg, lg_ref.data() + size_t(s) * V, V),
                            compare(lg_bf.data() + size_t(s) * V, lg_ref.data() + size_t(s) * V, V));
                    const bool am_ok = (am == static_cast<uint32_t>(am_ref[s])) && (am == am_cpu);
                    if (!am_ok) ++rep.fails;
                    std::printf("  argmax step %d: engine %u (CPU over its logits %u), reference %d  %s\n", s, am, am_cpu, am_ref[s],
                                am_ok ? "ok" : "FAIL");
                }
                std::vector<float> src(size_t(3) * 8192), got(8192);
                for (size_t i = 0; i < src.size(); ++i) src[i] = float(i) * 0.5f - 7.0f;
                id<MTLBuffer> sb = [dev newBufferWithBytes:src.data() length:src.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> db = [dev newBufferWithLength:8192 * 4 + 64 options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                br.encode_copy_f32(enc, sb, size_t(2) * 8192 * 4, db, 64, 8192);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                std::memcpy(got.data(), static_cast<const char*>([db contents]) + 64, 8192 * 4);
                const bool copy_ok = std::memcmp(got.data(), src.data() + size_t(2) * 8192, 8192 * 4) == 0;
                if (!copy_ok) ++rep.fails;
                std::printf("  row copy (8192 floats, offsets): %s\n", copy_ok ? "exact" : "FAIL");
            }

            // GPU time of one branch call (random inputs, median of 5). A 512-row call goes first: until the GPU clock ramps up,
            // a 1-row call measures about 3.5x slower.
            std::mt19937 rng(7);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> xr(size_t(bd.max_rows) * D), yr(size_t(bd.max_rows) * D);
            for (float& v : xr) v = nd(rng);
            struct Case { int layer; uint32_t M, pos; };
            for (const Case& c : {Case{0, 512, 0}, Case{0, 1, 0}, Case{3, 512, 0}, Case{3, 1, 0}, Case{3, 1, 2047}, Case{3, 512, 1536}}) {
                std::vector<double> ms;
                q4m::GdnState gs = br.new_gdn_state();
                q4m::KvCache kv = br.new_kv_cache();   // zeros: the timing does not depend on the cached values
                for (int r = 0; r < 6; ++r) {   // the first run warms the GPU up and is not counted
                    run(
                        [&](id<MTLComputeCommandEncoder> enc, uint32_t m) {
                            if (c.layer == 3) br.encode_attn(enc, aw, kv, xb, yb, m, c.pos);
                            else br.encode_gdn(enc, gw, gs, xb, yb, m);
                        },
                        xr.data(), c.M, yr.data());
                    if (r > 0) ms.push_back(last_gpu_ms);
                }
                std::sort(ms.begin(), ms.end());
                std::printf("timing: %s M=%u at position %u: %.3f ms GPU (median of 5)\n", c.layer == 3 ? "attention" : "Gated DeltaNet",
                            c.M, c.pos, ms[2]);
            }
            std::printf("test_qwen4_layers: %s (%d failing rows)\n", rep.fails == 0 ? "ok" : "FAIL", rep.fails);
            return rep.fails == 0 ? 0 : 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "test_qwen4_layers: error: %s\n", e.what());
            return 1;
        }
    }
}
