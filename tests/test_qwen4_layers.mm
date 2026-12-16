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
#include "radix_kv.hpp"
#include "wide_dag.hpp"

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
// these stand-ins satisfy qwen4_forward.mm's references; a build that links the parts defines QWEN4_TEST_LINK_PARTS to drop them.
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

int run_synthetic_tree_branches() {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    if (dev == nil || queue == nil) {
        std::fprintf(stderr, "No Metal device\n");
        return 1;
    }

    int fails = 0;
    auto check = [&](bool ok, const char* what, double val = 0.0) {
        std::printf("  %s %s (err=%.3e)\n", ok ? "ok  " : "FAIL", what, val);
        if (!ok) ++fails;
    };

    uint64_t rng = 0x71E3A77112345678ull;
    auto sm64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    auto f2bf = [](float x) -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &x, 4);
        u += 0x7FFFu + ((u >> 16u) & 1u);
        return static_cast<uint16_t>(u >> 16u);
    };
    auto mk_shared = [&](size_t bytes) -> id<MTLBuffer> {
        return [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
    };
    auto make_q4w = [&](uint32_t N, uint32_t K, uint32_t eb = 117u) -> q4m::Q4W {
        const size_t nw = size_t(N) * (K / 8u);
        const size_t ng = size_t(N) * (K / 64u);
        id<MTLBuffer> bw = mk_shared(nw * 4u);
        id<MTLBuffer> bs = mk_shared(ng * 2u);
        id<MTLBuffer> bb = mk_shared(ng * 2u);
        uint32_t* wp = static_cast<uint32_t*>([bw contents]);
        uint16_t* sp = static_cast<uint16_t*>([bs contents]);
        uint16_t* bp = static_cast<uint16_t*>([bb contents]);
        for (size_t i = 0; i < nw; ++i) wp[i] = static_cast<uint32_t>(sm64());
        for (size_t i = 0; i < ng; ++i) {
            const uint16_t su = static_cast<uint16_t>(((eb + (sm64() & 3u)) << 7u) | (sm64() & 127u));
            sp[i] = su;
            uint32_t u = uint32_t(su) << 16u;
            float sf = 0.0f;
            std::memcpy(&sf, &u, 4);
            bp[i] = f2bf(-float(7u + (sm64() % 4u)) * sf);
        }
        q4m::Q4W q{};
        q.out = N;
        q.in = K;
        auto tv = [](id<MTLBuffer> buf, size_t nbytes, mi::DType dt, std::vector<int64_t> sh) {
            mi::TensorView t{};
            t.buffer = buf; t.offset = 0; t.nbytes = nbytes;
            t.host_ptr = static_cast<const uint8_t*>([buf contents]);
            t.dtype = dt; t.shape = std::move(sh);
            return t;
        };
        q.w = tv(bw, nw * 4u, mi::DType::U32, {int64_t(N), int64_t(K / 8u)});
        q.s = tv(bs, ng * 2u, mi::DType::BF16, {int64_t(N), int64_t(K / 64u)});
        q.b = tv(bb, ng * 2u, mi::DType::BF16, {int64_t(N), int64_t(K / 64u)});
        return q;
    };
    auto make_bf16_tv = [&](size_t n, float base, float spread) -> mi::TensorView {
        id<MTLBuffer> b = mk_shared(n * 2u);
        uint16_t* p = static_cast<uint16_t*>([b contents]);
        for (size_t i = 0; i < n; ++i) {
            const float u = static_cast<float>(sm64() & 0xFFFFu) / 32767.5f - 1.0f;
            p[i] = f2bf(base + spread * u);
        }
        mi::TensorView t{};
        t.buffer = b; t.offset = 0; t.nbytes = n * 2u;
        t.host_ptr = static_cast<const uint8_t*>([b contents]);
        t.dtype = mi::DType::BF16; t.shape = {int64_t(n)};
        return t;
    };

    for (uint32_t kv_bits : {16u, 8u, 4u}) {
        const std::string kv_tag = "KV" + std::to_string(kv_bits);
        q4m::BranchDims bd{};
        bd.D = 512u;
        bd.Hk = 2u;
        bd.Hv = 4u;
        bd.Dk = 128u;
        bd.Dv = 128u;
        bd.conv_kernel = 4u;
        bd.Hq = 4u;
        bd.Hkv = 2u;
        bd.Dh = 256u;
        bd.rotary_dim = 64u;
        bd.rope_theta = 1e7f;
        bd.eps = 1e-6f;
        bd.max_rows = 64u;
        bd.hc = 4u;
        bd.gate_sigmoid = true;
        bd.kv_bits = kv_bits;
        bd.qsa = true;
        bd.qsa_dims.IH = 4u;
        bd.qsa_dims.ID = 128u;
        bd.qsa_dims.compress = 4u;
        bd.qsa_dims.topk = 64u;

        q4m::GdnWeights gw{};
        gw.qkv = make_q4w(bd.C(), bd.D);
        gw.z   = make_q4w(bd.Hv * bd.Dv, bd.D);
        gw.a   = make_q4w(bd.Hv, bd.D);
        gw.b   = make_q4w(bd.Hv, bd.D);
        gw.out = make_q4w(bd.D, bd.Hv * bd.Dv);
        gw.conv_w  = make_bf16_tv(size_t(bd.C()) * 4u, 0.0f, 0.2f);
        gw.A_log   = make_bf16_tv(bd.Hv, -1.2f, 0.3f);
        gw.dt_bias = make_bf16_tv(bd.Hv, -0.5f, 0.2f);
        gw.norm    = make_bf16_tv(bd.Dv, 1.0f, 0.1f);

        q4m::AttnWeights aw{};
        aw.q = make_q4w(2u * bd.Hq * bd.Dh, bd.D);
        aw.k = make_q4w(bd.Hkv * bd.Dh, bd.D);
        aw.v = make_q4w(bd.Hkv * bd.Dh, bd.D);
        aw.o = make_q4w(bd.D, bd.Hq * bd.Dh);
        aw.q_norm = make_bf16_tv(bd.Dh, 1.0f, 0.1f);
        aw.k_norm = make_bf16_tv(bd.Dh, 1.0f, 0.1f);
        aw.idx.proj = make_q4w((bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID, bd.D);
        aw.idx.proj_k = make_q4w(bd.qsa_dims.ID, bd.D);
        // Share exact key-row sub-slice between proj and proj_k
        {
            const uint32_t k_lo = bd.qsa_dims.IH * bd.qsa_dims.ID;
            const size_t w_row = (bd.D / 8u) * 4u, s_row = (bd.D / 64u) * 2u;
            aw.idx.proj_k.w = aw.idx.proj.w; aw.idx.proj_k.w.offset += size_t(k_lo) * w_row; aw.idx.proj_k.w.nbytes = size_t(bd.qsa_dims.ID) * w_row;
            aw.idx.proj_k.s = aw.idx.proj.s; aw.idx.proj_k.s.offset += size_t(k_lo) * s_row; aw.idx.proj_k.s.nbytes = size_t(bd.qsa_dims.ID) * s_row;
            aw.idx.proj_k.b = aw.idx.proj.b; aw.idx.proj_k.b.offset += size_t(k_lo) * s_row; aw.idx.proj_k.b.nbytes = size_t(bd.qsa_dims.ID) * s_row;
        }
        aw.idx.q_ln = make_bf16_tv(bd.qsa_dims.ID, 1.0f, 0.1f);
        aw.idx.k_ln = make_bf16_tv(bd.qsa_dims.ID, 1.0f, 0.1f);

        q4m::Branches br;
        br.init(dev, bd, {&gw.qkv, &gw.z, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o, &aw.idx.proj, &aw.idx.proj_k},
                nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs());
        check(br.supports_tree_verify(), ("Branches::supports_tree_verify (" + kv_tag + ")").c_str());

        auto setup_kv = [&]() -> q4m::KvCache {
            q4m::KvCache c = br.new_kv_cache();
            const uint32_t pages = 4u; // 128 tokens
            const size_t div = (kv_bits == 16u) ? 1u : ((kv_bits == 8u) ? 2u : 4u);
            const size_t kv_sz = (size_t(pages) * 32u * bd.Hkv * bd.Dh * 2u) / div;
            const size_t sb_sz = (kv_bits < 16u) ? (size_t(pages) * 32u * bd.Hkv * (bd.Dh / 64u) * 4u) : 0u;
            const size_t bk_sz = size_t(pages) * (32u / bd.qsa_dims.compress) * bd.qsa_dims.ID * 4u;
            c.k_slabs[0] = mk_shared(kv_sz);
            c.v_slabs[0] = mk_shared(kv_sz);
            std::memset([c.k_slabs[0] contents], 0, kv_sz);
            std::memset([c.v_slabs[0] contents], 0, kv_sz);
            c.slab_table.k_slab[0] = [c.k_slabs[0] gpuAddress];
            c.slab_table.v_slab[0] = [c.v_slabs[0] gpuAddress];
            if (sb_sz > 0u) {
                c.ks_slabs[0] = mk_shared(sb_sz);
                c.vs_slabs[0] = mk_shared(sb_sz);
                std::memset([c.ks_slabs[0] contents], 0, sb_sz);
                std::memset([c.vs_slabs[0] contents], 0, sb_sz);
                c.slab_table.ks_slab[0] = [c.ks_slabs[0] gpuAddress];
                c.slab_table.vs_slab[0] = [c.vs_slabs[0] gpuAddress];
            }
            c.bk_slabs[0] = mk_shared(bk_sz);
            std::memset([c.bk_slabs[0] contents], 0, bk_sz);
            c.slab_table.bk_slab[0] = [c.bk_slabs[0] gpuAddress];
            std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
            return c;
        };
        auto use_kv_slabs_syn = [](id<MTLComputeCommandEncoder> enc, const q4m::KvCache& kv) {
            const MTLResourceUsage u = MTLResourceUsageRead | MTLResourceUsageWrite;
            if (kv.k_slabs[0] != nil)  [enc useResource:(id<MTLBuffer>)kv.k_slabs[0] usage:u];
            if (kv.v_slabs[0] != nil)  [enc useResource:(id<MTLBuffer>)kv.v_slabs[0] usage:u];
            if (kv.ks_slabs[0] != nil) [enc useResource:(id<MTLBuffer>)kv.ks_slabs[0] usage:u];
            if (kv.vs_slabs[0] != nil) [enc useResource:(id<MTLBuffer>)kv.vs_slabs[0] usage:u];
            if (kv.bk_slabs[0] != nil) [enc useResource:(id<MTLBuffer>)kv.bk_slabs[0] usage:u];
        };
        id<MTLBuffer> pt = mk_shared(4u * sizeof(uint32_t));
        uint32_t* ptp = static_cast<uint32_t*>([pt contents]);
        for (uint32_t i = 0; i < 4u; ++i) ptp[i] = i;

        // Shared prefix (11 tokens), then branching M=8 tree with non-contiguous winning path {0, 4, 5}, then 2 M=1 follow-ups!
        constexpr uint32_t PRE = 11u, M = 8u, POST = 2u;
        const int32_t parents[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
        const uint32_t win_path[3] = {0u, 4u, 5u};
        std::vector<float> x_pre(PRE * bd.D), x_tree(M * bd.D), x_post(POST * bd.D);
        auto fill_f = [&](std::vector<float>& v) {
            for (auto& e : v) e = -0.6f + 1.2f * (static_cast<float>(sm64() & 0xFFFFu) / 65535.0f);
        };
        fill_f(x_pre); fill_f(x_tree); fill_f(x_post);

        id<MTLBuffer> bx = mk_shared(16u * bd.D * 2u);
        id<MTLBuffer> by = mk_shared(16u * bd.D * 4u);
        id<MTLBuffer> qsa_stage = mk_shared(M * bd.qsa_dims.ID * 4u);
        id<MTLBuffer> qsa_win   = mk_shared(M * bd.qsa_dims.ID * 4u);
        auto put_x = [&](const float* src, uint32_t n) {
            __fp16* p = static_cast<__fp16*>([bx contents]);
            for (uint32_t i = 0; i < n * bd.D; ++i) p[i] = static_cast<__fp16>(src[i]);
        };
        auto run_cb = [&](std::function<void(id<MTLComputeCommandEncoder>)> fn) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mi::MetalContext::check_command_buffer(cb, "test_qwen4_layers synthetic");
        };

        // Run Tree path (GDN + Attn + QSA)
        q4m::GdnState gs_t = br.new_gdn_state();
        q4m::GdnVerify gv_t = br.new_gdn_verify();
        q4m::KvCache kv_t = setup_kv();
        put_x(x_pre.data(), PRE);
        run_cb([&](id<MTLComputeCommandEncoder> enc) {
            use_kv_slabs_syn(enc, kv_t);
            br.encode_gdn(enc, gw, gs_t, bx, by, PRE);
            br.encode_attn(enc, aw, kv_t, bx, by, PRE, 0u, nil, nil, pt);
        });

        mi::WideDag dag;
        dag.reset(PRE);
        for (uint32_t i = 0; i < M; ++i) dag.add_node(int32_t(i), int16_t(parents[i]));
        q4m::TreeParams tp{}; tp.is_tree = 1u; tp.n_nodes = M; tp.mask_base_pos = PRE;
        q4m::GdnTreeWyParams wyp{};
        wyp.M = M; wyp.Hk = bd.Hk; wyp.Hv = bd.Hv; wyp.Dk = bd.Dk; wyp.Dv = bd.Dv;
        wyp.v_stride = bd.C(); wyp.v_offset = 2u * bd.Hk * bd.Dk;
        for (uint32_t i = 0; i < M; ++i) {
            tp.parent[i] = parents[i];
            tp.depth[i] = dag.depth[i];
            tp.mask[i] = static_cast<uint32_t>(dag.mask64[i][0]);
            wyp.parent[i] = parents[i];
        }
        uint32_t dag_masks[8 * 8]{}, min_qp = 0u, max_kv = 0u;
        dag.fill_unified_dag_masks(dag_masks, min_qp, max_kv);

        put_x(x_tree.data(), M);
        std::vector<float> y_gdn_tree(M * bd.D), y_attn_tree(M * bd.D);
        run_cb([&](id<MTLComputeCommandEncoder> enc) {
            br.encode_gdn_tree_verify(enc, gw, gs_t, bx, by, M, gv_t, tp, wyp);
        });
        std::memcpy(y_gdn_tree.data(), [by contents], M * bd.D * 4u);
        run_cb([&](id<MTLComputeCommandEncoder> enc) {
            use_kv_slabs_syn(enc, kv_t);
            br.encode_attn_tree(enc, aw, kv_t, bx, by, M, PRE, tp, dag_masks, min_qp, max_kv, nil, nil, pt, q4m::RopeArgs{}, qsa_stage);
        });
        std::memcpy(y_attn_tree.data(), [by contents], M * bd.D * 4u);

        // Non-contiguous winning-path {0, 4, 5} commit: KV compact + GDN Tree-WY commit + QSA key commit!
        for (uint32_t j = 0; j < 3u; ++j) {
            std::memcpy(static_cast<uint8_t*>([qsa_win contents]) + size_t(j) * bd.qsa_dims.ID * 4u,
                        static_cast<const uint8_t*>([qsa_stage contents]) + size_t(win_path[j]) * bd.qsa_dims.ID * 4u,
                        size_t(bd.qsa_dims.ID) * 4u);
        }
        run_cb([&](id<MTLComputeCommandEncoder> enc) {
            use_kv_slabs_syn(enc, kv_t);
            br.encode_kv_compact_path(enc, kv_t, pt, PRE, win_path, 3u);
            br.encode_gdn_tree_commit(enc, gw, gs_t, gv_t, win_path, 3u);
            br.encode_qsa_commit_keys(enc, aw, kv_t, qsa_win, 3u, PRE, pt);
        });

        // 2 M=1 follow-up steps after non-contiguous commit!
        std::vector<float> y_gdn_post(POST * bd.D), y_attn_post(POST * bd.D);
        for (uint32_t p = 0; p < POST; ++p) {
            put_x(x_post.data() + p * bd.D, 1u);
            run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs_t, bx, by, 1u); });
            std::memcpy(y_gdn_post.data() + p * bd.D, [by contents], bd.D * 4u);
            run_cb([&](id<MTLComputeCommandEncoder> enc) {
                use_kv_slabs_syn(enc, kv_t);
                br.encode_attn(enc, aw, kv_t, bx, by, 1u, PRE + 3u + p, nil, nil, pt);
            });
            std::memcpy(y_attn_post.data() + p * bd.D, [by contents], bd.D * 4u);
        }

        // Sequential M=1 reference along winning path {0, 4, 5} + POST follow-ups + every tree node check!
        double gdn_node_err = 0.0, attn_node_err = 0.0;
        for (uint32_t node = 0; node < M; ++node) {
            std::vector<uint32_t> chain;
            for (int32_t c = int32_t(node); c >= 0; c = parents[c]) chain.push_back(uint32_t(c));
            std::reverse(chain.begin(), chain.end());
            q4m::GdnState gs_r = br.new_gdn_state();
            q4m::KvCache kv_r = setup_kv();
            put_x(x_pre.data(), PRE);
            run_cb([&](id<MTLComputeCommandEncoder> enc) {
                use_kv_slabs_syn(enc, kv_r);
                br.encode_gdn(enc, gw, gs_r, bx, by, PRE);
                br.encode_attn(enc, aw, kv_r, bx, by, PRE, 0u, nil, nil, pt);
            });
            for (uint32_t ci = 0; ci < chain.size(); ++ci) {
                put_x(x_tree.data() + chain[ci] * bd.D, 1u);
                run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs_r, bx, by, 1u); });
                if (ci + 1u == chain.size()) {
                    const float* r = static_cast<const float*>([by contents]);
                    for (uint32_t d = 0; d < bd.D; ++d) gdn_node_err = std::max(gdn_node_err, std::fabs(double(y_gdn_tree[node * bd.D + d]) - r[d]));
                }
                run_cb([&](id<MTLComputeCommandEncoder> enc) {
                    use_kv_slabs_syn(enc, kv_r);
                    br.encode_attn(enc, aw, kv_r, bx, by, 1u, PRE + ci, nil, nil, pt);
                });
                if (ci + 1u == chain.size()) {
                    const float* r = static_cast<const float*>([by contents]);
                    for (uint32_t d = 0; d < bd.D; ++d) attn_node_err = std::max(attn_node_err, std::fabs(double(y_attn_tree[node * bd.D + d]) - r[d]));
                }
            }
            if (node == 5u) {
                // Node 5 is the end of winning path {0, 4, 5}: verify post-commit M=1 follow-ups AND QSA bk_slab parity!
                double gdn_post_err = 0.0, attn_post_err = 0.0, bk_err = 0.0;
                for (uint32_t p = 0; p < POST; ++p) {
                    put_x(x_post.data() + p * bd.D, 1u);
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs_r, bx, by, 1u); });
                    const float* rg = static_cast<const float*>([by contents]);
                    for (uint32_t d = 0; d < bd.D; ++d) gdn_post_err = std::max(gdn_post_err, std::fabs(double(y_gdn_post[p * bd.D + d]) - rg[d]));
                    run_cb([&](id<MTLComputeCommandEncoder> enc) {
                        use_kv_slabs_syn(enc, kv_r);
                        br.encode_attn(enc, aw, kv_r, bx, by, 1u, PRE + 3u + p, nil, nil, pt);
                    });
                    const float* ra = static_cast<const float*>([by contents]);
                    for (uint32_t d = 0; d < bd.D; ++d) attn_post_err = std::max(attn_post_err, std::fabs(double(y_attn_post[p * bd.D + d]) - ra[d]));
                }
                // Check compressed QSA block keys for all completed blocks (floor((PRE+3+POST)/4) = 4 blocks!)
                const uint32_t n_blk = (PRE + 3u + POST) / bd.qsa_dims.compress;
                const float* bkt = static_cast<const float*>([kv_t.bk_slabs[0] contents]);
                const float* bkr = static_cast<const float*>([kv_r.bk_slabs[0] contents]);
                for (uint32_t i = 0; i < n_blk * bd.qsa_dims.ID; ++i) bk_err = std::max(bk_err, std::fabs(double(bkt[i]) - bkr[i]));
                check(gdn_post_err < 3e-3, ("GDN post-noncontig-{0,4,5} M=1 parity (" + kv_tag + ")").c_str(), gdn_post_err);
                check(attn_post_err < 3e-3, ("Attn post-noncontig-{0,4,5} KV-compact M=1 parity (" + kv_tag + ")").c_str(), attn_post_err);
                check(bk_err < 2e-3, ("QSA bk_slab post-noncontig-{0,4,5} commit parity (" + kv_tag + ")").c_str(), bk_err);
            }
        }
        check(gdn_node_err < 3e-3, ("GDN Tree-WY 8/8 branching nodes parity (" + kv_tag + ")").c_str(), gdn_node_err);
        check(attn_node_err < 3e-3, ("Attn Tree 8/8 branching nodes parity (" + kv_tag + ")").c_str(), attn_node_err);
    }

    std::printf("test_qwen4_layers synthetic: %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && (std::strcmp(argv[1], "--synthetic") == 0 || std::strcmp(argv[1], "synthetic") == 0))) {
        @autoreleasepool {
            try {
                return run_synthetic_tree_branches();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FAIL: %s\n", e.what());
                return 1;
            }
        }
    }
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s [--synthetic] | MODEL_DIR REFDUMP_F32_DIR REFDUMP_BF16_DIR\n", argv[0]);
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

            auto attach_paged_slab = [&](q4m::KvCache& kv, uint32_t max_toks) -> id<MTLBuffer> {
                const uint32_t npages = (max_toks + 31u) / 32u + 1u;
                const size_t kv_sz = size_t(npages) * 32u * bd.Hkv * bd.Dh * 2u;
                kv.k_slabs[0] = [dev newBufferWithLength:kv_sz options:MTLResourceStorageModeShared];
                kv.v_slabs[0] = [dev newBufferWithLength:kv_sz options:MTLResourceStorageModeShared];
                std::memset([(id<MTLBuffer>)kv.k_slabs[0] contents], 0, kv_sz);
                std::memset([(id<MTLBuffer>)kv.v_slabs[0] contents], 0, kv_sz);
                kv.slab_table.k_slab[0] = [(id<MTLBuffer>)kv.k_slabs[0] gpuAddress];
                kv.slab_table.v_slab[0] = [(id<MTLBuffer>)kv.v_slabs[0] gpuAddress];
                if (bd.qsa) {
                    const size_t bk_sz = size_t(npages) * 8u * bd.qsa_dims.ID * (bd.bkeys_f16 ? 2u : 4u);
                    kv.bk_slabs[0] = [dev newBufferWithLength:bk_sz options:MTLResourceStorageModeShared];
                    std::memset([(id<MTLBuffer>)kv.bk_slabs[0] contents], 0, bk_sz);
                    kv.slab_table.bk_slab[0] = [(id<MTLBuffer>)kv.bk_slabs[0] gpuAddress];
                }
                std::memcpy([(id<MTLBuffer>)kv.buf_slab_table contents], &kv.slab_table, sizeof(kv.slab_table));
                id<MTLBuffer> pt = [dev newBufferWithLength:size_t(npages) * 4u options:MTLResourceStorageModeShared];
                uint32_t* p = static_cast<uint32_t*>([pt contents]);
                for (uint32_t i = 0; i < npages; ++i) p[i] = i;
                return pt;
            };
            auto use_kv_slabs = [](id<MTLComputeCommandEncoder> enc, const q4m::KvCache& kv) {
                const MTLResourceUsage u = MTLResourceUsageRead | MTLResourceUsageWrite;
                if (kv.k_slabs[0] != nil) [enc useResource:(id<MTLBuffer>)kv.k_slabs[0] usage:u];
                if (kv.v_slabs[0] != nil) [enc useResource:(id<MTLBuffer>)kv.v_slabs[0] usage:u];
                if (kv.bk_slabs[0] != nil) [enc useResource:(id<MTLBuffer>)kv.bk_slabs[0] usage:u];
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
                    id<MTLBuffer> pt = attach_paged_slab(kv, T + 32u);
                    uint32_t pos = 0;
                    auto step = [&](const float* xs, uint32_t M, float* ys) {
                        run(
                            [&](id<MTLComputeCommandEncoder> enc, uint32_t m) {
                                if (attn) {
                                    use_kv_slabs(enc, kv);
                                    br.encode_attn(enc, aw, kv, xb, yb, m, pos, nil, nil, pt);
                                } else {
                                    br.encode_gdn(enc, gw, gs, xb, yb, m);
                                }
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
                id<MTLBuffer> pt = attach_paged_slab(kv, c.pos + c.M + 32u);
                for (int r = 0; r < 6; ++r) {   // the first run warms the GPU up and is not counted
                    run(
                        [&](id<MTLComputeCommandEncoder> enc, uint32_t m) {
                            if (c.layer == 3) {
                                use_kv_slabs(enc, kv);
                                br.encode_attn(enc, aw, kv, xb, yb, m, c.pos, nil, nil, pt);
                            } else {
                                br.encode_gdn(enc, gw, gs, xb, yb, m);
                            }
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
