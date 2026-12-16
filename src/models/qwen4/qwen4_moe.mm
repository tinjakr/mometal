// Qwen4 sparse MoE block (layers.py SparseMoeBlock): q4m::load_moe and q4m::Moe. Kernels come from src/kgen/kgen_moe.cpp.
//
// encode() records, with a buffer barrier (memoryBarrierWithScope: buffers) between dependent dispatches and none before
// the first or after the last, so it works in serial and concurrent encoders alike:
//   M <= 8 (decode):      router GEMV -> top-k -> gate/up GEMV per (token, expert) slot -> down per token, summed in
//                         slot order (4 dispatches)
//   8 < M <= 96 (GEMV):   router GEMM -> top-k -> bucket sort by expert (items of <= 8 rows) -> gate/up GEMV per item
//                         -> down GEMV per item -> reduce of each token's K + 1 slot outputs in slot order (6 dispatches)
//   M > 96 (tiled):       as above with items of <= 32 rows and simdgroup-matrix GEMMs for gate/up and down; from
//                         kTiled64MinRows rows, items of 64 rows (64-row tiles) and each expert's last 1..32 rows as
//                         an item of the 32-row kernels
// The shared expert is slot K of each token (expert index E in the kernels). Scratch buffers are owned by the Moe and
// sized for Dims::max_rows (about 43 MB at 512 rows); one Moe serves every layer as long as its encodes are ordered.
// encode() writes no buffer from the CPU: the 64-row path's shared-expert work items come from a table filled once in
// init() for every row count, so encodes of different row counts can be recorded while earlier ones run on the GPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"
#include "qwen4_parts.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4m {

namespace {

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("qwen4 moe: " + what);
}

bool is_bf16(const mi::TensorView& t) { return t.dtype == mi::DType::BF16; }

void check_q4(const Q4W& q, const std::string& name, uint32_t experts, uint32_t out, uint32_t in) {
    expect(q.w.dtype == mi::DType::U32 && is_bf16(q.s) && is_bf16(q.b), name + ": expected U32 weight and bf16 scales/biases");
    expect(q.experts == experts && q.out == out && q.in == in,
           name + ": shape [" + std::to_string(q.experts) + ", " + std::to_string(q.out) + ", " + std::to_string(q.in) + "], expected [" +
               std::to_string(experts) + ", " + std::to_string(out) + ", " + std::to_string(in) + "]");
    const size_t groups = static_cast<size_t>(experts ? experts : 1) * out * (in / 64);
    expect(q.s.nbytes == groups * 2 && q.b.nbytes == groups * 2, name + ": scales/biases size");
}

}  // namespace

MoeWeights load_moe(const mi::SafetensorsStore& st, const std::string& prefix,
                    const mi::SafetensorsStore* switch_st, bool skip_routed) {
    const mi::SafetensorsStore& sw = switch_st ? *switch_st : st;
    MoeWeights w;
    w.router = st.get(prefix + ".gate.weight");
    if (!skip_routed) {
        w.gate = load_q4w(sw, prefix + ".switch_mlp.gate_proj");
        w.up = load_q4w(sw, prefix + ".switch_mlp.up_proj");
        w.down = load_q4w(sw, prefix + ".switch_mlp.down_proj");
    }
    w.sh_gate = load_q4w(st, prefix + ".shared_expert.gate_proj");
    w.sh_up = load_q4w(st, prefix + ".shared_expert.up_proj");
    w.sh_down = load_q4w(st, prefix + ".shared_expert.down_proj");
    w.sh_router = load_q4w(st, prefix + ".shared_expert_gate");
    expect(is_bf16(w.router) && w.router.shape.size() == 2, prefix + ".gate.weight: expected bf16 [E, D] (not quantized)");
    const uint32_t E = static_cast<uint32_t>(w.router.shape[0]), D = static_cast<uint32_t>(w.router.shape[1]);
    const uint32_t SI = w.sh_gate.out;
    if (!skip_routed) {
        const uint32_t I = w.gate.out;
        check_q4(w.gate, prefix + ".switch_mlp.gate_proj", E, I, D);
        check_q4(w.up, prefix + ".switch_mlp.up_proj", E, I, D);
        check_q4(w.down, prefix + ".switch_mlp.down_proj", E, D, I);
    }
    check_q4(w.sh_gate, prefix + ".shared_expert.gate_proj", 0, SI, D);
    check_q4(w.sh_up, prefix + ".shared_expert.up_proj", 0, SI, D);
    check_q4(w.sh_down, prefix + ".shared_expert.down_proj", 0, D, SI);
    check_q4(w.sh_router, prefix + ".shared_expert_gate", 0, 1, D);
    return w;
}

namespace moe_detail {

constexpr uint32_t kTiled64MinRows = 128;   // M at or above this: the tiled path on 64-row work items (faster from 256 rows on
                                            // real activations, about the same at 128 where most items are small)
constexpr uint32_t kSharedEarlyRows = 512;  // M at or above this: the shared expert runs alongside the router and the sort

// The whole block; Moe::Impl holds one. Public so tests can read the intermediate buffers.
struct Core {
    id<MTLDevice> dev = nil;
    Dims d;
    MoeShape shape;
    id<MTLComputePipelineState> pso[MOE_COUNT] = {};
    id<MTLComputePipelineState> f_router1 = nil, f_topk = nil, f_gu = nil, f_dn = nil;   // M=1..8 decode path
    id<MTLComputePipelineState> f_gu1 = nil, f_dn1 = nil;                  // M=1 tuned decode pipelines
    // M = 2..8 multi-row router + shared-expert gate/up, specialized for MR in {2, 3, 4, 8}.
    static constexpr uint32_t kRouterMBuckets = 4;
    static constexpr uint32_t kRouterMMr[kRouterMBuckets] = {2, 3, 4, 8};
    id<MTLComputePipelineState> f_router_m[kRouterMBuckets] = {};
    id<MTLComputePipelineState> f_router_nb = nil;       // M = 3..8 register-direct MMA router + shared gate/up
    id<MTLComputePipelineState> f_router_nb_m16 = nil;   // M = 9..16 NB=2 register-direct MMA router + shared gate/up
    // Its gate/up and down kernels: output rows per simdgroup and simdgroups per threadgroup.
    uint32_t gu_r = 1, gu_nsg = 8, dn_r = 4, dn_nsg = 2;
    uint32_t gu1_r = 1, gu1_nsg = 4, dn1_r = 2, dn1_nsg = 2;
    // Scratch (shared storage, sized for d.max_rows rows).
    id<MTLBuffer> logits = nil;   // float [M, E]
    id<MTLBuffer> idx = nil;      // uint [M, K], ascending expert id per token
    id<MTLBuffer> wt = nil;       // float [M, K], softmax of the selected logits, in idx order
    id<MTLBuffer> sg = nil;       // float [M], sigmoid(shared_expert_gate x)
    id<MTLBuffer> sorted = nil;   // uint [M * (K + 1)] slot ids bucketed by expert (prefill)
    id<MTLBuffer> items = nil;    // uint4 [max_items] (expert, first sorted position, rows, 0) (prefill)
    id<MTLBuffer> nitems = nil;   // uint [2] item counts of the sort's lists (prefill)
    id<MTLBuffer> counts = nil;   // uint [2 * (E + 1)] rows and first sorted position per expert, shared last (prefill)
    id<MTLBuffer> mid = nil;      // half [M * (K + 1), I] SwiGLU outputs (decode: slot order; prefill: sorted order)
    id<MTLBuffer> slots = nil;    // half [M * (K + 1), D] raw expert outputs per slot (prefill)
    // The 64-row path's shared-expert work items for every row count M in 1..max_rows, written once in init() and only
    // read after: sh_items uint4 at item sh_off[M] (ceil(M / 64) items: expert E, first slot M K + 64 j, rows), sh_nit
    // uint [max_rows + 1] their count.
    id<MTLBuffer> sh_items = nil, sh_nit = nil;
    std::vector<uint32_t> sh_off;
    uint32_t max_items = 0, small_items = 0;
    uint32_t sort_tg = MOE_SORT_TG;
    int force_path = 0;           // 0: by M; 1: decode path (M <= 8); 2: tiled prefill path; 3: grouped GEMV path;
                                  // 4: tiled prefill path on 64-row work items
    int stop_after = 0;           // > 0: record only the first stop_after dispatches (stage timing in tests)
    mi::DynPrecMoeEncoder dyn_enc;
    mi::DynPrecMode       dyn_mode = mi::DynPrecMode::Off;

    void init(id<MTLDevice> device, const Dims& dims) {
        dev = device;
        d = dims;
        shape = MoeShape{d.D, d.E, d.K, d.I, d.SI, d.max_rows};
        expect(shape.SI == shape.I && shape.max_rows >= MOE_DECODE_MAX_ROWS, "moe: SI must equal I and max_rows >= 8");
        expect(shape.D % 1024u == 0u && shape.E % 64u == 0u && shape.E <= 256u && (1024u % shape.E) == 0u &&
               shape.K >= 1u && shape.K <= 16u && (shape.K % 4u) == 0u &&
               shape.I % 64u == 0u && shape.I <= 1024u && (32u % (shape.I / 32u)) == 0u &&
               (shape.K + 1u) * shape.I <= 12288u &&
               uint64_t(shape.max_rows) * shape.K <= 16384ull, "moe: unsupported MoE dimensions for offline TFC");
        @autoreleasepool {
            id<MTLLibrary> moe_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_moe_m30.metallib");
            expect(moe_lib != nil, "embedded tfc_moe_m30.metallib unavailable");
            auto mk_tfc = [&](const std::string& fn_name, bool a16_v, bool with_a16, uint32_t imm_mask = 0u,
                              bool with_hc = false) -> id<MTLComputePipelineState> {
                std::vector<std::pair<uint32_t, uint32_t>> u32c = {
                    {mi::fc::FC_DIM_D, shape.D},
                    {mi::fc::FC_NUM_EXPERTS, shape.E},
                    {mi::fc::FC_TOP_K, shape.K},
                    {mi::fc::FC_DIM_INTER, shape.I},
                };
                if (with_hc) u32c.emplace_back(mi::fc::FC_HC_BRANCHES, d.HC);
                std::vector<std::pair<uint32_t, bool>> boolc;
                if (with_a16) boolc.emplace_back(mi::fc::FC_ALIGNED16, a16_v);
                return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "tfc_moe", moe_lib, fn_name, u32c, boolc,
                    mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
            };
            const uint32_t epl = shape.E / 32u;
            const uint32_t epl_cap = (epl <= 2u) ? 2u : ((epl <= 4u) ? 4u : 8u);
            const uint32_t k_cap = (shape.K <= 4u) ? 4u : ((shape.K <= 8u) ? 8u : 16u);
            const std::string topk_fn = "tfc_moe_topk_epl" + std::to_string(epl_cap) + "_k" + std::to_string(k_cap);
            const uint32_t lpr = shape.I / 32u, rpp = 32u / lpr;
            const uint32_t dn1_r_eff = std::max(MOE_DN1_R, rpp);
            const uint32_t dnv_r_eff = std::max(MOE_DNV_R, rpp);
            const uint32_t np1 = dn1_r_eff / rpp;
            const uint32_t npv = dnv_r_eff / rpp;
            const bool dn1_small_smid = ((shape.K + 1u) * shape.I <= 4608u) && (np1 <= 1u);
            const std::string dn1_fn = dn1_small_smid ? "tfc_moe_dn1_np1_s4608"
                                                      : ("tfc_moe_dn1_np" + std::to_string(np1 <= 1u ? 1u : 2u));
            const bool dnv_small_smid = (npv <= 2u);
            const std::string dnv_fn = "tfc_moe_dnv_np" + std::to_string(npv <= 1u ? 1u : (npv <= 2u ? 2u : 4u)) +
                                       (dnv_small_smid ? "_s4096" : "");

            for (int a = 0; a < 2; ++a) {
                const bool al = (a == 0);
                pso[al ? MOE_ROUTER1_A16 : MOE_ROUTER1_U] = mk_tfc("tfc_moe_router1", al, true);
                pso[al ? MOE_ROUTERT_A16 : MOE_ROUTERT_U] = mk_tfc("tfc_moe_routert", al, true);
                pso[al ? MOE_TOPK_A16    : MOE_TOPK_U]    = mk_tfc(topk_fn,           al, true);
                pso[al ? MOE_GU1_A16     : MOE_GU1_U]     = mk_tfc("tfc_moe_gu1",     al, true);
                pso[al ? MOE_DN1_A16     : MOE_DN1_U]     = mk_tfc(dn1_fn,            al, true);
                pso[al ? MOE_GUT_A16     : MOE_GUT_U]     = mk_tfc("tfc_moe_gut",     al, true);
                pso[al ? MOE_DNT_A16     : MOE_DNT_U]     = mk_tfc("tfc_moe_dnt",     al, true);
                pso[al ? MOE_GUV_A16     : MOE_GUV_U]     = mk_tfc("tfc_moe_guv",     al, true);
                pso[al ? MOE_DNV_A16     : MOE_DNV_U]     = mk_tfc(dnv_fn,            al, true);
                pso[al ? MOE_GUT64_A16   : MOE_GUT64_U]   = mk_tfc("tfc_moe_gut64",   al, true);
                pso[al ? MOE_DNT64_A16   : MOE_DNT64_U]   = mk_tfc("tfc_moe_dnt64",   al, true);
            }
            const bool force_tg512 = mi::options::get_bool(mi::options::OptionId::Qwen4Tg512, false);
            sort_tg = MOE_SORT_TG;
            pso[MOE_SORT]   = mk_tfc("tfc_moe_sort_bm32", false, false);
            pso[MOE_SORT8]  = mk_tfc("tfc_moe_sort_bm8",  false, false);
            pso[MOE_SORT64] = mk_tfc("tfc_moe_sort_bm64", false, false);
            if (force_tg512 ||
                pso[MOE_SORT].maxTotalThreadsPerThreadgroup < sort_tg ||
                pso[MOE_SORT8].maxTotalThreadsPerThreadgroup < sort_tg ||
                pso[MOE_SORT64].maxTotalThreadsPerThreadgroup < sort_tg) {
                sort_tg = 512u;
                pso[MOE_SORT]   = mk_tfc("tfc_moe_sort_bm32_tg512", false, false);
                pso[MOE_SORT8]  = mk_tfc("tfc_moe_sort_bm8_tg512",  false, false);
                pso[MOE_SORT64] = mk_tfc("tfc_moe_sort_bm64_tg512", false, false);
            }
            pso[MOE_REDUCE] = mk_tfc("tfc_moe_reduce", false, false);

            for (int r = 0; r < MOE_COUNT; ++r) {
                const NSUInteger need = (r == MOE_SORT || r == MOE_SORT8 || r == MOE_SORT64) ? sort_tg
                                                                                             : (r == MOE_REDUCE ? MOE_RED_TG : 128);
                expect(pso[r].maxTotalThreadsPerThreadgroup >= need, "TFC MoE pipeline role " + std::to_string(r) + " allows fewer than " + std::to_string(need) + " threads");
            }

            // Decode path (M=1..8) specialized offline from tfc_moe_m30.metallib.
            dn1_r = std::max(2u, rpp);
            dn_r = std::max(4u, rpp);
            const uint32_t dec_np1 = dn1_r / rpp;
            const uint32_t dec_np  = dn_r / rpp;
            expect((dec_np1 == 1u || dec_np1 == 2u || dec_np1 == 4u) &&
                   (dec_np == 1u || dec_np == 2u || dec_np == 4u), "moe decode: unsupported NP");
            auto mk_dec = [&](const std::string& fn, uint32_t imm, NSUInteger need_t, bool with_hc = false) {
                id<MTLComputePipelineState> p = mk_tfc(fn, false, false, imm, with_hc);
                expect(p.maxTotalThreadsPerThreadgroup >= need_t, "pipeline " + fn);
                return p;
            };
            f_router1 = mk_dec("tfc_q4d_moe_router1", 0x3F39u, 128);
            f_topk    = mk_dec("tfc_q4d_moe_topk_epl" + std::to_string(epl_cap) + "_k" + std::to_string(k_cap), 0x0u, 32);
            f_gu      = mk_dec("tfc_q4d_moe_gu_r1_nsg8", 0x3Fu, 32 * gu_nsg);
            f_dn      = mk_dec("tfc_q4d_moe_dn_np" + std::to_string(dec_np) + "_nsg2", 0x3Fu, 32 * dn_nsg, true);
            f_gu1     = mk_dec("tfc_q4d_moe_gu_r1_nsg4", 0x3Fu, 32 * gu1_nsg);
            f_dn1     = mk_dec("tfc_q4d_moe_dn_np" + std::to_string(dec_np1) + "_nsg2", 0x3Fu, 32 * dn1_nsg, true);
            for (uint32_t bi = 0; bi < kRouterMBuckets; ++bi)
                f_router_m[bi] = mk_dec("tfc_q4d_moe_router_m" + std::to_string(kRouterMMr[bi]), 0x3F39u, 128);
            const bool has_router_nb = (shape.D % 512u == 0u && shape.E % 8u == 0u && shape.SI % 8u == 0u);
            if (has_router_nb) {
                id<MTLComputePipelineState> p = mk_tfc("tfc_q4d_moe_router_nb", false, false, 0x3F39u, false);
                if (p.maxTotalThreadsPerThreadgroup >= 256u) f_router_nb = p;
                id<MTLComputePipelineState> p16 = mk_tfc("tfc_q4d_moe_router_nb_m16", false, false, 0x3F39u, false);
                if (p16.maxTotalThreadsPerThreadgroup >= 256u) f_router_nb_m16 = p16;
            }
        }
        const size_t R = d.max_rows, K = d.K, slots_n = R * (K + 1);
        max_items = std::max(moe_max_items(shape, d.max_rows, MOE_BM), moe_max_items(shape, d.max_rows, MOE_BMV));
        small_items = moe_max_items(shape, d.max_rows, MOE_BM64);   // the 64-row path's second list starts here
        max_items = std::max(max_items, small_items + d.E + 1);
        auto buf = [&](size_t bytes) {
            id<MTLBuffer> b = [dev newBufferWithLength:(bytes < 16 ? 16 : bytes) options:MTLResourceStorageModeShared];
            expect(b != nil, "buffer allocation (" + std::to_string(bytes) + " bytes)");
            return b;
        };
        logits = buf(R * d.E * 4);
        idx = buf(R * K * 4);
        wt = buf(R * K * 4);
        sg = buf(R * 4);
        sorted = buf(slots_n * 4);
        items = buf(static_cast<size_t>(max_items) * 16);
        nitems = buf(16);
        counts = buf(2 * (d.E + 1) * 4);
        mid = buf(slots_n * d.I * 2);
        slots = buf(slots_n * d.D * 2);
        sh_off.assign(size_t(d.max_rows) + 2u, 0u);
        for (uint32_t m = 1; m <= d.max_rows; ++m) sh_off[m + 1] = sh_off[m] + (m + MOE_BM64 - 1) / MOE_BM64;
        sh_items = buf(size_t(sh_off[d.max_rows + 1]) * 16);
        sh_nit = buf((size_t(d.max_rows) + 1) * 4);
        uint32_t* it = static_cast<uint32_t*>([sh_items contents]);
        uint32_t* nit = static_cast<uint32_t*>([sh_nit contents]);
        for (uint32_t m = 1; m <= d.max_rows; ++m) {
            nit[m] = sh_off[m + 1] - sh_off[m];
            for (uint32_t j = 0; j < nit[m]; ++j) {
                uint32_t* e = it + size_t(sh_off[m] + j) * 4;
                e[0] = d.E;
                e[1] = m * d.K + j * MOE_BM64;
                e[2] = std::min(MOE_BM64, m - j * MOE_BM64);
                e[3] = 0;
            }
        }
    }

    // Byte offsets of the weight words a kernel reads with 16-byte loads; true when all are 16-byte aligned.
    static bool a16(std::initializer_list<const mi::TensorView*> ts) {
        for (const mi::TensorView* t : ts)
            if (t->offset % 16 != 0) return false;
        return true;
    }

    void check_shared_and_router_weights(const MoeWeights& w) const {
        expect(w.router.valid() && is_bf16(w.router) && w.router.shape.size() == 2 && w.router.shape[0] == d.E && w.router.shape[1] == d.D,
               "router shape does not match Dims");
        expect(w.sh_gate.out == d.SI && w.sh_gate.in == d.D && w.sh_up.out == d.SI && w.sh_up.in == d.D && w.sh_down.out == d.D &&
                   w.sh_down.in == d.SI && w.sh_router.out == 1 && w.sh_router.in == d.D,
               "shared expert shapes do not match Dims");
    }

    void check_weights(const MoeWeights& w) const {
        check_shared_and_router_weights(w);
        expect(w.gate.experts == d.E && w.gate.out == d.I && w.gate.in == d.D && w.up.experts == d.E && w.up.out == d.I && w.up.in == d.D &&
                   w.down.experts == d.E && w.down.out == d.D && w.down.in == d.I,
               "expert shapes do not match Dims");
    }

    void encode(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, uint32_t M) {
        if (M == 0) return;
        expect(M <= d.max_rows, "M = " + std::to_string(M) + " exceeds max_rows = " + std::to_string(d.max_rows));
        check_weights(w);
        const int path = force_path != 0 ? force_path
                                         : (M <= MOE_DECODE_MAX_ROWS ? 1
                                                                     : (M <= MOE_GEMV_MAX_ROWS ? 3 : (M < kTiled64MinRows ? 2 : 4)));
        const bool decode = (path == 1), t64 = (path == 4);
        expect(!decode || M <= MOE_DECODE_MAX_ROWS, "decode path takes at most 8 rows");
        const uint32_t rt = M, K = d.K;
        int n_disp = 0;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        auto done = [&]() { return stop_after > 0 && ++n_disp >= stop_after; };
        auto tv = [&](const mi::TensorView& t, NSUInteger i) { [enc setBuffer:(id<MTLBuffer>)t.buffer offset:t.offset atIndex:i]; };
        auto q4 = [&](const Q4W& q, NSUInteger i) { tv(q.w, i); tv(q.s, i + 1); tv(q.b, i + 2); };
        auto b = [&](id<MTLBuffer> buf, NSUInteger i) { [enc setBuffer:buf offset:0 atIndex:i]; };
        auto pick = [&](int a16_role, bool aligned) { [enc setComputePipelineState:pso[aligned ? a16_role : a16_role + 1]]; };
        const MTLSize t128 = MTLSizeMake(128, 1, 1);
        const bool gu_al = a16({&w.gate.w, &w.up.w, &w.sh_gate.w, &w.sh_up.w});
        const bool dn_al = a16({&w.down.w, &w.sh_down.w});
        // The 64-row path runs the shared expert (every token, slots S.., items listed here) on its own: from
        // kSharedEarlyRows rows its gate/up alongside the router and its down alongside the sort, below that with the
        // routed experts' gate/up and down.
        const uint32_t n_sh = t64 ? (M + MOE_BM64 - 1) / MOE_BM64 : 0u;
        const bool sh_early = t64 && M >= kSharedEarlyRows;
        const size_t sh_it = size_t(sh_off[M]) * 16, sh_n = size_t(M) * 4;   // this M's items and count in the table
        auto shared_gu = [&]() {
            pick(MOE_GUT64_A16, gu_al);
            q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
            [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(sorted, 13);
            [enc setBuffer:sh_items offset:sh_it atIndex:14]; [enc setBuffer:sh_nit offset:sh_n atIndex:15]; b(mid, 16);
            [enc setBytes:&rt length:4 atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(d.I / 32, n_sh, 1) threadsPerThreadgroup:t128];
        };
        auto shared_dn = [&]() {
            pick(MOE_DNT64_A16, dn_al);
            q4(w.down, 0); q4(w.sh_down, 3);
            b(mid, 6); b(sorted, 7); [enc setBuffer:sh_items offset:sh_it atIndex:8]; [enc setBuffer:sh_nit offset:sh_n atIndex:9];
            b(slots, 10);
            [enc setBytes:&rt length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(d.D / 64, n_sh, 1) threadsPerThreadgroup:t128];
        };

        // Router logits.
        const bool r_al = a16({&w.router});
        if (decode) {
            pick(MOE_ROUTER1_A16, r_al);
            tv(w.router, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; b(logits, 2);
            [enc setBytes:&rt length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_R1_ROWS, 1, 1) threadsPerThreadgroup:t128];
            if (done()) return;
        } else {
            pick(MOE_ROUTERT_A16, r_al);
            tv(w.router, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; b(logits, 2);
            [enc setBytes:&rt length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_RT_BN, (M + MOE_RT_BM - 1) / MOE_RT_BM, 1) threadsPerThreadgroup:t128];
            if (sh_early) shared_gu();
            if (done()) return;
        }
        barrier();
        // Top-K, softmax weights, shared gate.
        pick(MOE_TOPK_A16, a16({&w.sh_router.w}));
        b(logits, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; q4(w.sh_router, 2); b(idx, 5); b(wt, 6); b(sg, 7);
        [enc setBytes:&rt length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((M + MOE_TOPK_ROWS - 1) / MOE_TOPK_ROWS, 1, 1) threadsPerThreadgroup:t128];
        if (done()) return;
        barrier();

        if (decode) {
            pick(MOE_GU1_A16, gu_al);
            q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
            [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(idx, 13); b(mid, 14);
            [enc setBytes:&rt length:4 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(d.I / (4 * MOE_GU1_R), M * (K + 1), 1) threadsPerThreadgroup:t128];
            if (done()) return;
            barrier();
            pick(MOE_DN1_A16, dn_al);
            q4(w.down, 0); q4(w.sh_down, 3);
            b(mid, 6); b(idx, 7); b(wt, 8); b(sg, 9); [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:10];
            [enc setBytes:&rt length:4 atIndex:11];
            const uint32_t rpp_dec = 32u / (d.I / 32u);
            const uint32_t dn1_r_eff = std::max(MOE_DN1_R, rpp_dec);
            [enc dispatchThreadgroups:MTLSizeMake(d.D / (4u * dn1_r_eff), M, 1) threadsPerThreadgroup:t128];
            return;
        }
        // Bucket the slots by expert (work items of up to 32 rows for the tiled path, 8 for the grouped GEMV path; for the
        // 64-row path, items of 64 rows and each expert's last 1..32 rows as a second list run by the 32-row kernels).
        const bool gv = (path == 3);
        [enc setComputePipelineState:pso[gv ? MOE_SORT8 : (t64 ? MOE_SORT64 : MOE_SORT)]];
        b(idx, 0); b(sorted, 1); b(items, 2); b(nitems, 3); b(counts, 4);
        [enc setBytes:&rt length:4 atIndex:5];
        if (t64) [enc setBuffer:items offset:small_items * 16 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(sort_tg, 1, 1)];
        if (sh_early) shared_dn();
        if (done()) return;
        barrier();
        // Grid bound on the work items; threadgroups past the sort's count return at once. The two lists of the 64-row
        // path write different rows of mid and slots, so their dispatches overlap.
        const uint32_t n_items = moe_max_items(shape, M, gv ? MOE_BMV : (t64 ? MOE_BM64 : MOE_BM));
        pick(gv ? MOE_GUV_A16 : (t64 ? MOE_GUT64_A16 : MOE_GUT_A16), gu_al);
        q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
        [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(sorted, 13); b(items, 14); b(nitems, 15); b(mid, 16);
        [enc setBytes:&rt length:4 atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(gv ? d.I / (4 * MOE_GUV_R) : (t64 ? d.I / 32 : d.I / MOE_GU_BN), n_items, 1)
            threadsPerThreadgroup:t128];
        if (t64) {
            pick(MOE_GUT_A16, gu_al);
            [enc setBuffer:items offset:small_items * 16 atIndex:14];
            [enc setBuffer:nitems offset:4 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(d.I / MOE_GU_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
            if (!sh_early) shared_gu();
        }
        if (done()) return;
        barrier();
        pick(gv ? MOE_DNV_A16 : (t64 ? MOE_DNT64_A16 : MOE_DNT_A16), dn_al);
        q4(w.down, 0); q4(w.sh_down, 3);
        b(mid, 6); b(sorted, 7); b(items, 8); b(nitems, 9); b(slots, 10);
        [enc setBytes:&rt length:4 atIndex:11];
        const uint32_t rpp_gv = 32u / (d.I / 32u);
        const uint32_t dnv_r_eff = std::max(MOE_DNV_R, rpp_gv);
        [enc dispatchThreadgroups:MTLSizeMake(gv ? d.D / (4u * dnv_r_eff) : (t64 ? d.D / 64 : d.D / MOE_DN_BN), n_items, 1)
            threadsPerThreadgroup:t128];
        if (t64) {
            pick(MOE_DNT_A16, dn_al);
            [enc setBuffer:items offset:small_items * 16 atIndex:8];
            [enc setBuffer:nitems offset:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(d.D / MOE_DN_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
            if (!sh_early) shared_dn();
        }
        if (done()) return;
        barrier();
        [enc setComputePipelineState:pso[MOE_REDUCE]];
        b(slots, 0); b(wt, 1); b(sg, 2); [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:3];
        [enc setBytes:&rt length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((d.D / 4 + MOE_RED_TG - 1) / MOE_RED_TG, M, 1)
            threadsPerThreadgroup:MTLSizeMake(MOE_RED_TG, 1, 1)];
    }

    void encode_routed(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M) {
        if (M == 0) return;
        expect(M >= kTiled64MinRows && M <= d.max_rows, "encode_routed M out of range");
        check_weights(w);
        const uint32_t rt = M;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        auto tv = [&](const mi::TensorView& t, NSUInteger i) { [enc setBuffer:(id<MTLBuffer>)t.buffer offset:t.offset atIndex:i]; };
        auto q4 = [&](const Q4W& q, NSUInteger i) { tv(q.w, i); tv(q.s, i + 1); tv(q.b, i + 2); };
        auto b = [&](id<MTLBuffer> buf, NSUInteger i) { [enc setBuffer:buf offset:0 atIndex:i]; };
        auto pick = [&](int a16_role, bool aligned) { [enc setComputePipelineState:pso[aligned ? a16_role : a16_role + 1]]; };
        const MTLSize t128 = MTLSizeMake(128, 1, 1);
        const bool gu_al = a16({&w.gate.w, &w.up.w, &w.sh_gate.w, &w.sh_up.w});
        const bool dn_al = a16({&w.down.w, &w.sh_down.w});

        // Router logits.
        pick(MOE_ROUTERT_A16, a16({&w.router}));
        tv(w.router, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; b(logits, 2);
        [enc setBytes:&rt length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_RT_BN, (M + MOE_RT_BM - 1) / MOE_RT_BM, 1) threadsPerThreadgroup:t128];
        barrier();

        // Top-K, softmax weights, shared gate.
        pick(MOE_TOPK_A16, a16({&w.sh_router.w}));
        b(logits, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; q4(w.sh_router, 2); b(idx, 5); b(wt, 6); b(sg, 7);
        [enc setBytes:&rt length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((M + MOE_TOPK_ROWS - 1) / MOE_TOPK_ROWS, 1, 1) threadsPerThreadgroup:t128];
        barrier();

        // Bucket sort (64-row items + 1..32-row small items; MOE_SORT64 excludes the shared expert).
        [enc setComputePipelineState:pso[MOE_SORT64]];
        b(idx, 0); b(sorted, 1); b(items, 2); b(nitems, 3); b(counts, 4);
        [enc setBytes:&rt length:4 atIndex:5];
        [enc setBuffer:items offset:small_items * 16 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(sort_tg, 1, 1)];
        barrier();

        // Routed gate/up (64-row + 32-row small list).
        const uint32_t n_items = moe_max_items(shape, M, MOE_BM64);
        pick(MOE_GUT64_A16, gu_al);
        q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
        [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(sorted, 13); b(items, 14); b(nitems, 15); b(mid, 16);
        [enc setBytes:&rt length:4 atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(d.I / 32, n_items, 1) threadsPerThreadgroup:t128];
        pick(MOE_GUT_A16, gu_al);
        [enc setBuffer:items offset:small_items * 16 atIndex:14];
        [enc setBuffer:nitems offset:4 atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(d.I / MOE_GU_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
        barrier();

        // Routed down (64-row + 32-row small list -> slots[0..M*K)).
        pick(MOE_DNT64_A16, dn_al);
        q4(w.down, 0); q4(w.sh_down, 3);
        b(mid, 6); b(sorted, 7); b(items, 8); b(nitems, 9); b(slots, 10);
        [enc setBytes:&rt length:4 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(d.D / 64, n_items, 1) threadsPerThreadgroup:t128];
        pick(MOE_DNT_A16, dn_al);
        [enc setBuffer:items offset:small_items * 16 atIndex:8];
        [enc setBuffer:nitems offset:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(d.D / MOE_DN_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
    }

    void encode_reduce(id<MTLComputeCommandEncoder> enc, id y, uint32_t M) {
        if (M == 0) return;
        const uint32_t rt = M;
        [enc setComputePipelineState:pso[MOE_REDUCE]];
        [enc setBuffer:slots offset:0 atIndex:0];
        [enc setBuffer:wt offset:0 atIndex:1];
        [enc setBuffer:sg offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:3];
        [enc setBytes:&rt length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((d.D / 4 + MOE_RED_TG - 1) / MOE_RED_TG, M, 1)
            threadsPerThreadgroup:MTLSizeMake(MOE_RED_TG, 1, 1)];
    }

    void encode_router_topk_shared(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M) {
        if (M == 0u) return;
        expect(M <= d.max_rows, "encode_router_topk_shared: M exceeds max_rows");
        check_shared_and_router_weights(w);
        const uint32_t rt = M;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        if (M == 1u) {
            [enc setComputePipelineState:f_router1];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(d.E / 4u + 1u + d.SI / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
            [enc setComputePipelineState:f_topk];
            bind_buffers(enc, {logits, idx, wt});
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        if (M >= 9u && M <= MOE_INJECT_MAX_ROWS && f_router_nb_m16 != nil) {
            [enc setComputePipelineState:f_router_nb_m16];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            [enc setBytes:&rt length:4 atIndex:7];
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 3u && M <= 8u && f_router_nb != nil) {
            [enc setComputePipelineState:f_router_nb];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            [enc setBytes:&rt length:4 atIndex:7];
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const uint32_t bi = (M <= 2u) ? 0u : (M <= 3u ? 1u : (M <= 4u ? 2u : 3u));
            const uint32_t router_tgs = (M == 2u) ? (d.E / 4u) : (d.E / MOE_R1_ROWS);
            const uint32_t grid_y = (M <= 8u) ? 1u : ((M + 7u) / 8u);
            [enc setComputePipelineState:f_router_m[bi]];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            [enc setBytes:&rt length:4 atIndex:7];
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(router_tgs + 1u + d.SI / 4u, grid_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
        [enc setComputePipelineState:f_topk];
        bind_buffers(enc, {logits, idx, wt});
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encode_router_topk_tiled(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M,
                                  bool run_shared) {
        if (M == 0u) return;
        expect(M <= d.max_rows, "encode_router_topk_tiled: M exceeds max_rows");
        check_shared_and_router_weights(w);
        const uint32_t rt = M;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        auto tv = [&](const mi::TensorView& t, NSUInteger i) { [enc setBuffer:(id<MTLBuffer>)t.buffer offset:t.offset atIndex:i]; };
        auto q4 = [&](const Q4W& q, NSUInteger i) { tv(q.w, i); tv(q.s, i + 1); tv(q.b, i + 2); };
        auto b = [&](id<MTLBuffer> buf, NSUInteger i) { [enc setBuffer:buf offset:0 atIndex:i]; };
        auto pick = [&](int a16_role, bool aligned) { [enc setComputePipelineState:pso[aligned ? a16_role : a16_role + 1]]; };
        const MTLSize t128 = MTLSizeMake(128, 1, 1);
        const uint32_t n_sh = (M + MOE_BM64 - 1u) / MOE_BM64;
        const size_t sh_it = size_t(sh_off[M]) * 16u, sh_n = size_t(M) * 4u;

        // 1. Tiled MMA router logits (+ concurrent BM=64 MMA shared gate+up when run_shared=true)
        pick(MOE_ROUTERT_A16, a16({&w.router}));
        tv(w.router, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; b(logits, 2);
        [enc setBytes:&rt length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_RT_BN, (M + MOE_RT_BM - 1u) / MOE_RT_BM, 1)
            threadsPerThreadgroup:t128];
        if (run_shared) {
            pick(MOE_GUT64_A16, a16({&w.sh_gate.w, &w.sh_up.w}));
            // sh_items always sets expert = d.E (sh == true), so buffers 0..5 are unused; bind sh_gate/sh_up as non-nil dummies.
            q4(w.sh_gate, 0); q4(w.sh_up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
            [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(sorted, 13);
            [enc setBuffer:sh_items offset:sh_it atIndex:14]; [enc setBuffer:sh_nit offset:sh_n atIndex:15]; b(mid, 16);
            [enc setBytes:&rt length:4 atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(d.I / 32u, n_sh, 1) threadsPerThreadgroup:t128];
        }
        barrier();

        // 2. Top-K + softmax + shared gate (+ concurrent BM=64 MMA shared down -> slots[M*K..M*(K+1)) when run_shared=true)
        pick(MOE_TOPK_A16, a16({&w.sh_router.w}));
        b(logits, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; q4(w.sh_router, 2); b(idx, 5); b(wt, 6); b(sg, 7);
        [enc setBytes:&rt length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((M + MOE_TOPK_ROWS - 1u) / MOE_TOPK_ROWS, 1, 1)
            threadsPerThreadgroup:t128];
        if (run_shared) {
            pick(MOE_DNT64_A16, a16({&w.sh_down.w}));
            q4(w.sh_down, 0); q4(w.sh_down, 3);
            b(mid, 6); b(sorted, 7); [enc setBuffer:sh_items offset:sh_it atIndex:8]; [enc setBuffer:sh_nit offset:sh_n atIndex:9];
            b(slots, 10);
            [enc setBytes:&rt length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(d.D / 64u, n_sh, 1) threadsPerThreadgroup:t128];
        }
    }

    // The fused decode/inject path (M <= 64, or M <= 16 with dyn_prec) in four dispatches: router logits, the
    // shared-expert gate and the shared expert's gate/up (which needs no routing); top-k; routed gate/up; down,
    // weighted sum in slot order and h += inject * y. Same results as encode() followed by HyperConn::encode_inject.
    bool encode_inject(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, id h, id inject, uint32_t M) {
        const uint32_t max_m = std::min((dyn_mode != mi::DynPrecMode::Off) ? MOE_INJECT_MAX_ROWS : 64u, d.max_rows);
        if (M == 0 || M > max_m || force_path != 0 || stop_after != 0) return false;
        check_weights(w);
        const uint32_t rt = M, K = d.K;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        encode_router_topk_shared(enc, w, x, M);
        barrier();
        if (M == 1u) {
            if (dyn_mode != mi::DynPrecMode::Off && dyn_enc.ready() && w.dyn_moe != nullptr && w.dyn_moe->valid()) {
                dyn_enc.encode_gu_dn_inject(enc, *w.dyn_moe, w.sh_down.w, w.sh_down.s, w.sh_down.b,
                                            x, idx, wt, sg, mid, y, h, inject, 1u, dyn_mode,
                                            /*inject_hc=*/true, /*use_fused_gu=*/false);
                return true;
            }
            [enc setComputePipelineState:f_gu1];
            bind_buffers(enc, {w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, x, idx, mid});
            [enc setBytes:&rt length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(d.I / (gu1_nsg * gu1_r), K, 1) threadsPerThreadgroup:MTLSizeMake(32 * gu1_nsg, 1, 1)];
            barrier();
            [enc setComputePipelineState:f_dn1];
            bind_buffers(enc, {w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, mid, idx, wt, sg, y});
            [enc setBytes:&rt length:4 atIndex:11];
            bind_buffers(enc, {h, inject}, 12);
            [enc dispatchThreadgroups:MTLSizeMake(d.D / (dn1_nsg * dn1_r), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * dn1_nsg, 1, 1)];
            return true;
        }
        if (dyn_mode != mi::DynPrecMode::Off && dyn_enc.ready() && w.dyn_moe != nullptr && w.dyn_moe->valid()) {
            dyn_enc.encode_gu_dn_inject(enc, *w.dyn_moe, w.sh_down.w, w.sh_down.s, w.sh_down.b,
                                        x, idx, wt, sg, mid, y, h, inject, M, dyn_mode,
                                        /*inject_hc=*/true, /*use_fused_gu=*/(M >= 4u));
            return true;
        }
        [enc setComputePipelineState:f_gu];
        bind_buffers(enc, {w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, x, idx, mid});
        [enc setBytes:&rt length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(d.I / (gu_nsg * gu_r), M * K, 1) threadsPerThreadgroup:MTLSizeMake(32 * gu_nsg, 1, 1)];
        barrier();
        [enc setComputePipelineState:f_dn];
        bind_buffers(enc, {w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, mid, idx, wt, sg, y});
        [enc setBytes:&rt length:4 atIndex:11];
        bind_buffers(enc, {h, inject}, 12);
        [enc dispatchThreadgroups:MTLSizeMake(d.D / (dn_nsg * dn_r), M, 1) threadsPerThreadgroup:MTLSizeMake(32 * dn_nsg, 1, 1)];
        return true;
    }
};

}  // namespace moe_detail

struct Moe::Impl {
    moe_detail::Core core;
};

Moe::Moe() : impl_(std::make_unique<Impl>()) {}
Moe::~Moe() = default;

void Moe::init(id<MTLDevice> dev, const Dims& d) { impl_->core.init(dev, d); }

bool Moe::init_dyn_prec(mi::MetalContext& ctx, const std::string& shader_dir, mi::DynPrecMode mode) {
    impl_->core.dyn_mode = mode;
    if (mode == mi::DynPrecMode::Off) return true;
    const auto& d = impl_->core.d;
    const bool ok = impl_->core.dyn_enc.init(ctx, shader_dir, d.D, d.I, d.K, d.HC, MOE_INJECT_MAX_ROWS);
    if (!ok) impl_->core.dyn_mode = mi::DynPrecMode::Off;
    return ok;
}

void Moe::encode(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, uint32_t M) {
    impl_->core.encode(enc, w, x, y, M);
}

void Moe::encode_routed(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M) {
    impl_->core.encode_routed(enc, w, x, M);
}

id Moe::shared_slot_buf() const { return impl_->core.slots; }

size_t Moe::shared_slot_offset(uint32_t M) const {
    return static_cast<size_t>(M) * impl_->core.d.K * impl_->core.d.D * 2u;
}

void Moe::encode_reduce(id<MTLComputeCommandEncoder> enc, id y, uint32_t M) {
    impl_->core.encode_reduce(enc, y, M);
}

bool Moe::encode_inject(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, id h, id inject, uint32_t M) {
    return impl_->core.encode_inject(enc, w, x, y, h, inject, M);
}

void Moe::encode_router_topk_shared(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M) {
    impl_->core.encode_router_topk_shared(enc, w, x, M);
}

void Moe::encode_router_topk_tiled(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M,
                                   bool run_shared) {
    impl_->core.encode_router_topk_tiled(enc, w, x, M, run_shared);
}

id Moe::idx_buf() const { return impl_->core.idx; }
id Moe::wt_buf() const { return impl_->core.wt; }
id Moe::sg_buf() const { return impl_->core.sg; }
id Moe::mid_buf() const { return impl_->core.mid; }

}  // namespace q4m
