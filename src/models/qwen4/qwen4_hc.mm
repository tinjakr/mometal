// Qwen4 hyper-connection residual (layers.py GatedResidual, _inject; model.py tile and hyper_connection_mixer).
// Uses offline embedded shaders/tfc/tfc_hc_ple.metal (specialized via MTLFunctionConstantValues in init()).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_parts.hpp"
#include "mometal_fc.h"
#include "compute_pass.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4m {

namespace {

constexpr uint32_t HC_MAX_MR = 4u;

struct HcShape {
    uint32_t D = 2048;
    uint32_t HC = 4;
    uint32_t R = 256;
};

struct HcTune {
    uint32_t down_rb = 4;
    uint32_t down_sps = 4;
    uint32_t up_nsg = 8;
    uint32_t mm_down_bm = 64, mm_down_bm_s = 16, mm_down_bn = 32;
    uint32_t mm_up_bm = 64, mm_up_bm_s = 16, mm_up_bd = 8, mm_up_bd_s = 8;
    uint32_t mm_small_max = 48;
    uint32_t mm_target_tgs = 512;
    uint32_t mm_target_tgs_s = 256;
    uint32_t mm_min_steps = 4;
};

enum HcRole : int {
    HC_TILE = 0, HC_INJECT,
    HC_DOWNV_C1, HC_DOWNV_C2, HC_DOWNV_C3, HC_DOWNV_C4,
    HC_DOWNV_F1, HC_DOWNV_F2, HC_DOWNV_F3, HC_DOWNV_F4,
    HC_UPV1, HC_UPV2, HC_UPV3, HC_UPV4,
    HC_NORM_C, HC_NORM_F, HC_DOWN_MM_S, HC_REDUCE, HC_UP_MM_S,
    HC_NORM_CI,
    HC_DOWN_T, HC_UP_T,
    HC_NORM_M8, HC_NORM_CI8, HC_DOWN_C8, HC_DOWN_F8, HC_UP_M8,
    HC_DOWN_T288_C8, HC_DOWN_T288_F8, HC_UP_T288_M8,
    HC_DOWN_T288_C16, HC_DOWN_T288_F16, HC_UP_T288_M16,
    HC_DOWN_T272_C8, HC_DOWN_T272_F8, HC_UP_T272_M8,
    HC_DOWN_T272_C16, HC_DOWN_T272_F16, HC_UP_T272_M16,
    HC_COUNT
};

struct HcGrid { uint32_t x = 1, y = 1, z = 1, threads = 32; };

bool hc_supported(const HcShape& s, const HcTune& t, std::string* why_not) {
    const char* bad = nullptr;
    if (s.D == 0 || s.HC == 0 || s.R == 0) bad = "zero dimension";
    else if (s.HC > 8u) bad = "HC > 8 not supported by offline TFC kernels";
    else if (s.D % 1024u != 0 || s.D > 8192u) bad = "D must be a multiple of 1024 (<= 8192)";
    else if (s.HC * s.D > 32768u) bad = "HC * D > 32768";
    else if (s.HC * t.down_sps > 32u) bad = "HC * down_sps > 32";
    else if (t.down_sps == 0 || s.D % (512u * t.down_sps) != 0) bad = "D % (512 * down_sps) != 0";
    else if (s.R < 64u || s.R > 512u || s.R % 64u != 0 || 32u % (s.R / 32u) != 0)
        bad = "R must be 64, 128, 256 or 512";
    else if (s.D % (t.up_nsg * (32u / (s.R / 32u))) != 0) bad = "D % (up_nsg * dps) != 0";
    else if (s.R % t.mm_down_bn != 0) bad = "R % mm_down_bn != 0";
    else if (64u % s.HC != 0 || s.D % (64u / s.HC) != 0) bad = "HC must divide 64 and 64 / HC divide D";
    if (bad == nullptr) return true;
    if (why_not != nullptr) *why_not = std::string("hc: ") + bad;
    return false;
}

bool hc_mm_small(const HcTune& t, uint32_t M) { return M <= t.mm_small_max; }

uint32_t hc_split_k_t(const HcShape& s, uint32_t M) {
    const uint32_t tiles = (s.R / 64u) * ((M + 63u) / 64u), K = s.HC * s.D;
    uint32_t sk = 1;
    while (tiles * sk * 2u <= 640u && K % (sk * 2u * 64u) == 0u && K / (sk * 2u) >= 512u) sk *= 2u;
    return sk;
}

uint32_t hc_split_k(const HcShape& s, const HcTune& t, uint32_t M) {
    const bool small = hc_mm_small(t, M);
    const uint32_t bm = small ? t.mm_down_bm_s : t.mm_down_bm, bk = 64u, min_cols = 64u * t.mm_min_steps;
    const uint32_t tiles = (s.R / t.mm_down_bn) * ((M + bm - 1u) / bm), K = s.HC * s.D;
    uint32_t sk = 1;
    const uint32_t target = small ? t.mm_target_tgs_s : t.mm_target_tgs;
    while (tiles * sk * 2u <= target && K % (sk * 2u * bk) == 0u && K / (sk * 2u) >= min_cols) sk *= 2u;
    return sk;
}

HcGrid hc_grid(int role, const HcShape& s, const HcTune& t, uint32_t M) {
    HcGrid g;
    const uint32_t elems = M * s.HC * (s.D / 4u);
    switch (role) {
        case HC_TILE:
        case HC_INJECT: g.threads = 256; g.x = (elems + 255u) / 256u; break;
        case HC_DOWNV_C1: case HC_DOWNV_C2: case HC_DOWNV_C3: case HC_DOWNV_C4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + s.HC + t.down_rb - 1u) / t.down_rb; break;
        case HC_DOWNV_F1: case HC_DOWNV_F2: case HC_DOWNV_F3: case HC_DOWNV_F4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + t.down_rb - 1u) / t.down_rb; break;
        case HC_UPV1: case HC_UPV2: case HC_UPV3: case HC_UPV4:
            g.threads = t.up_nsg * 32u;
            g.x = s.D / (t.up_nsg * (32u / (s.R / 32u)));
            break;
        case HC_NORM_C: case HC_NORM_F: case HC_NORM_CI: g.threads = 256; g.x = M; break;
        case HC_DOWN_T: g.threads = 128; g.x = s.R / 64u; g.y = (M + 63u) / 64u; g.z = hc_split_k_t(s, M); break;
        case HC_UP_T: g.threads = 128; g.x = s.D / (64u / s.HC); g.y = (M + 63u) / 64u; break;
        case HC_DOWN_MM_S: {
            const uint32_t bm = t.mm_down_bm_s;
            g.threads = 128; g.x = s.R / t.mm_down_bn; g.y = (M + bm - 1u) / bm; g.z = hc_split_k(s, t, M);
            break;
        }
        case HC_REDUCE: g.threads = 256; g.x = (M * s.R + 31u) / 32u; break;
        case HC_UP_MM_S: {
            const uint32_t bm = t.mm_up_bm_s;
            g.threads = 128; g.x = s.D / t.mm_up_bd_s; g.y = (M + bm - 1u) / bm;
            break;
        }
        case HC_NORM_M8: case HC_NORM_CI8: g.threads = 256; g.x = M * s.HC; break;
        case HC_DOWN_C8:
        case HC_DOWN_T288_C8:
        case HC_DOWN_T288_C16:
        case HC_DOWN_T272_C8:
        case HC_DOWN_T272_C16: g.threads = 512; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWN_F8:
        case HC_DOWN_T288_F8:
        case HC_DOWN_T288_F16:
        case HC_DOWN_T272_F8:
        case HC_DOWN_T272_F16: g.threads = 512; g.x = (s.R + 7u) / 8u; break;
        case HC_UP_M8:
        case HC_UP_T288_M8:
        case HC_UP_T288_M16:
        case HC_UP_T272_M8:
        case HC_UP_T272_M16: g.threads = 32u * std::min<uint32_t>(s.R / 64u, 8u); g.x = s.D / 8u; break;
        default: break;
    }
    return g;
}

id<MTLComputePipelineState> hc_tfc_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
    const std::vector<std::pair<uint32_t, bool>>& bool_consts,
    uint32_t imm_mask) {
    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_hc_ple", lib, name, u32_consts, bool_consts,
        mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
}

int64_t numel(const mi::TensorView& t) { return t.numel(); }

}  // namespace

HcWeights load_hc(const mi::SafetensorsStore& st, const std::string& prefix) {
    HcWeights w;
    w.norm = st.get(prefix + ".hc_norm.weight");
    w.down = load_q4w(st, prefix + ".input_mix_weight_down");
    w.up = load_q4w(st, prefix + ".input_mix_weight_up");
    if (w.norm.dtype != mi::DType::BF16) throw std::runtime_error(prefix + ".hc_norm.weight: expected bf16");
    if (w.down.experts != 0 || w.up.experts != 0) throw std::runtime_error(prefix + ": expected 2-D mix weights");
    if (numel(w.norm) != static_cast<int64_t>(w.down.in) || w.up.out != w.down.in || w.up.in > w.down.out)
        throw std::runtime_error(prefix + ": hc_norm / input_mix_weight_down / input_mix_weight_up shapes disagree");
    return w;
}

struct HyperConn::Impl {
    Dims d;
    HcShape shape;
    HcTune tune;
    uint32_t small_max = 2u;
    id<MTLDevice> dev = nil;
    id<MTLComputePipelineState> pso[2][HC_COUNT] = {};     // [aligned] Q4_g64
    id<MTLComputePipelineState> pso_q8[2][HC_COUNT] = {};  // [aligned] Q8_g64 (populated only when has_q8)
    id<MTLBuffer> a = nil, rinv = nil, n = nil, part = nil, inj_dummy = nil;
    bool q8_ready = false;

    void dispatch(id<MTLComputeCommandEncoder> enc, int role, bool aligned, uint32_t M) const {
        const HcGrid g = hc_grid(role, shape, tune, M);
        [enc setComputePipelineState:pso[aligned ? 1 : 0][role]];
        [enc dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(g.threads, 1, 1)];
    }
    void dispatch_pass(mi::ComputePass& pass, int role, bool aligned, uint32_t M, bool is_q8 = false) const {
        const HcGrid g = hc_grid(role, shape, tune, M);
        id<MTLComputePipelineState> p = is_q8 ? pso_q8[aligned ? 1 : 0][role] : pso[aligned ? 1 : 0][role];
        pass.set_pipeline(p);
        pass.dispatch(MTLSizeMake(g.x, g.y, g.z), MTLSizeMake(g.threads, 1, 1));
    }
    static void barrier(id<MTLComputeCommandEncoder> enc) {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    static bool aligned(const Q4W& q, const mi::TensorView& norm) {
        return (q.w.offset % 4u) == 0u && (q.s.offset % 2u) == 0u &&
               (q.b.offset % 2u) == 0u && (norm.offset % 4u) == 0u;
    }
    void check(const HcWeights& w, bool combine, uint32_t M) const {
        const uint32_t K = d.HC * d.D;
        if (M > d.max_rows) throw std::invalid_argument("HyperConn: M above Dims::max_rows");
        if (w.down.in != K || w.down.out != d.R + (combine ? d.HC : 0u) || w.up.in != d.R || w.up.out != K ||
            numel(w.norm) != static_cast<int64_t>(K) || w.norm.dtype != mi::DType::BF16)
            throw std::invalid_argument(combine ? "HyperConn::encode_mix: weight shapes do not match Dims"
                                                : "HyperConn::encode_final: weight shapes do not match Dims");
    }
    void mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id<MTLBuffer> h, id<MTLBuffer> x, id<MTLBuffer> inject,
             uint32_t M, bool combine, id<MTLBuffer> y_inj = nil, bool allow_t288_m16 = true) const {
        check(w, combine, M);
        if (M == 0) return;
        mi::ComputePass pass(enc, enc.dispatchType == MTLDispatchTypeConcurrent);
        const uint32_t K = d.HC * d.D;
        const bool al_d = aligned(w.down, w.norm), al_u = aligned(w.up, w.norm);
        const bool q8_d = !w.down.is_q4(), q8_u = !w.up.is_q4();
        const bool any_q8 = q8_d || q8_u;
        if (any_q8 && !q8_ready) throw std::runtime_error("HyperConn: Q8 HC weight encountered without Q8 init");
        id<MTLBuffer> inj = combine ? inject : inj_dummy;
        if (M <= small_max) {
            for (uint32_t m0 = 0; m0 < M; m0 += HC_MAX_MR) {
                const uint32_t mr = std::min<uint32_t>(HC_MAX_MR, M - m0);
                const int down = (combine ? HC_DOWNV_C1 : HC_DOWNV_F1) + static_cast<int>(mr - 1);
                const size_t h_off = static_cast<size_t>(m0) * K * 4u;
                const size_t i_off = combine ? static_cast<size_t>(m0) * d.HC * 4u : 0u;
                pass.bind_buffers({w.down.w, w.down.s, w.down.b, {h, h_off}, w.norm, a, rinv, {inj, i_off}});
                pass.set_bytes(d.eps, 8);
                dispatch_pass(pass, down, al_d, mr, q8_d);
                pass.barrier();
                pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, {h, h_off}, w.norm, rinv, {x, static_cast<size_t>(m0) * d.D * 2u}});
                dispatch_pass(pass, HC_UPV1 + static_cast<int>(mr - 1), al_u, mr, q8_u);
                if (m0 + mr < M) pass.barrier();
            }
            return;
        }
        if (M <= 8u) {
            const bool dn_272 = w.down.is_tile272(), up_272 = w.up.is_tile272();
            const int dn_role = dn_272 ? (combine ? HC_DOWN_T272_C8 : HC_DOWN_T272_F8)
                                       : (combine ? HC_DOWN_T288_C8 : HC_DOWN_T288_F8);
            const int up_role = up_272 ? HC_UP_T272_M8 : HC_UP_T288_M8;
            if (!any_q8 && y_inj == nil && w.down.tile.valid() && w.up.tile.valid() &&
                pso[0][dn_role] != nil && pso[0][up_role] != nil) {
                pass.bind_buffers({w.down.tile, h, w.norm, a, inj, rinv});
                pass.set_bytes(M, 6);
                pass.set_bytes(d.eps, 7);
                if (dn_272) { const uint32_t eb = w.down.tile_exp_base0; pass.set_bytes(eb, 8); }
                dispatch_pass(pass, dn_role, false, M);
                pass.barrier();
                pass.bind_buffers({w.up.tile, a, h, w.norm, rinv, x});
                pass.set_bytes(M, 6);
                if (up_272) { const uint32_t eb = w.up.tile_exp_base0; pass.set_bytes(eb, 7); }
                dispatch_pass(pass, up_role, false, M);
                return;
            }
            pass.bind_buffers({h, w.norm, n});
            pass.set_bytes(d.eps, 3);
            if (y_inj != nil) pass.bind_buffers({y_inj, inj}, 4);
            dispatch_pass(pass, y_inj != nil ? HC_NORM_CI8 : HC_NORM_M8, false, M);
            pass.barrier();
            pass.bind_buffers({w.down.w, w.down.s, w.down.b, n, a, inj});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, combine ? HC_DOWN_C8 : HC_DOWN_F8, al_d, M, q8_d);
            pass.barrier();
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, n, x});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, HC_UP_M8, al_u, M, q8_u);
            return;
        }
        if (!any_q8 && allow_t288_m16 && M <= 16u && y_inj == nil && w.down.tile.valid() && w.up.tile.valid()) {
            const bool dn_272 = w.down.is_tile272(), up_272 = w.up.is_tile272();
            const int dn_role = dn_272 ? (combine ? HC_DOWN_T272_C16 : HC_DOWN_T272_F16)
                                       : (combine ? HC_DOWN_T288_C16 : HC_DOWN_T288_F16);
            const int up_role = up_272 ? HC_UP_T272_M16 : HC_UP_T288_M16;
            if (pso[0][dn_role] != nil && pso[0][up_role] != nil) {
                pass.bind_buffers({w.down.tile, h, w.norm, a, inj, rinv});
                pass.set_bytes(M, 6);
                pass.set_bytes(d.eps, 7);
                if (dn_272) { const uint32_t eb = w.down.tile_exp_base0; pass.set_bytes(eb, 8); }
                dispatch_pass(pass, dn_role, false, M);
                pass.barrier();
                pass.bind_buffers({w.up.tile, a, h, w.norm, rinv, x});
                pass.set_bytes(M, 6);
                if (up_272) { const uint32_t eb = w.up.tile_exp_base0; pass.set_bytes(eb, 7); }
                dispatch_pass(pass, up_role, false, M);
                return;
            }
        }
        const bool small = hc_mm_small(tune, M);
        const uint32_t sk = small ? hc_split_k(shape, tune, M) : hc_split_k_t(shape, M);
        pass.bind_buffers({h, w.norm, w.down.w, w.down.s, w.down.b, n, rinv, inj});
        pass.set_bytes(d.eps, 8);
        if (y_inj != nil) pass.bind_buffers({y_inj}, 9);
        dispatch_pass(pass, y_inj != nil ? HC_NORM_CI : (combine ? HC_NORM_C : HC_NORM_F), false, M, q8_d);
        pass.barrier();
        pass.bind_buffers({w.down.w, w.down.s, w.down.b, n, a});
        pass.set_bytes(M, 5);
        pass.bind_buffers({part}, 6);
        dispatch_pass(pass, small ? HC_DOWN_MM_S : HC_DOWN_T, al_d, M, q8_d);
        pass.barrier();
        if (sk > 1u) {
            const uint32_t msk[2] = {M, sk};
            pass.bind_buffers({part, a});
            pass.set_bytes_raw(msk, sizeof(msk), 2);
            dispatch_pass(pass, HC_REDUCE, false, M);
            pass.barrier();
        }
        if (small) {
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, h, w.norm, rinv, x});
            pass.set_bytes(M, 8);
            dispatch_pass(pass, HC_UP_MM_S, al_u, M, q8_u);
        } else {
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, n, x});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, HC_UP_T, al_u, M, q8_u);
        }
    }
};

HyperConn::HyperConn() : impl_(std::make_unique<Impl>()) {}
HyperConn::~HyperConn() = default;

void HyperConn::init(id<MTLDevice> dev, const Dims& d, bool has_q8) {
    Impl& I = *impl_;
    I.d = d;
    I.dev = dev;
    I.shape = HcShape{d.D, d.HC, d.R};
    if (auto e = mi::options::get_u64(mi::options::OptionId::HcSmallMax)) I.small_max = static_cast<uint32_t>(*e);
    std::string why;
    if (!hc_supported(I.shape, I.tune, &why)) throw std::invalid_argument("HyperConn::init: " + why);
    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m30.metallib");
        if (lib == nil) throw std::runtime_error("HyperConn::init: embedded tfc_hc_ple_m30.metallib unavailable");

        const uint32_t hc_cap = (d.HC <= 4u) ? 4u : 8u;
        const std::string hc_sfx = "_hc" + std::to_string(hc_cap);
        const uint32_t ni_full = (d.HC * d.D) / 1024u;
        const uint32_t ni_cap = (ni_full <= 8u) ? 8u : ((ni_full <= 16u) ? 16u : 32u);
        const uint32_t ni8 = d.D / 1024u;
        const uint32_t ni8_cap = (ni8 <= 2u) ? 2u : ((ni8 <= 4u) ? 4u : 8u);
        const uint32_t up_ks = std::min<uint32_t>(d.R / 64u, 8u);
        const std::vector<std::pair<uint32_t, uint32_t>> u32_dhc = {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}};
        const std::vector<std::pair<uint32_t, uint32_t>> u32_all = {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}, {mi::fc::FC_DIM_N, d.R}};
        const std::vector<std::pair<uint32_t, uint32_t>> u32_red = {{mi::fc::FC_HC_BRANCHES, d.HC}, {mi::fc::FC_DIM_N, d.R}};

        // Alignment-independent kernels
        id<MTLComputePipelineState> p_tile     = hc_tfc_pipeline(dev, lib, "tfc_hc_tile", u32_dhc, {}, 0u);
        id<MTLComputePipelineState> p_inject   = hc_tfc_pipeline(dev, lib, "tfc_hc_inject", u32_dhc, {}, 0u);
        id<MTLComputePipelineState> p_reduce   = hc_tfc_pipeline(dev, lib, "tfc_hc_reduce", u32_red, {}, 0u);
        id<MTLComputePipelineState> p_norm_c   = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_c_ni" + std::to_string(ni_cap), u32_all, {{mi::fc::FC_ALIGNED16, false}}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_f   = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_f_ni" + std::to_string(ni_cap), u32_all, {{mi::fc::FC_ALIGNED16, false}}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_ci  = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_ci_ni" + std::to_string(ni_cap), u32_all, {{mi::fc::FC_ALIGNED16, false}}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_m8  = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_m8_ni" + std::to_string(ni8_cap), u32_dhc, {{mi::fc::FC_ALIGNED16, false}}, 0x2u);
        id<MTLComputePipelineState> p_norm_ci8 = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_ci8_ni" + std::to_string(ni8_cap), u32_dhc, {{mi::fc::FC_ALIGNED16, false}}, 0x2u);
        id<MTLComputePipelineState> p_down_t288_c8 = nil, p_down_t288_f8 = nil, p_up_t288_m8 = nil;
        id<MTLComputePipelineState> p_down_t288_c16 = nil, p_down_t288_f16 = nil, p_up_t288_m16 = nil;
        id<MTLComputePipelineState> p_down_t272_c8 = nil, p_down_t272_f8 = nil, p_up_t272_m8 = nil;
        id<MTLComputePipelineState> p_down_t272_c16 = nil, p_down_t272_f16 = nil, p_up_t272_m16 = nil;
        if (d.HC <= 4u && d.R == 256u && (d.D % 256u) == 0u) {
            std::vector<std::pair<uint32_t, uint32_t>> u32_t272 = u32_all;
            u32_t272.emplace_back(mi::fc::FC_QUANT_SCHEME, 1u);
            p_down_t288_c8 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m8", u32_all, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x5u);
            p_down_t288_f8 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m8", u32_all, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x5u);
            p_up_t288_m8   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t288_m8_ks4" + hc_sfx, u32_all, {}, 0x9u);
            if ([p_down_t288_c8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_down_t288_f8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_up_t288_m8 maxTotalThreadsPerThreadgroup] < 128u) {
                p_down_t288_c8 = nil; p_down_t288_f8 = nil; p_up_t288_m8 = nil;
            }
            p_down_t288_c16 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m16", u32_all, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x5u);
            p_down_t288_f16 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m16", u32_all, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x5u);
            p_up_t288_m16   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t288_m16_ks4" + hc_sfx, u32_all, {}, 0x9u);
            if ([p_down_t288_c16 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_down_t288_f16 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_up_t288_m16 maxTotalThreadsPerThreadgroup] < 128u) {
                p_down_t288_c16 = nil; p_down_t288_f16 = nil; p_up_t288_m16 = nil;
            }
            p_down_t272_c8 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m8", u32_t272, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x5u);
            p_down_t272_f8 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m8", u32_t272, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x5u);
            p_up_t272_m8   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t288_m8_ks4" + hc_sfx, u32_t272, {}, 0x9u);
            if ([p_down_t272_c8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_down_t272_f8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_up_t272_m8 maxTotalThreadsPerThreadgroup] < 128u) {
                p_down_t272_c8 = nil; p_down_t272_f8 = nil; p_up_t272_m8 = nil;
            }
            p_down_t272_c16 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m16", u32_t272, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x5u);
            p_down_t272_f16 = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t288_m16", u32_t272, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x5u);
            p_up_t272_m16   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t288_m16_ks4" + hc_sfx, u32_t272, {}, 0x9u);
            if ([p_down_t272_c16 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_down_t272_f16 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_up_t272_m16 maxTotalThreadsPerThreadgroup] < 128u) {
                p_down_t272_c16 = nil; p_down_t272_f16 = nil; p_up_t272_m16 = nil;
            }
        }

        for (int al = 0; al < 2; ++al) {
            const bool a16 = (al == 1);
            const std::vector<std::pair<uint32_t, bool>> b_al = {{mi::fc::FC_ALIGNED16, a16}};
            I.pso[al][HC_TILE]     = p_tile;
            I.pso[al][HC_INJECT]   = p_inject;
            I.pso[al][HC_REDUCE]   = p_reduce;
            I.pso[al][HC_NORM_C]   = p_norm_c;
            I.pso[al][HC_NORM_F]   = p_norm_f;
            I.pso[al][HC_NORM_CI]  = p_norm_ci;
            I.pso[al][HC_NORM_M8]  = p_norm_m8;
            I.pso[al][HC_NORM_CI8] = p_norm_ci8;
            for (uint32_t mr = 1u; mr <= 4u; ++mr) {
                I.pso[al][HC_DOWNV_C1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_c" + std::to_string(mr), u32_all, b_al, 0x7u);
                I.pso[al][HC_DOWNV_F1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_f" + std::to_string(mr), u32_all, b_al, 0x7u);
                I.pso[al][HC_UPV1     + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_upv_m" + std::to_string(mr) + hc_sfx, u32_all, b_al, 0x7u);
            }
            I.pso[al][HC_DOWN_MM_S] = hc_tfc_pipeline(dev, lib, "tfc_hc_down_mm_s", u32_all, b_al, 0x7u);
            I.pso[al][HC_UP_MM_S]   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_mm_s" + hc_sfx, u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_T]    = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t", u32_all, b_al, 0x7u);
            I.pso[al][HC_UP_T]      = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t", u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_C8]   = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_all, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, true}}, 0x7u);
            I.pso[al][HC_DOWN_F8]      = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_all, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, false}}, 0x7u);
            I.pso[al][HC_UP_M8]        = hc_tfc_pipeline(dev, lib, "tfc_hc_up_m8_ks" + std::to_string(up_ks) + hc_sfx, u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_T288_C8]  = p_down_t288_c8;
            I.pso[al][HC_DOWN_T288_F8]  = p_down_t288_f8;
            I.pso[al][HC_UP_T288_M8]    = p_up_t288_m8;
            I.pso[al][HC_DOWN_T288_C16] = p_down_t288_c16;
            I.pso[al][HC_DOWN_T288_F16] = p_down_t288_f16;
            I.pso[al][HC_UP_T288_M16]   = p_up_t288_m16;
            I.pso[al][HC_DOWN_T272_C8]  = p_down_t272_c8;
            I.pso[al][HC_DOWN_T272_F8]  = p_down_t272_f8;
            I.pso[al][HC_UP_T272_M8]    = p_up_t272_m8;
            I.pso[al][HC_DOWN_T272_C16] = p_down_t272_c16;
            I.pso[al][HC_DOWN_T272_F16] = p_down_t272_f16;
            I.pso[al][HC_UP_T272_M16]   = p_up_t272_m16;
        }
    }
    for (int al = 0; al < 2; ++al)
        for (int r = 0; r < HC_COUNT; ++r) {
            if (I.pso[al][r] == nil) continue;
            const HcGrid g = hc_grid(r, I.shape, I.tune, 1);
            if ([I.pso[al][r] maxTotalThreadsPerThreadgroup] < g.threads)
                throw std::runtime_error("HyperConn::init: pipeline allows fewer threads per threadgroup than its dispatch");
        }
    const size_t rows = std::max<uint32_t>(d.max_rows, 1u);
    const MTLResourceOptions opt = MTLResourceStorageModePrivate;
    I.a = [dev newBufferWithLength:rows * d.R * sizeof(float) options:opt];
    I.rinv = [dev newBufferWithLength:rows * d.HC * sizeof(float) options:opt];
    I.n = [dev newBufferWithLength:rows * d.HC * d.D * 2u options:opt];
    size_t part_floats = 1;
    for (uint32_t M = I.small_max + 1; M <= d.max_rows; ++M)
        part_floats = std::max<size_t>(part_floats, size_t(std::max(hc_split_k(I.shape, I.tune, M), hc_split_k_t(I.shape, M))) * M * d.R);
    I.part = [dev newBufferWithLength:part_floats * sizeof(float) options:opt];
    I.inj_dummy = [dev newBufferWithLength:16 options:opt];
    if (I.a == nil || I.rinv == nil || I.n == nil || I.part == nil || I.inj_dummy == nil)
        throw std::runtime_error("HyperConn::init: scratch allocation failed");
    I.q8_ready = false;
    if (has_q8) {
        @autoreleasepool {
            id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m30.metallib");
            const uint32_t hc_cap = (d.HC <= 4u) ? 4u : 8u;
            const std::string hc_sfx = "_hc" + std::to_string(hc_cap);
            const uint32_t ni_full = (d.HC * d.D) / 1024u;
            const uint32_t ni_cap = (ni_full <= 8u) ? 8u : ((ni_full <= 16u) ? 16u : 32u);
            const std::vector<std::pair<uint32_t, uint32_t>> u32_q8 = {
                {mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC},
                {mi::fc::FC_DIM_N, d.R}, {mi::fc::FC_QUANT_SCHEME, 2u}
            };
            id<MTLComputePipelineState> p_norm_c_q8  = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_c_ni"  + std::to_string(ni_cap), u32_q8, {{mi::fc::FC_ALIGNED16, false}}, 0x1Eu);
            id<MTLComputePipelineState> p_norm_f_q8  = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_f_ni"  + std::to_string(ni_cap), u32_q8, {{mi::fc::FC_ALIGNED16, false}}, 0x1Eu);
            id<MTLComputePipelineState> p_norm_ci_q8 = hc_tfc_pipeline(dev, lib, "tfc_hc_norm_ci_ni" + std::to_string(ni_cap), u32_q8, {{mi::fc::FC_ALIGNED16, false}}, 0x1Eu);
            const uint32_t up_ks = std::min<uint32_t>(d.R / 64u, 8u);
            for (int al = 0; al < 2; ++al) {
                const bool a16 = (al == 1);
                const std::vector<std::pair<uint32_t, bool>> b_al = {{mi::fc::FC_ALIGNED16, a16}};
                I.pso_q8[al][HC_NORM_C]  = p_norm_c_q8;
                I.pso_q8[al][HC_NORM_F]  = p_norm_f_q8;
                I.pso_q8[al][HC_NORM_CI] = p_norm_ci_q8;
                for (uint32_t mr = 1u; mr <= 4u; ++mr) {
                    I.pso_q8[al][HC_DOWNV_C1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_c" + std::to_string(mr), u32_q8, b_al, 0x7u);
                    I.pso_q8[al][HC_DOWNV_F1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_downv_f" + std::to_string(mr), u32_q8, b_al, 0x7u);
                    I.pso_q8[al][HC_UPV1     + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, "tfc_hc_upv_m" + std::to_string(mr) + hc_sfx, u32_q8, b_al, 0x7u);
                }
                I.pso_q8[al][HC_DOWN_MM_S] = hc_tfc_pipeline(dev, lib, "tfc_hc_down_mm_s", u32_q8, b_al, 0x7u);
                I.pso_q8[al][HC_UP_MM_S]   = hc_tfc_pipeline(dev, lib, "tfc_hc_up_mm_s" + hc_sfx, u32_q8, b_al, 0x7u);
                I.pso_q8[al][HC_DOWN_T]    = hc_tfc_pipeline(dev, lib, "tfc_hc_down_t", u32_q8, b_al, 0x7u);
                I.pso_q8[al][HC_UP_T]      = hc_tfc_pipeline(dev, lib, "tfc_hc_up_t", u32_q8, b_al, 0x7u);
                I.pso_q8[al][HC_DOWN_C8]   = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_q8, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, true}}, 0x7u);
                I.pso_q8[al][HC_DOWN_F8]   = hc_tfc_pipeline(dev, lib, "tfc_hc_down_m8", u32_q8, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, false}}, 0x7u);
                I.pso_q8[al][HC_UP_M8]     = hc_tfc_pipeline(dev, lib, "tfc_hc_up_m8_ks" + std::to_string(up_ks) + hc_sfx, u32_q8, b_al, 0x7u);
            }
        }
        for (int al = 0; al < 2; ++al)
            for (int r = 0; r < HC_COUNT; ++r) {
                if (I.pso_q8[al][r] == nil) continue;
                const HcGrid g = hc_grid(r, I.shape, I.tune, 1);
                if ([I.pso_q8[al][r] maxTotalThreadsPerThreadgroup] < g.threads)
                    throw std::runtime_error("HyperConn::init: Q8 pipeline allows fewer threads per threadgroup than its dispatch");
            }
        I.q8_ready = true;
    }
}

void HyperConn::encode_tile(id<MTLComputeCommandEncoder> enc, id e, id h, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_tile: M above Dims::max_rows");
    bind_buffers(enc, {e, h});
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:2];
    I.dispatch(enc, HC_TILE, false, M);
}

void HyperConn::encode_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, id inject, uint32_t M,
                           bool allow_t288_m16) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true, nil, allow_t288_m16);
}

void HyperConn::encode_inject(id<MTLComputeCommandEncoder> enc, id h, id y, id inject, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_inject: M above Dims::max_rows");
    bind_buffers(enc, {h, y, inject});
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:3];
    I.dispatch(enc, HC_INJECT, false, M);
}

void HyperConn::encode_inject_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id y, id x, id inject, uint32_t M) {
    Impl& I = *impl_;
    if (M <= I.small_max) {
        encode_inject(enc, h, y, inject, M);
        Impl::barrier(enc);
        I.mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true);
        return;
    }
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_inject_mix: M above Dims::max_rows");
    I.mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true, (id<MTLBuffer>)y);
}

void HyperConn::encode_final(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, uint32_t M) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, nil, M, false);
}

}  // namespace q4m
