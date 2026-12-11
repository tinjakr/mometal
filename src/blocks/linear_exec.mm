#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "linear_exec.hpp"
#include "../core/metal_bind.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace mi::blocks {

namespace {

struct QmmParamsHost {
    uint32_t M, N, K, add_residual;
};

struct QmmSkParamsHost {
    uint32_t M, N, K, add_residual, num_splits;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline void barrier_if_concurrent(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

} // namespace

bool LinearExec::probe_metal4_nax(MetalContext& ctx) {
    const char* f_m4 = std::getenv("MOMETAL_FORCE_METAL4");
    const char* d_m4 = std::getenv("MOMETAL_DISABLE_METAL4");
    const bool force_m4   = (f_m4 != nullptr && std::string(f_m4) == "1");
    const bool disable_m4 = (d_m4 != nullptr && std::string(d_m4) == "1");
    if (ctx.supports_metal4() && !disable_m4 && (ctx.supports_apple10() || force_m4)) {
        return ctx.load_library_metal4("m4_matmul", std::string(MOMETAL_SHADER_DIR) + "/m4_matmul.metal");
    }
    return false;
}

void LinearExec::init(MetalContext& ctx,
                      const std::vector<mi::LinearShape>& lin_shapes,
                      const std::vector<std::pair<uint32_t, uint32_t>>& sw_shapes,
                      const LinearExecConfig& cfg) {
    init(ctx.device(), lin_shapes, sw_shapes, cfg, &ctx);
}

void LinearExec::init(id dev_id,
                      const std::vector<mi::LinearShape>& lin_shapes,
                      const std::vector<std::pair<uint32_t, uint32_t>>& sw_shapes,
                      const LinearExecConfig& cfg,
                      MetalContext* opt_ctx) {
    dev_ = dev_id;
    tfc_lin_lib_ = nil;
    m4_lib_ = nil;
    cache_tag_ = cfg.cache_tag;
    lins_.clear();
    sws_.clear();
    m4_dyn_tiled_.clear();
    m4_dyn_sw_.clear();
    m4_dyn_lmh_.clear();
    dyn_sw_m3_.clear();
    n_psos_ = 0;
    enable_q4d_gemv1_ = cfg.enable_q4d_gemv1;
    q4d_g1_r_   = std::max(1u, cfg.q4d_g1_r);
    q4d_g1_nsg_ = std::max(1u, cfg.q4d_g1_nsg);
    metal4_nax_active_ = false;
    pso_smalln_ = nil;
    pso_m4_tiled_ = nil;
    pso_m4_tiled_a16_ = nil;
    pso_m4_sw_ = nil;
    pso_m4_sw_a16_ = nil;
    pso_m4_lmh_ = nil;
    pso_m4_lmh_a16_ = nil;

    for (const auto& [N, K] : sw_shapes) {
        std::string why;
        if (!mi::swiglu_supported(N, K, &why)) {
            throw std::runtime_error("LinearExec: " + why);
        }
    }

    bool need_m4_lin_base = false;
    bool need_m4_lin_a16  = false;
    std::vector<std::pair<uint32_t, bool>> need_m4_dyn_lins;
    for (const auto& ls : lin_shapes) {
        if (ls.qscheme == 0u) {
            if (ls.a16) need_m4_lin_a16 = true;
            else        need_m4_lin_base = true;
        } else {
            const std::pair<uint32_t, bool> key{ls.qscheme, ls.a16};
            if (std::find(need_m4_dyn_lins.begin(), need_m4_dyn_lins.end(), key) == need_m4_dyn_lins.end()) {
                need_m4_dyn_lins.push_back(key);
            }
        }
    }
    const bool need_m4_sw = !sw_shapes.empty();

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)dev_id;
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (lib == nil) {
            throw std::runtime_error("LinearExec: embedded tfc_linear_m30.metallib unavailable");
        }
        tfc_lin_lib_ = lib;
        id<MTLLibrary> q4d_lib = nil;
        if (cfg.enable_q4d_gemv1) {
            q4d_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
            if (q4d_lib == nil) {
                throw std::runtime_error("LinearExec: embedded tfc_q4dec_m30.metallib unavailable");
            }
        }

        const PipelineHints sw_hints   = PipelineHints::immutable_buffers(0x3Fu, true);
        const PipelineHints lin_hints  = PipelineHints::immutable_buffers(cfg.imm_mask ? cfg.imm_mask : 0x7u, true);
        const PipelineHints tile_hints = PipelineHints::immutable_buffers(0x1u, true);
        const PipelineHints red_hints  = PipelineHints::immutable_buffers(0x0u, true);
        auto make_fc = [&](id<MTLLibrary> target_lib, const char* fn,
                           const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                           const std::vector<std::pair<uint32_t, bool>>& bs,
                           const PipelineHints& h) -> id {
            ++n_psos_;
            return MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, target_lib, fn, u32s, bs, h);
        };

        sws_.reserve(sw_shapes.size());
        for (const auto& [N, K] : sw_shapes) {
            SwSet s;
            s.n = N;
            s.k = K;
            for (int r = 0; r < mi::SW_COUNT; ++r) {
                const mi::TfcLinearArgs a = mi::swiglu_tfc_args(r, N, K);
                s.pso[r] = make_fc(lib, a.fn, a.u32, a.b, sw_hints);
            }
            if (cfg.enable_tile_q4 && (N % 32u) == 0u && (K % 64u) == 0u) {
                const std::vector<std::pair<uint32_t, uint32_t>> nk = {
                    {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}
                };
                s.t576_gemv1 = make_fc(lib, "tfc_sw_t576_gemv1", {{mi::fc::FC_DIM_K, K}}, {}, tile_hints);
                s.t576_nb1   = make_fc(lib, "tfc_sw_t576_nb1",   nk, {}, tile_hints);
                s.t576_nb2   = make_fc(lib, "tfc_sw_t576_nb2",   nk, {}, tile_hints);
                s.t576_nb3   = make_fc(lib, "tfc_sw_t576_nb3",   nk, {}, tile_hints);
                s.t576_tiled = make_fc(lib, "tfc_sw_t576_tiled", nk, {}, tile_hints);
            }
            sws_.push_back(s);
        }

        lins_.reserve(lin_shapes.size());
        for (const auto& ls : lin_shapes) {
            LinSet s;
            s.n = ls.N;
            s.k = ls.K;
            s.a16 = ls.a16;
            s.qscheme = ls.qscheme;
            for (int r = 0; r < mi::LIN_COUNT; ++r) {
                if ((ls.roles >> r) & 1u) {
                    const mi::TfcLinearArgs a = mi::linear_tfc_args(r, ls.N, ls.K, ls.a16, ls.qscheme);
                    const bool is_red = (r == mi::LIN_RED || r == mi::LIN_RED1 || r == mi::LIN_RED8);
                    s.pso[r] = make_fc(lib, a.fn, a.u32, a.b, is_red ? red_hints : lin_hints);
                }
            }
            if (cfg.enable_tile_q4 && ls.qscheme == 0u && ls.a16 && (ls.N % 64u) == 0u && (ls.K % 64u) == 0u) {
                const std::vector<std::pair<uint32_t, uint32_t>> nk = {
                    {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}
                };
                s.t288_gemv1 = make_fc(lib, "tfc_lin_t288_gemv1", {{mi::fc::FC_DIM_K, ls.K}}, {}, tile_hints);
                s.t288_nb1   = make_fc(lib, "tfc_lin_t288_nb1",   nk, {}, tile_hints);
                s.t288_nb2   = make_fc(lib, "tfc_lin_t288_nb2",   nk, {}, tile_hints);
                s.t288_nb3   = make_fc(lib, "tfc_lin_t288_nb3",   nk, {}, tile_hints);
                s.t288_tiled = make_fc(lib, "tfc_lin_t288_tiled", nk, {}, tile_hints);
                if ((ls.roles >> mi::LIN1_P) & 1u) {
                    s.t288_gemv1_p = make_fc(lib, "tfc_lin_t288_gemv1_part",
                                             {{mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, 2u}},
                                             {}, tile_hints);
                }
                if ((ls.roles >> mi::LIN8_P) & 1u) {
                    s.t288_nb1_p = make_fc(lib, "tfc_lin_t288_nb1_part",
                                           {{mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K},
                                            {mi::fc::FC_SPLIT_K, mi::linear_sk(ls.K)}},
                                           {}, tile_hints);
                }
                if ((ls.roles >> mi::LIN8_P8) & 1u) {
                    s.t288_nb1_p8 = make_fc(lib, "tfc_lin_t288_nb1_part",
                                            {{mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, 8u}},
                                            {}, tile_hints);
                }
            }
            if (q4d_lib != nil) {
                std::vector<std::pair<uint32_t, uint32_t>> g1_u32 = {{mi::fc::FC_DIM_K, ls.K}};
                if (ls.qscheme != 0u) g1_u32.push_back({mi::fc::FC_QUANT_SCHEME, ls.qscheme});
                s.g1 = make_fc(q4d_lib, "tfc_q4d_gemv", g1_u32, {},
                               PipelineHints::immutable_buffers(0x7u, true));
            }
            lins_.push_back(s);
        }

        if (cfg.enable_smalln_fallback) {
            id<MTLLibrary> common_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "common_m30.metallib");
            if (common_lib == nil) {
                throw std::runtime_error("LinearExec: embedded common_m30.metallib unavailable for smalln fallback");
            }
            pso_smalln_ = MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, common_lib, "qmm_q4_g64_smalln_f16x", {}, {});
            ++n_psos_;
        }

        bool m4_ready = false;
        if (cfg.enable_metal4_nax) {
            if (opt_ctx != nullptr) {
                if (probe_metal4_nax(*opt_ctx)) {
                    m4_lib_ = opt_ctx->library("m4_matmul");
                    m4_ready = (m4_lib_ != nil);
                }
            } else if (MetalContext::device_metal4_nax_active(dev)) {
                m4_lib_ = MetalContext::load_embedded_metal4_library(dev, "m4_matmul_m40.metallib");
                m4_ready = (m4_lib_ != nil);
            }
        }
        if (m4_ready) {
            auto make_m4_pso = [&](const std::string& fn,
                                   const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                                   const std::vector<std::pair<uint32_t, bool>>& bs,
                                   bool is_swiglu = false) -> id {
                PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, true)
                                            : PipelineHints::q4_weights(true);
                if (opt_ctx != nullptr) {
                    if (u32s.empty() && bs.empty()) return opt_ctx->pipeline("m4_matmul", fn);
                    return opt_ctx->pipeline_u32_constants("m4_matmul", fn, "", u32s, bs, h);
                }
                return MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, m4_lib_, fn, u32s, bs, h);
            };
            auto pso_m4_a16 = [&](const std::string& fn, bool is_swiglu = false) -> id {
                return make_m4_pso(fn, {}, {{30u, true}}, is_swiglu);
            };
            try {
                id m4_t_base   = need_m4_lin_base       ? make_m4_pso("qmm_q4_g64_tiled_f16x_m4", {}, {}) : nil;
                id m4_t_a16    = need_m4_lin_a16        ? pso_m4_a16("qmm_q4_g64_tiled_f16x_m4") : nil;
                id m4_sw_base  = need_m4_sw             ? make_m4_pso("qmm_q4_g64_swiglu_f16x_m4", {}, {}, true) : nil;
                id m4_sw_a16   = need_m4_sw             ? pso_m4_a16("qmm_q4_g64_swiglu_f16x_m4", true) : nil;
                id m4_lmh_base = nil;
                id m4_lmh_a16  = nil;
                std::unordered_map<uint64_t, id> dyn_lmh_tmp;
                if (cfg.want_m4_lmhead_base) {
                    if (cfg.m4_lmhead_qscheme == 0u) {
                        m4_lmh_base = make_m4_pso("qmm_q4_g64_tiled_lmhead_max_f16x_m4", {}, {});
                    } else {
                        id p = make_m4_pso("qmm_dyn_tiled_lmhead_max_f16x_m4",
                                           {{mi::fc::FC_QUANT_SCHEME, cfg.m4_lmhead_qscheme}}, {{30u, false}});
                        dyn_lmh_tmp[(uint64_t(cfg.m4_lmhead_qscheme) << 1u) | 0ull] = p;
                        m4_lmh_base = p;
                    }
                }
                if (cfg.want_m4_lmhead_a16) {
                    if (cfg.m4_lmhead_qscheme == 0u) {
                        m4_lmh_a16 = pso_m4_a16("qmm_q4_g64_tiled_lmhead_max_f16x_m4");
                    } else {
                        id p = make_m4_pso("qmm_dyn_tiled_lmhead_max_f16x_m4",
                                           {{mi::fc::FC_QUANT_SCHEME, cfg.m4_lmhead_qscheme}}, {{30u, true}});
                        dyn_lmh_tmp[(uint64_t(cfg.m4_lmhead_qscheme) << 1u) | 1ull] = p;
                        m4_lmh_a16 = p;
                    }
                }
                std::unordered_map<uint64_t, id> dyn_tiled_tmp;
                bool dyn_ok = true;
                for (const auto& [qs, a16] : need_m4_dyn_lins) {
                    id p = make_m4_pso("qmm_dyn_tiled_f16x_m4",
                                       {{mi::fc::FC_QUANT_SCHEME, qs}}, {{30u, a16}});
                    if (p == nil) { dyn_ok = false; break; }
                    dyn_tiled_tmp[(uint64_t(qs) << 1u) | (a16 ? 1ull : 0ull)] = p;
                    ++n_psos_;
                }
                const bool ok = dyn_ok &&
                    (!need_m4_lin_base        || m4_t_base   != nil) &&
                    (!need_m4_lin_a16         || m4_t_a16    != nil) &&
                    (!need_m4_sw              || (m4_sw_base != nil && m4_sw_a16 != nil)) &&
                    (!cfg.want_m4_lmhead_base || m4_lmh_base != nil) &&
                    (!cfg.want_m4_lmhead_a16  || m4_lmh_a16  != nil);
                if (ok) {
                    pso_m4_tiled_     = m4_t_base;
                    pso_m4_tiled_a16_ = m4_t_a16;
                    pso_m4_sw_        = m4_sw_base;
                    pso_m4_sw_a16_    = m4_sw_a16;
                    if (cfg.m4_lmhead_qscheme == 0u) {
                        pso_m4_lmh_     = m4_lmh_base;
                        pso_m4_lmh_a16_ = m4_lmh_a16;
                    }
                    m4_dyn_tiled_ = std::move(dyn_tiled_tmp);
                    m4_dyn_lmh_   = std::move(dyn_lmh_tmp);
                    metal4_nax_active_ = true;
                } else {
                    m4_lib_ = nil;
                    std::fprintf(stderr, "[metal4] Failed to resolve m4_matmul PSO(s); falling back to Metal 3.0\n");
                }
            } catch (const std::exception& e) {
                m4_lib_ = nil;
                std::fprintf(stderr, "[metal4] m4_matmul PSO init failed (%s); falling back to Metal 3.0\n", e.what());
            } catch (...) {
                m4_lib_ = nil;
                std::fprintf(stderr, "[metal4] m4_matmul PSO init failed; falling back to Metal 3.0\n");
            }
        }
    }
}

const LinearExec::LinSet* LinearExec::find_lin(uint32_t n, uint32_t k, bool a16, uint32_t qscheme) const noexcept {
    for (const auto& s : lins_) {
        if (s.n == n && s.k == k && s.a16 == a16 && s.qscheme == qscheme) return &s;
    }
    return nullptr;
}

const LinearExec::LinSet* LinearExec::find_lin_tile(uint32_t n, uint32_t k) const noexcept {
    for (const auto& s : lins_) {
        if (s.n == n && s.k == k && s.t288_nb1 != nil) return &s;
    }
    return nullptr;
}

const LinearExec::SwSet* LinearExec::find_sw(uint32_t n, uint32_t k) const noexcept {
    for (const auto& s : sws_) {
        if (s.n == n && s.k == k) return &s;
    }
    return nullptr;
}

id LinearExec::pso_linear(const Q4MatRef& w, int role) const {
    const bool a16 = w.aligned16();
    const LinSet* s = find_lin(w.out_dim, w.in_dim, a16, w.qscheme);
    if (s == nullptr || role < 0 || role >= mi::LIN_COUNT || s->pso[role] == nil) {
        const std::string msg = "LinearExec: missing linear PSO " + mi::linear_label(role, w.out_dim, w.in_dim, a16) +
                                " qscheme=" + std::to_string(w.qscheme);
        std::fprintf(stderr, "[tfc] fatal: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
    return s->pso[role];
}

id LinearExec::pso_linear_g1(const Q4MatRef& w) const {
    const bool a16 = w.aligned16();
    const LinSet* s = find_lin(w.out_dim, w.in_dim, a16, w.qscheme);
    if (s == nullptr || s->g1 == nil) {
        throw std::runtime_error("LinearExec: missing tfc_q4d_gemv PSO for N=" + std::to_string(w.out_dim) +
                                 " K=" + std::to_string(w.in_dim) + " qscheme=" + std::to_string(w.qscheme));
    }
    return s->g1;
}

id LinearExec::pso_swiglu(uint32_t N, uint32_t K, int role) const {
    const SwSet* s = find_sw(N, K);
    if (s == nullptr || role < 0 || role >= mi::SW_COUNT || s->pso[role] == nil) {
        throw std::runtime_error("LinearExec: missing SwiGLU PSO " + mi::swiglu_label(role, N, K));
    }
    return s->pso[role];
}

id LinearExec::pso_swiglu_dyn_m3(uint32_t N, uint32_t K, int role, uint32_t sw_qs) const {
    const uint64_t key = (uint64_t(N) << 44u) ^ (uint64_t(K) << 24u) ^ (uint64_t(role & 0xFF) << 16u) ^ uint64_t(sw_qs);
    if (auto it = dyn_sw_m3_.find(key); it != dyn_sw_m3_.end()) return it->second;
    if (tfc_lin_lib_ == nil || dev_ == nil) {
        throw std::runtime_error("LinearExec: tfc_linear library unavailable for dynamic SwiGLU");
    }
    const mi::TfcLinearArgs a = mi::swiglu_tfc_args(role, N, K, sw_qs);
    id p = MetalContext::pipeline_fc_cached(dev_, cache_tag_, tfc_lin_lib_, a.fn, a.u32, a.b,
                                            PipelineHints::immutable_buffers(0x3Fu, true));
    dyn_sw_m3_.emplace(key, p);
    return p;
}

id LinearExec::pso_m4_tiled(bool a16, uint32_t qscheme) const {
    if (!metal4_nax_active_) return nil;
    if (qscheme == 0u) {
        id fast = a16 ? pso_m4_tiled_a16_ : pso_m4_tiled_;
        if (fast != nil) return fast;
    }
    const uint64_t key = (uint64_t(qscheme) << 1u) | (a16 ? 1ull : 0ull);
    if (auto it = m4_dyn_tiled_.find(key); it != m4_dyn_tiled_.end()) return it->second;
    if (m4_lib_ == nil || dev_ == nil) return nil;
    try {
        id p = (qscheme == 0u)
            ? MetalContext::pipeline_fc_cached(dev_, cache_tag_, m4_lib_, "qmm_q4_g64_tiled_f16x_m4",
                                               {}, a16 ? std::vector<std::pair<uint32_t, bool>>{{30u, true}} : std::vector<std::pair<uint32_t, bool>>{},
                                               PipelineHints::q4_weights(true))
            : MetalContext::pipeline_fc_cached(dev_, cache_tag_, m4_lib_, "qmm_dyn_tiled_f16x_m4",
                                               {{mi::fc::FC_QUANT_SCHEME, qscheme}}, {{30u, a16}},
                                               PipelineHints::q4_weights(true));
        if (p != nil) m4_dyn_tiled_.emplace(key, p);
        return p;
    } catch (...) {
        return nil;
    }
}

id LinearExec::pso_m4_swiglu(bool a16, uint32_t qs_g, uint32_t qs_u) const {
    if (!metal4_nax_active_) return nil;
    const uint32_t packed = mi::qscheme::qscheme_pack(qs_g, qs_u);
    if (packed == 0u) {
        id fast = a16 ? pso_m4_sw_a16_ : pso_m4_sw_;
        if (fast != nil) return fast;
    }
    const uint64_t key = (uint64_t(packed) << 1u) | (a16 ? 1ull : 0ull);
    if (auto it = m4_dyn_sw_.find(key); it != m4_dyn_sw_.end()) return it->second;
    if (m4_lib_ == nil || dev_ == nil) return nil;
    try {
        id p = (packed == 0u)
            ? MetalContext::pipeline_fc_cached(dev_, cache_tag_, m4_lib_, "qmm_q4_g64_swiglu_f16x_m4",
                                               {}, a16 ? std::vector<std::pair<uint32_t, bool>>{{30u, true}} : std::vector<std::pair<uint32_t, bool>>{},
                                               PipelineHints::immutable_buffers(0x3Fu, true))
            : MetalContext::pipeline_fc_cached(dev_, cache_tag_, m4_lib_, "qmm_dyn_swiglu_f16x_m4",
                                               {{mi::fc::FC_QUANT_SCHEME, packed}}, {{30u, a16}},
                                               PipelineHints::immutable_buffers(0x3Fu, true));
        if (p != nil) m4_dyn_sw_.emplace(key, p);
        return p;
    } catch (...) {
        return nil;
    }
}

id LinearExec::pso_m4_lmhead(bool a16, uint32_t qscheme) const {
    if (!metal4_nax_active_) return nil;
    if (qscheme == 0u) {
        id fast = a16 ? pso_m4_lmh_a16_ : pso_m4_lmh_;
        if (fast != nil) return fast;
    }
    const uint64_t key = (uint64_t(qscheme) << 1u) | (a16 ? 1ull : 0ull);
    if (auto it = m4_dyn_lmh_.find(key); it != m4_dyn_lmh_.end()) return it->second;
    if (m4_lib_ == nil || dev_ == nil) return nil;
    try {
        id p = (qscheme == 0u)
            ? MetalContext::pipeline_fc_cached(dev_, cache_tag_, m4_lib_, "qmm_q4_g64_tiled_lmhead_max_f16x_m4",
                                               {}, a16 ? std::vector<std::pair<uint32_t, bool>>{{30u, true}} : std::vector<std::pair<uint32_t, bool>>{},
                                               PipelineHints::q4_weights(true))
            : MetalContext::pipeline_fc_cached(dev_, cache_tag_, m4_lib_, "qmm_dyn_tiled_lmhead_max_f16x_m4",
                                               {{mi::fc::FC_QUANT_SCHEME, qscheme}}, {{30u, a16}},
                                               PipelineHints::q4_weights(true));
        if (p != nil) m4_dyn_lmh_.emplace(key, p);
        return p;
    } catch (...) {
        return nil;
    }
}

void LinearExec::encode_partials(id enc_id, const Q4MatRef& w,
                                 id x_buf, size_t x_off,
                                 id buf_sk_part,
                                 uint32_t M, uint32_t sk) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = w.out_dim, K = w.in_dim;
    const QmmSkParamsHost sp{M, N, K, 1u, sk};
    if (w.has_tile288()) {
        const LinSet* s = find_lin_tile(N, K);
        if (s != nullptr) {
            if (M == 1u && sk == 2u && s->t288_gemv1_p != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)s->t288_gemv1_p];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, buf_sk_part});
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            id pso = (sk == 8u) ? s->t288_nb1_p8 : s->t288_nb1_p;
            if (M >= 1u && M <= 8u && pso != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, buf_sk_part});
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
        }
    }
    int role;
    MTLSize grid, tg;
    if (M == 1u) {
        role = mi::LIN1_P;
        grid = MTLSizeMake(ceil_div(N, 8u), 1, sk);
        tg   = MTLSizeMake(32, 4, 1);
    } else if ((M == 2u || M == 3u) && (K & 63u) == 0u && (x_off & 15u) == 0u) {
        role = (M == 2u) ? mi::LIN2_P : mi::LIN3_P;
        grid = MTLSizeMake(ceil_div(N, 16u), 1, sk);
        tg   = MTLSizeMake(128, 1, 1);
    } else {
        role = (sk == 8u) ? mi::LIN8_P8 : mi::LIN8_P;
        grid = MTLSizeMake(ceil_div(N, 32u), 1, sk);
        tg   = MTLSizeMake(256, 1, 1);
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, role)];
    bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, buf_sk_part});
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void LinearExec::encode_linear(id enc_id, const Q4MatRef& w,
                               id x_buf, size_t x_off,
                               id y_buf, size_t y_off,
                               uint32_t M,
                               bool add_res,
                               id buf_sk_part,
                               uint32_t hidden_for_sk) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = w.out_dim, K = w.in_dim;
    const int st = add_res ? 1 : 0; // LINx_ST + 1 == LINx_RES
    const QmmParamsHost p{M, N, K, add_res ? 1u : 0u};

    if (buf_sk_part != nil && hidden_for_sk > 0u &&
        M <= 8u && ((M == 1u && N <= hidden_for_sk) || N == hidden_for_sk) && K >= 6144u) {
        const uint32_t sk = (M == 1u) ? 2u : mi::linear_sk(K);
        encode_partials(enc, w, x_buf, x_off, buf_sk_part, M, sk);
        const QmmSkParamsHost sp{M, N, K, add_res ? 1u : 0u, sk};
        barrier_if_concurrent(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, M == 1u ? mi::LIN_RED1 : mi::LIN_RED)];
        bind_buffers(enc, {buf_sk_part, {y_buf, y_off}});
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(M * N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier_if_concurrent(enc);
        return;
    }

    if (w.has_tile288()) {
        const LinSet* ts = find_lin_tile(N, K);
        if (ts != nullptr) {
            if (M == 1u && ts->t288_gemv1 != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)ts->t288_gemv1];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            if (M <= 8u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)ts->t288_nb1];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            auto tblock = [&](uint32_t m, size_t xo, size_t yo) {
                const QmmParamsHost pb{m, N, K, add_res ? 1u : 0u};
                id pso = nil;
                MTLSize grid;
                if (m <= 8u) {
                    pso  = ts->t288_nb1;
                    grid = MTLSizeMake(N / 32u, 1, 1);
                } else if (m <= 16u || (m >= 25u && m <= 32u)) {
                    pso  = ts->t288_nb2;
                    grid = MTLSizeMake(N / 32u, ceil_div(m, 16u), 1);
                } else {
                    pso  = ts->t288_nb3;
                    grid = MTLSizeMake(N / 16u, ceil_div(m, 24u), 1);
                }
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                bind_buffers(enc, {w.tile, {x_buf, xo}, {y_buf, yo}});
                [enc setBytes:&pb length:sizeof(pb) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u && (ts->t288_tiled != nil || (metal4_nax_active_ && w.w.buffer != nil))) {
                const uint32_t main_m = M & ~63u;
                const QmmParamsHost pm{main_m, N, K, add_res ? 1u : 0u};
                id m4 = (metal4_nax_active_ && w.w.buffer != nil) ? pso_m4_tiled(w.raw_aligned16(), 0u) : nil;
                if (m4 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)m4];
                    bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
                    [enc setBytes:&pm length:sizeof(pm) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), main_m / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)ts->t288_tiled];
                    bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
                    [enc setBytes:&pm length:sizeof(pm) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, main_m / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                tblock(M - main_m,
                       x_off + static_cast<size_t>(main_m) * K * sizeof(uint16_t),
                       y_off + static_cast<size_t>(main_m) * N * sizeof(float));
                return;
            }
            const bool large_w = (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) >= 32ull * 1024ull * 1024ull);
            id m4 = (metal4_nax_active_ && w.w.buffer != nil && M > 48u) ? pso_m4_tiled(w.raw_aligned16(), 0u) : nil;
            if (M <= 48u || (M <= 64u && !large_w && m4 == nil) || (ts->t288_tiled == nil && m4 == nil)) {
                tblock(M, x_off, y_off);
                return;
            }
            if (m4 != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)m4];
                bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ts->t288_tiled];
            bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64u, ceil_div(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }

    if (M == 1u && !add_res && enable_q4d_gemv1_) {
        const LinSet* s = find_lin(N, K, w.aligned16(), w.qscheme);
        if (s != nullptr && s->g1 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)s->g1];
            bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
            [enc dispatchThreadgroups:MTLSizeMake(N / (q4d_g1_r_ * q4d_g1_nsg_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32u * q4d_g1_nsg_, 1, 1)];
            return;
        }
    }

    if (M <= 8u) {
        const LinSet* s = find_lin(N, K, w.aligned16(), w.qscheme);
        int role;
        MTLSize grid, tg;
        if (M == 1u) {
            role = mi::LIN1_ST + st;
            grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
            tg   = MTLSizeMake(32, 4, 1);
        } else if (M == 2u && (K & 63u) == 0u && (x_off & 15u) == 0u && s != nullptr && s->pso[mi::LIN2_ST + st] != nil) {
            role = mi::LIN2_ST + st;
            grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
            tg   = MTLSizeMake(128, 1, 1);
        } else if (M == 3u && (K & 63u) == 0u && (x_off & 15u) == 0u && s != nullptr && s->pso[mi::LIN3_ST + st] != nil) {
            role = mi::LIN3_ST + st;
            grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
            tg   = MTLSizeMake(128, 1, 1);
        } else {
            role = mi::LIN8_ST + st;
            grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
            tg   = MTLSizeMake(256, 1, 1);
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, role)];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        return;
    }

    if (w.qscheme == 0u && N <= 64u && pso_smalln_ != nil) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_smalln_];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 16u), ceil_div(M, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }

    const bool a16 = w.raw_aligned16();
    id m4 = metal4_nax_active_ ? pso_m4_tiled(a16, w.qscheme) : nil;
    id tiled = (m4 != nil) ? m4 : pso_linear(w, mi::LINT_ST + st);

    auto block = [&](uint32_t m, size_t xo, size_t yo) {
        const QmmParamsHost pb{m, N, K, add_res ? 1u : 0u};
        int role;
        MTLSize grid;
        if (m <= 8u) {
            role = mi::LIN8_ST + st;
            grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
        } else if (m <= 16u || (m >= 25u && m <= 32u)) {
            role = mi::LIN16_ST + st;
            grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(m, 16u), 1);
        } else {
            role = mi::LIN24_ST + st;
            grid = MTLSizeMake(ceil_div(N, 16u), ceil_div(m, 24u), 1);
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, role)];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, xo}, {y_buf, yo}});
        [enc setBytes:&pb length:sizeof(pb) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {
        const uint32_t main_m = M & ~63u;
        const QmmParamsHost pm{main_m, N, K, add_res ? 1u : 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)tiled];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&pm length:sizeof(pm) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), main_m / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        block(M - main_m,
              x_off + static_cast<size_t>(main_m) * K * sizeof(uint16_t),
              y_off + static_cast<size_t>(main_m) * N * sizeof(float));
        return;
    }

    const bool large_w = (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) >= 32ull * 1024ull * 1024ull);
    if (M <= 48u || (M <= 64u && !large_w && m4 == nil)) {
        block(M, x_off, y_off);
        return;
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)tiled];
    bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void LinearExec::encode_swiglu(id enc_id, const Q4MatRef& g, const Q4MatRef& u,
                               id x_buf, size_t x_off,
                               id y_buf,
                               uint32_t M, bool rows8) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const SwSet* set = find_sw(g.out_dim, g.in_dim);
    if (set == nullptr) {
        throw std::runtime_error("LinearExec: no SwiGLU kernels for N=" + std::to_string(g.out_dim) +
                                 " K=" + std::to_string(g.in_dim));
    }
    const uint32_t N = g.out_dim;
    const uint32_t sw_qs = mi::qscheme::qscheme_pack(g.qscheme, u.qscheme);
    const bool use_m4_over_t576 = (M > 48u && metal4_nax_active_ && g.w.buffer != nil && u.w.buffer != nil);
    if (sw_qs == 0u && g.has_tile576() && set->t576_nb1 != nil && !use_m4_over_t576) {
        const QmmParamsHost qp{M, N, g.in_dim, 0u};
        if (M == 1u && set->t576_gemv1 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)set->t576_gemv1];
            bind_buffers(enc, {g.tile, {x_buf, x_off}, y_buf});
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        id pso = nil;
        MTLSize grid, tg = MTLSizeMake(256, 1, 1);
        if (M <= 8u) {
            pso  = set->t576_nb1;
            grid = MTLSizeMake(N / 32u, 1, 1);
        } else if (M <= 16u || (M >= 25u && M <= 32u)) {
            pso  = set->t576_nb2;
            grid = MTLSizeMake(N / 16u, ceil_div(M, 16u), 1);
        } else if (M <= 48u || set->t576_tiled == nil) {
            pso  = set->t576_nb3;
            grid = MTLSizeMake(N / 8u, ceil_div(M, 24u), 1);
        } else {
            pso  = set->t576_tiled;
            grid = MTLSizeMake(N / 32u, ceil_div(M, 64u), 1);
            tg   = MTLSizeMake(128, 1, 1);
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {g.tile, {x_buf, x_off}, y_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        return;
    }
    const bool a16 = g.raw_aligned16() && u.raw_aligned16();
    int role;
    MTLSize grid, tg;
    if (M == 1u) {
        role = mi::SW1;
        grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
        tg   = MTLSizeMake(32, 4, 1);
    } else if (M <= 3u && !rows8) {
        role = mi::SW1 + static_cast<int>(M) - 1;
        grid = MTLSizeMake(ceil_div(N, 4u), 1, 1);
        tg   = MTLSizeMake(128, 1, 1);
    } else if (M == 4u && !rows8) {
        role = mi::SW4;
        grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
        tg   = MTLSizeMake(128, 1, 1);
    } else if (M <= 8u) {
        role = a16 ? mi::SW8_A16 : mi::SW8_U;
        grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
        tg   = MTLSizeMake(256, 1, 1);
    } else if (M <= 16u || (M >= 25u && M <= 32u)) {
        role = a16 ? mi::SW16_A16 : mi::SW16_U;
        grid = MTLSizeMake(ceil_div(N, 8u), ceil_div(M, 16u), 1);
        tg   = MTLSizeMake(256, 1, 1);
    } else if (M <= 48u) {
        role = a16 ? mi::SW24_A16 : mi::SW24_U;
        grid = MTLSizeMake(ceil_div(N, 8u), ceil_div(M, 24u), 1);
        tg   = MTLSizeMake(256, 1, 1);
    } else {
        role = a16 ? mi::SWT_A16 : mi::SWT_U;
        grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 64u), 1);
        tg   = MTLSizeMake(128, 1, 1);
    }
    id pso = nil;
    if ((role == mi::SWT_A16 || role == mi::SWT_U) && metal4_nax_active_) {
        pso = pso_m4_swiglu(a16, g.qscheme, u.qscheme);
    }
    if (pso == nil) {
        pso = (sw_qs == 0u) ? set->pso[role] : pso_swiglu_dyn_m3(N, g.in_dim, role, sw_qs);
    }
    const QmmParamsHost qp{M, N, g.in_dim, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, {x_buf, x_off}, y_buf});
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

} // namespace mi::blocks
