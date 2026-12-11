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
    lins_.clear();
    sws_.clear();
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
    for (const auto& ls : lin_shapes) {
        if (ls.qscheme != 0u) continue;
        if (ls.a16) need_m4_lin_a16 = true;
        else        need_m4_lin_base = true;
    }
    const bool need_m4_sw = !sw_shapes.empty();

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)dev_id;
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (lib == nil) {
            throw std::runtime_error("LinearExec: embedded tfc_linear_m30.metallib unavailable");
        }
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

        if (cfg.enable_metal4_nax && opt_ctx != nullptr && probe_metal4_nax(*opt_ctx)) {
            MetalContext& ctx = *opt_ctx;
            auto pso_m4_a16 = [&](const std::string& fn, bool is_swiglu = false) -> id {
                PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, true)
                                            : PipelineHints::q4_weights(true);
                return ctx.pipeline_u32_constants("m4_matmul", fn, fn + "_a16", {}, {{30u, true}}, h);
            };
            try {
                id m4_t_base   = need_m4_lin_base       ? ctx.pipeline("m4_matmul", "qmm_q4_g64_tiled_f16x_m4") : nil;
                id m4_t_a16    = need_m4_lin_a16        ? pso_m4_a16("qmm_q4_g64_tiled_f16x_m4") : nil;
                id m4_sw_base  = need_m4_sw             ? ctx.pipeline("m4_matmul", "qmm_q4_g64_swiglu_f16x_m4") : nil;
                id m4_sw_a16   = need_m4_sw             ? pso_m4_a16("qmm_q4_g64_swiglu_f16x_m4", true) : nil;
                id m4_lmh_base = cfg.want_m4_lmhead_base ? ctx.pipeline("m4_matmul", "qmm_q4_g64_tiled_lmhead_max_f16x_m4") : nil;
                id m4_lmh_a16  = cfg.want_m4_lmhead_a16  ? pso_m4_a16("qmm_q4_g64_tiled_lmhead_max_f16x_m4") : nil;
                const bool ok =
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
                    pso_m4_lmh_       = m4_lmh_base;
                    pso_m4_lmh_a16_   = m4_lmh_a16;
                    metal4_nax_active_ = true;
                } else {
                    std::fprintf(stderr, "[metal4] Failed to resolve m4_matmul PSO(s); falling back to Metal 3.0\n");
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[metal4] m4_matmul PSO init failed (%s); falling back to Metal 3.0\n", e.what());
            } catch (...) {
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
            if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u && ts->t288_tiled != nil) {
                const uint32_t main_m = M & ~63u;
                const QmmParamsHost pm{main_m, N, K, add_res ? 1u : 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)ts->t288_tiled];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
                [enc setBytes:&pm length:sizeof(pm) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, main_m / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                tblock(M - main_m,
                       x_off + static_cast<size_t>(main_m) * K * sizeof(uint16_t),
                       y_off + static_cast<size_t>(main_m) * N * sizeof(float));
                return;
            }
            const bool large_w = (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) >= 32ull * 1024ull * 1024ull);
            if (M <= 48u || (M <= 64u && !large_w) || ts->t288_tiled == nil) {
                tblock(M, x_off, y_off);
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

    const bool a16 = w.aligned16();
    id m4 = (w.qscheme == 0u && metal4_nax_active_) ? (a16 ? pso_m4_tiled_a16_ : pso_m4_tiled_) : nil;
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
    if (M <= 48u || (M <= 64u && !large_w)) {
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
    if (g.has_tile576() && set->t576_nb1 != nil) {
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
    const bool a16 = Q4MatRef::pair_aligned16(g, u);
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
    id pso = set->pso[role];
    if ((role == mi::SWT_A16 || role == mi::SWT_U) && metal4_nax_active_) {
        id m4 = a16 ? pso_m4_sw_a16_ : pso_m4_sw_;
        if (m4 != nil) pso = m4;
    }
    const QmmParamsHost qp{M, N, g.in_dim, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, {x_buf, x_off}, y_buf});
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

} // namespace mi::blocks
