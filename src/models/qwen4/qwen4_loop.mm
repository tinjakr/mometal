// Qwen4 recurrent-depth loop adapter runtime (see qwen4_loop.hpp and shaders/tfc/tfc_loop.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_loop.hpp"
#include "qwen4_parts.hpp"
#include "mometal_fc.h"
#include "json.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <unordered_map>

namespace q4m {

namespace {

constexpr uint32_t kLoopChunkRows = 512u;
constexpr uint32_t kLoopMaxSlots  = 3u;

struct LoopPrepParamsHost { uint32_t M; float eps; uint32_t mode; uint32_t pad; };
struct LoopGemmParamsHost { uint32_t M; uint32_t K; uint32_t N; uint32_t split_k; uint32_t out_bf16; uint32_t pad; };
struct LoopProjARedParamsHost { uint32_t M; uint32_t R; uint32_t split_k; uint32_t pad; };
struct LoopEntryMixRedParamsHost {
    uint32_t M; uint32_t R; uint32_t sk_ns; uint32_t sk_na; uint32_t n_mix; uint32_t z_mix_stride; uint32_t m0_dst; uint32_t pad;
};
struct LoopApplyParamsHost { uint32_t M; float eps; uint32_t delta_rms_match; uint32_t pad; };
struct LoopCdParamsHost { uint32_t M; float omega; float eps; uint32_t flags; };

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

enum LoopRole : int {
    LOOP_ENTRY_PREP = 0,
    LOOP_MIXER_PREP,
    LOOP_GEMM_M8,
    LOOP_GEMM_T64,
    LOOP_PROJ_A_REDUCE,
    LOOP_ENTRY_MIX_REDUCE,
    LOOP_ENTRY_APPLY,
    LOOP_MIXER_APPLY,
    LOOP_CD,
    LOOP_COUNT
};

id<MTLComputePipelineState> loop_tfc_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts, uint32_t imm_mask) {
    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_loop", lib, name, u32_consts, {},
        mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
}

inline void loop_barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

inline uint32_t ceil_div_u(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

bool is_loop_bundle(const std::filesystem::path& dir) {
    std::error_code ec;
    return std::filesystem::is_directory(dir, ec) && !ec &&
           std::filesystem::is_regular_file(dir / "loop_adapter_mlx.json", ec) && !ec &&
           std::filesystem::is_regular_file(dir / "loop_adapter_mlx.safetensors", ec) && !ec;
}

// Holds either a zero-copy TensorView slice or an owned Metal buffer (e.g., when folding tanh or mixer norms on load).
struct BufSlice {
    id buf = nil;
    size_t off = 0;
    bool owned = false;
};

BufSlice slice_from_tv(const mi::TensorView& tv) { return BufSlice{tv.buffer, tv.offset, false}; }

BufSlice make_f32_gate(id<MTLDevice> dev, const mi::SafetensorsStore& st, const std::string& base_key,
                       const std::string& tanh_key, bool apply_tanh, bool plus_one_shift, size_t expected_elems) {
    if (!tanh_key.empty() && st.has(tanh_key)) {
        const mi::TensorView tv = st.get(tanh_key);
        if (tv.dtype != mi::DType::F32 || static_cast<size_t>(tv.numel()) != expected_elems)
            throw std::runtime_error("qwen4 loop: unexpected dtype/shape for " + tanh_key);
        return slice_from_tv(tv);
    }
    const mi::TensorView tv = st.get(base_key);
    if (tv.dtype != mi::DType::F32 || static_cast<size_t>(tv.numel()) != expected_elems)
        throw std::runtime_error("qwen4 loop: unexpected dtype/shape for " + base_key);
    if (!apply_tanh) return slice_from_tv(tv);
    id<MTLBuffer> b = [dev newBufferWithLength:expected_elems * sizeof(float) options:MTLResourceStorageModeShared];
    if (b == nil) throw std::runtime_error("qwen4 loop: failed to allocate gate buffer for " + base_key);
    const float* src = reinterpret_cast<const float*>(tv.host_ptr);
    float* dst = static_cast<float*>([b contents]);
    if (plus_one_shift) {
        for (size_t i = 0; i < expected_elems; ++i) dst[i] = 1.0f + std::tanh(src[i] - 1.0f);
    } else {
        for (size_t i = 0; i < expected_elems; ++i) dst[i] = std::tanh(src[i]);
    }
    return BufSlice{b, 0, true};
}

}  // namespace

struct LoopAdapter::Impl {
    LoopConfig cfg;
    bool on = false;
    mi::SafetensorsStore store;
    std::vector<id> owned_bufs;

    // WorkspaceEntry weights: entry_a_t [2*S, R] split zero-copy into entry_a_s [S, R] + entry_a_a [S, R]
    BufSlice entry_a_s, entry_a_a, entry_b_t, entry_norm_a, entry_norm_s;
    struct EntryPass { BufSlice gs_tanh, gm_eff; };
    std::vector<EntryPass> entry_passes;   // indexed by pass_idx - 1

    // CrossPassMixer weights (per layer_idx in cfg.mixer_layers)
    struct MixerPass { BufSlice one_plus_dk_eff, gamma_eff; };
    struct MixerSlot {
        int layer_idx = -1;
        uint32_t rank = 0;
        BufSlice mix_a_t, mix_b_t, norm_w;
        std::vector<MixerPass> passes;     // indexed by pass_idx - 1
    };
    std::vector<MixerSlot> mixers;
    std::unordered_map<int, size_t> mixer_by_layer;

    // Fused [entry_a_s, diag((1+w_mix_0)/(1+w_ns))@mix_a_0, ...] [S, (1 + N_mix) * R] BF16 for single-GEMM 4-mixer precompute.
    bool can_fuse_mixers = false;
    uint32_t max_z_rows = 0;
    BufSlice entry_and_mix_a_t;

    // Pipelines & scratch buffers
    id<MTLComputePipelineState> pso[LOOP_COUNT] = {};
    id<MTLBuffer> buf_cat = nil;     // [kLoopChunkRows, S] ns_bf16 + [kLoopChunkRows, S] na_bf16; aliases delta F32 [kLoopChunkRows, S]
    size_t na_byte_off = 0;          // kLoopChunkRows * S * 2
    id<MTLBuffer> buf_z = nil;       // [kLoopChunkRows, max_rank] bf16
    id<MTLBuffer> buf_z_mix = nil;   // [kLoopMaxSlots, N_mix, max_z_rows, R] bf16
    id<MTLBuffer> buf_part = nil;    // FP32 partials for ns / standalone proj_a
    id<MTLBuffer> buf_part_na = nil; // FP32 partials for na @ entry_a_a (runs concurrently with ns @ entry_and_mix_a_t)
    id<MTLBuffer> buf_stats = nil;   // [kLoopChunkRows, HC] float4

    static uint32_t pick_split_k(uint32_t M, uint32_t K, uint32_t N, size_t part_cap_floats) {
        uint32_t sk = 1u;
        if (M <= 8u) {
            sk = (N >= 512u) ? 16u : 32u;
        } else if (M <= 64u) {
            sk = (N >= 512u) ? 8u : 16u;
        } else {
            sk = (N >= 512u) ? 4u : 8u;
        }
        const uint32_t max_by_k = std::max(1u, K / 128u);
        const uint32_t max_by_buf = static_cast<uint32_t>(std::max<size_t>(1u, part_cap_floats / (size_t(M) * N)));
        return std::max(1u, std::min({sk, max_by_k, max_by_buf}));
    }

    void encode_gemm(id<MTLComputeCommandEncoder> enc, id x_buf, size_t x_off, const BufSlice& w_t,
                     id y_buf, size_t y_off, id part_buf, uint32_t M, uint32_t K, uint32_t N,
                     uint32_t split_k, bool out_bf16) const {
        const LoopGemmParamsHost p{M, K, N, split_k, out_bf16 ? 1u : 0u, 0u};
        const bool m8 = (M <= 8u);
        [enc setComputePipelineState:pso[m8 ? LOOP_GEMM_M8 : LOOP_GEMM_T64]];
        bind_buffers(enc, {{x_buf, x_off}, {w_t.buf, w_t.off}, {y_buf, y_off}, part_buf});
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        const MTLSize grid = m8
            ? MTLSizeMake(ceil_div_u(N, 32u), 1u, split_k)
            : MTLSizeMake(ceil_div_u(N, 64u), ceil_div_u(M, 64u), split_k);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_proj_a_single(id<MTLComputeCommandEncoder> enc, id x_buf, size_t x_off, const BufSlice& a_t,
                              uint32_t M, uint32_t K, uint32_t R) const {
        const size_t cap = [(id<MTLBuffer>)buf_part length] / sizeof(float);
        const uint32_t sk = pick_split_k(M, K, R, cap);
        encode_gemm(enc, x_buf, x_off, a_t, buf_z, 0, buf_part, M, K, R, sk, /*out_bf16=*/true);
        loop_barrier(enc);
        if (sk > 1u) {
            const LoopProjARedParamsHost rp{M, R, sk, 0u};
            [enc setComputePipelineState:pso[LOOP_PROJ_A_REDUCE]];
            bind_buffers(enc, {buf_part, buf_z});
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u(R, 128u), M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            loop_barrier(enc);
        }
    }

    void encode_proj_b(id<MTLComputeCommandEncoder> enc, id z_buf, size_t z_off, const BufSlice& b_t,
                       uint32_t M, uint32_t R, uint32_t S) const {
        encode_gemm(enc, z_buf, z_off, b_t, buf_cat, 0, buf_part, M, R, S, /*split_k=*/1u, /*out_bf16=*/false);
        loop_barrier(enc);
    }
};

LoopAdapter::LoopAdapter() : impl_(std::make_unique<Impl>()) {}
LoopAdapter::~LoopAdapter() = default;

std::string LoopAdapter::resolve_bundle_dir(const std::string& dir, int desired_depth) {
    namespace fs = std::filesystem;
    if (dir.empty()) return "";
    std::string cleaned = dir;
    while (cleaned.size() > 1 && cleaned.back() == '/') cleaned.pop_back();
    const fs::path root(cleaned);
    if (is_loop_bundle(root)) return root.string();

    std::vector<fs::path> cands;
    if (desired_depth == 2) {
        cands.push_back(root / "mlx" / "default_t2");
        cands.push_back(root / "sushi" / "default_t2");
    } else if (desired_depth >= 3) {
        cands.push_back(root / "mlx" / ("default_t" + std::to_string(desired_depth)));
        cands.push_back(root / "sushi" / ("default_t" + std::to_string(desired_depth)));
    }
    cands.push_back(root / "mlx" / "default_t3");
    cands.push_back(root / "mlx" / "default_t2");
    cands.push_back(root / "sushi" / "default_t3");
    cands.push_back(root / "sushi" / "default_t2");
    cands.push_back(root / "loop");
    for (const fs::path& p : cands) {
        if (is_loop_bundle(p)) return p.string();
    }
    return "";
}

std::string LoopAdapter::find_loop(const std::string& model_dir, int desired_depth) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    if (!m.empty()) {
        if (std::string r = resolve_bundle_dir(m + "/loop", desired_depth); !r.empty()) return r;
        if (std::string r = resolve_bundle_dir(m + "-loop", desired_depth); !r.empty()) return r;
    }
    if (auto home = mi::options::get_string(mi::options::OptionId::Home)) {
        const fs::path h(*home);
        for (const fs::path& p : {h / "models" / "Looped-Qwen4-35B-A3B",
                                  h / "models" / "Qwen4-35B-A3B-Loop"}) {
            if (std::string r = resolve_bundle_dir(p.string(), desired_depth); !r.empty()) return r;
        }
        const fs::path snap_root = h / ".cache" / "huggingface" / "hub" / "models--sliderforthewin--Looped-Qwen4-35B-A3B" / "snapshots";
        if (fs::is_directory(snap_root, ec) && !ec) {
            std::vector<std::pair<fs::file_time_type, fs::path>> snaps;
            for (const auto& e : fs::directory_iterator(snap_root, ec)) {
                if (ec) break;
                if (fs::is_directory(e.path(), ec) && !ec) {
                    std::error_code tec;
                    auto t = fs::last_write_time(e.path(), tec);
                    snaps.push_back({tec ? fs::file_time_type::min() : t, e.path()});
                }
            }
            std::sort(snaps.begin(), snaps.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& s : snaps) {
                if (std::string r = resolve_bundle_dir(s.second.string(), desired_depth); !r.empty()) return r;
            }
        }
    }
    return "";
}

bool LoopAdapter::init(id dev_id, const LoopOptions& opt, const Dims& dims, int num_layers, const std::string& model_dir) {
    Impl& I = *impl_;
    I.on = false;
    if (opt.dir.empty() || opt.dir == "off" || opt.dir == "none" || opt.depth == 1) return false;

    const std::string bundle = (opt.dir == "auto")
        ? find_loop(model_dir, opt.depth)
        : resolve_bundle_dir(opt.dir, opt.depth);
    if (bundle.empty()) {
        if (opt.dir == "auto") {
            std::fprintf(stderr, "[qwen4] Warning: --loop auto found no Qwen4 loop adapter; running stock T=1\n");
            return false;
        }
        throw std::runtime_error("qwen4 loop: no loop_adapter_mlx.{json,safetensors} found in " + opt.dir);
    }

    const mi::Json meta = mi::parse_json(mi::read_file_to_string(bundle + "/loop_adapter_mlx.json"));
    if (!meta.is_object()) throw std::runtime_error("qwen4 loop: invalid loop_adapter_mlx.json in " + bundle);

    LoopConfig& c = I.cfg;
    c.bundle_dir = bundle;
    c.bundle_num_passes = static_cast<int>(meta.contains("num_passes") ? meta["num_passes"].as_int(1) : 1);
    c.core_start = static_cast<int>(meta.contains("core_start") ? meta["core_start"].as_int(12) : 12);
    c.core_end = static_cast<int>(meta.contains("core_end") ? meta["core_end"].as_int(28) : 28);
    c.hc_count = static_cast<uint32_t>(meta.contains("hc_count") ? meta["hc_count"].as_int(4) : 4);
    c.hidden_size = static_cast<uint32_t>(meta.contains("hidden_size") ? meta["hidden_size"].as_int(2048) : 2048);
    auto get_str = [&](const char* k, const char* def) -> std::string {
        return (meta.contains(k) && meta[k].is_string()) ? meta[k].as_string() : std::string(def);
    };
    c.mixer_source = get_str("mixer_source", "core_exit");
    c.s_hat_mode = get_str("s_hat_mode", "rms_match");
    c.delta_rms_match = meta.contains("delta_rms_match") ? meta["delta_rms_match"].as_bool(false) : false;
    c.sushi_compat = meta.contains("sushi_compat") ? meta["sushi_compat"].as_bool(false) : false;
    c.loop_cd_omega = meta.contains("loop_cd_omega") ? static_cast<float>(meta["loop_cd_omega"].as_double(0.0)) : 0.0f;
    c.loop_cd_ref = get_str("loop_cd_ref", "first");
    c.loop_cd_rms_mode = get_str("loop_cd_rms_mode", "per_stream");
    c.loop_cd_rms_match = meta.contains("loop_cd_rms_match") ? meta["loop_cd_rms_match"].as_bool(true) : true;
    c.eps = dims.eps;

    if (opt.depth > 0) c.num_passes = std::min(opt.depth, c.bundle_num_passes);
    else               c.num_passes = c.bundle_num_passes;
    if (c.num_passes <= 1) return false;

    if (!std::isnan(opt.cd_omega)) c.loop_cd_omega = opt.cd_omega;
    if (!opt.cd_ref.empty()) c.loop_cd_ref = opt.cd_ref;

    if (c.hc_count != dims.HC || c.hidden_size != dims.D)
        throw std::runtime_error("qwen4 loop: adapter (hc_count, hidden_size) does not match target Qwen4 model");
    if (c.core_start <= 0 || c.core_start >= c.core_end || c.core_end > num_layers)
        throw std::runtime_error("qwen4 loop: core_start..core_end out of range for model layers");
    if (c.mixer_source != "core_exit")
        throw std::runtime_error("qwen4 loop: unsupported mixer_source '" + c.mixer_source + "' (expected 'core_exit')");
    if (c.s_hat_mode != "rms_match" && c.s_hat_mode != "mul_ref_rms")
        throw std::runtime_error("qwen4 loop: unsupported s_hat_mode '" + c.s_hat_mode + "'");
    if (c.loop_cd_ref != "first" && c.loop_cd_ref != "prev")
        throw std::runtime_error("qwen4 loop: unsupported loop_cd_ref '" + c.loop_cd_ref + "'");
    if (c.loop_cd_rms_mode != "per_stream" && c.loop_cd_rms_mode != "global")
        throw std::runtime_error("qwen4 loop: unsupported loop_cd_rms_mode '" + c.loop_cd_rms_mode + "'");

    c.mixer_layers.clear();
    if (meta.contains("mixer_layers") && meta["mixer_layers"].is_array()) {
        for (const auto& v : meta["mixer_layers"].as_array()) {
            const int lid = static_cast<int>(v.as_int(-1));
            if (lid < c.core_start || lid >= c.core_end)
                throw std::runtime_error("qwen4 loop: mixer layer " + std::to_string(lid) + " outside core");
            c.mixer_layers.push_back(lid);
        }
    }

    id<MTLDevice> dev = (id<MTLDevice>)dev_id;
    I.store.load_file(dev, bundle + "/loop_adapter_mlx.safetensors", /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);

    // Reject non-zero layer LoRA bundles cleanly (pure-recurrence adapters have 0 LoRA pairs).
    if (meta.contains("coda_lora_layers") && meta["coda_lora_layers"].as_int(0) > 0)
        throw std::runtime_error("qwen4 loop: coda LoRA layers are not supported (expected pure-recurrence adapter)");
    for (int lid = c.core_start; lid < c.core_end; ++lid) {
        const std::string pfx = "pass.1.layers." + std::to_string(lid) + ".";
        if (I.store.has(pfx + "self_attn.o_proj.a_t") || I.store.has(pfx + "linear_attn.out_proj.a_t") ||
            I.store.has(pfx + "mlp.shared_expert.down_proj.a_t"))
            throw std::runtime_error("qwen4 loop: core layer LoRA tensors are not supported (expected pure-recurrence adapter)");
    }

    const size_t S = size_t(c.hc_count) * c.hidden_size;
    auto reg_owned = [&](const BufSlice& s) -> BufSlice {
        if (s.owned && s.buf != nil) I.owned_bufs.push_back(s.buf);
        return s;
    };

    // WorkspaceEntry weights (entry_a_t [2*S, R] split zero-copy into [S, R] for ns and [S, R] for na)
    const mi::TensorView ea = I.store.get("workspace_entry.entry_a_t");
    const mi::TensorView eb = I.store.get("workspace_entry.entry_b_t");
    const mi::TensorView na = I.store.get("workspace_entry.norm_a.weight");
    const mi::TensorView ns = I.store.get("workspace_entry.norm_s.weight");
    if (ea.dtype != mi::DType::BF16 || eb.dtype != mi::DType::BF16 || na.dtype != mi::DType::F32 || ns.dtype != mi::DType::F32)
        throw std::runtime_error("qwen4 loop: workspace_entry tensor dtype mismatch");
    if (ea.shape.size() != 2 || eb.shape.size() != 2 || static_cast<size_t>(ea.shape[0]) != 2u * S ||
        ea.shape[1] != eb.shape[0] || static_cast<size_t>(eb.shape[1]) != S ||
        static_cast<size_t>(na.numel()) != S || static_cast<size_t>(ns.numel()) != S)
        throw std::runtime_error("qwen4 loop: workspace_entry tensor shape mismatch");
    c.entry_rank = static_cast<uint32_t>(ea.shape[1]);
    I.entry_a_s = BufSlice{ea.buffer, ea.offset, false};
    I.entry_a_a = BufSlice{ea.buffer, ea.offset + S * size_t(c.entry_rank) * sizeof(uint16_t), false};
    I.entry_b_t = slice_from_tv(eb);
    I.entry_norm_a = slice_from_tv(na);
    I.entry_norm_s = slice_from_tv(ns);

    const bool fold_tanh = c.delta_rms_match && !c.sushi_compat;
    I.entry_passes.clear();
    for (int p = 1; p < c.num_passes; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
        const mi::TensorView gs = I.store.get(pfx + "gs_tanh");
        if (gs.dtype != mi::DType::F32 || static_cast<size_t>(gs.numel()) != S)
            throw std::runtime_error("qwen4 loop: unexpected gs_tanh for pass " + std::to_string(p));
        Impl::EntryPass ep;
        ep.gs_tanh = slice_from_tv(gs);
        ep.gm_eff = reg_owned(make_f32_gate(dev, I.store, pfx + "gm", c.delta_rms_match ? (pfx + "gm_tanh") : "",
                                            fold_tanh, /*plus_one_shift=*/false, S));
        I.entry_passes.push_back(ep);
    }

    // CrossPassMixer weights
    uint32_t max_rank = c.entry_rank;
    I.mixers.clear();
    I.mixer_by_layer.clear();
    std::vector<mi::TensorView> mix_a_tvs, mix_n_tvs;
    for (int lid : c.mixer_layers) {
        const std::string mpfx = "mixer." + std::to_string(lid) + ".";
        const mi::TensorView ma = I.store.get(mpfx + "mix_a_t");
        const mi::TensorView mb = I.store.get(mpfx + "mix_b_t");
        const mi::TensorView mn = I.store.get(mpfx + "norm.weight");
        if (ma.dtype != mi::DType::BF16 || mb.dtype != mi::DType::BF16 || mn.dtype != mi::DType::F32)
            throw std::runtime_error("qwen4 loop: mixer tensor dtype mismatch at layer " + std::to_string(lid));
        if (ma.shape.size() != 2 || mb.shape.size() != 2 || static_cast<size_t>(ma.shape[0]) != S ||
            ma.shape[1] != mb.shape[0] || static_cast<size_t>(mb.shape[1]) != S || static_cast<size_t>(mn.numel()) != S)
            throw std::runtime_error("qwen4 loop: mixer tensor shape mismatch at layer " + std::to_string(lid));
        Impl::MixerSlot slot;
        slot.layer_idx = lid;
        slot.rank = static_cast<uint32_t>(ma.shape[1]);
        max_rank = std::max(max_rank, slot.rank);
        c.mixer_rank = slot.rank;
        slot.mix_a_t = slice_from_tv(ma);
        slot.mix_b_t = slice_from_tv(mb);
        slot.norm_w = slice_from_tv(mn);
        for (int p = 1; p < c.num_passes; ++p) {
            const std::string ppfx = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
            Impl::MixerPass mp;
            mp.one_plus_dk_eff = reg_owned(make_f32_gate(dev, I.store, ppfx + "one_plus_dkappa",
                                                         c.delta_rms_match ? (ppfx + "one_plus_dkappa_tanh") : "",
                                                         fold_tanh, /*plus_one_shift=*/true, S));
            mp.gamma_eff = reg_owned(make_f32_gate(dev, I.store, ppfx + "gamma",
                                                   c.delta_rms_match ? (ppfx + "gamma_tanh") : "",
                                                   fold_tanh, /*plus_one_shift=*/false, S));
            slot.passes.push_back(mp);
        }
        I.mixer_by_layer[lid] = I.mixers.size();
        I.mixers.push_back(std::move(slot));
        mix_a_tvs.push_back(ma);
        mix_n_tvs.push_back(mn);
    }

    // Load-time 5-way fusion: pack [entry_a_s, diag((1 + w_mix_j)/(1 + w_ns)) @ mix_a_j] into [S, (1 + N_mix) * R] BF16.
    // Eliminates all per-mixer mixer_prep and proj_a passes across the looped core when precompute_mixers is enabled.
    I.can_fuse_mixers = false;
    if (I.mixers.size() >= 2u && ea.host_ptr != nullptr && ns.host_ptr != nullptr) {
        bool ok = true;
        for (const auto& ms : I.mixers)
            if (ms.rank != c.entry_rank) ok = false;
        const float* w_ns_ptr = reinterpret_cast<const float*>(ns.host_ptr);
        for (size_t k = 0; ok && k < S; ++k)
            if (std::fabs(1.0f + w_ns_ptr[k]) < 0.25f) ok = false;
        for (size_t j = 0; ok && j < I.mixers.size(); ++j)
            if (mix_a_tvs[j].host_ptr == nullptr || mix_n_tvs[j].host_ptr == nullptr) ok = false;
        if (ok) {
            const uint32_t R = c.entry_rank;
            const uint32_t n_mix = static_cast<uint32_t>(I.mixers.size());
            const uint32_t N_all = (1u + n_mix) * R;
            const size_t bytes = S * size_t(N_all) * sizeof(uint16_t);
            id<MTLBuffer> fused = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (fused == nil) throw std::runtime_error("qwen4 loop: failed to allocate fused entry+mixer A buffer");
            uint16_t* dst = static_cast<uint16_t*>([fused contents]);
            const uint16_t* eas = reinterpret_cast<const uint16_t*>(ea.host_ptr);
            std::vector<const uint16_t*> ma_ptrs(n_mix);
            std::vector<const float*> mn_ptrs(n_mix);
            for (uint32_t j = 0; j < n_mix; ++j) {
                ma_ptrs[j] = reinterpret_cast<const uint16_t*>(mix_a_tvs[j].host_ptr);
                mn_ptrs[j] = reinterpret_cast<const float*>(mix_n_tvs[j].host_ptr);
            }
            for (size_t k = 0; k < S; ++k) {
                const float inv_ns = 1.0f / (1.0f + w_ns_ptr[k]);
                uint16_t* drow = dst + k * N_all;
                std::memcpy(drow, eas + k * R, size_t(R) * sizeof(uint16_t));
                for (uint32_t j = 0; j < n_mix; ++j) {
                    const float ratio = (1.0f + mn_ptrs[j][k]) * inv_ns;
                    const uint16_t* srow = ma_ptrs[j] + k * R;
                    uint16_t* mrow = drow + size_t(1u + j) * R;
                    for (uint32_t r = 0; r < R; ++r) mrow[r] = f32_to_bf16(bf16_to_f32(srow[r]) * ratio);
                }
            }
            I.entry_and_mix_a_t = reg_owned(BufSlice{fused, 0, true});
            I.can_fuse_mixers = true;
        }
    }

    // Specialize offline embedded TFC Metal kernels (Metal 3.1 native BF16 MMA on Apple9+, Metal 3.0 FP16 fallback).
    if (c.hidden_size == 0u || (c.hidden_size % 256u) != 0u || c.hidden_size > 8192u)
        throw std::runtime_error("qwen4 loop: hidden_size must be a positive multiple of 256 (<= 8192)");
    if (c.hc_count == 0u)
        throw std::runtime_error("qwen4 loop: hc_count must be positive");
    @autoreleasepool {
        const bool apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
        const char* lib_name = apple9 ? "tfc_loop_m31.metallib" : "tfc_loop_m30.metallib";
        id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, lib_name);
        if (lib == nil && apple9) lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_loop_m30.metallib");
        if (lib == nil) throw std::runtime_error("qwen4 loop: embedded tfc_loop metallib unavailable");
        const uint32_t e4 = ((c.hidden_size / 4u) + 255u) / 256u;
        const uint32_t e_cap = (e4 <= 2u) ? 2u : ((e4 <= 4u) ? 4u : 8u);
        const std::string esfx = "_e" + std::to_string(e_cap);
        const std::vector<std::pair<uint32_t, uint32_t>> fcs = {
            {mi::fc::FC_DIM_D, c.hidden_size}, {mi::fc::FC_HC_BRANCHES, c.hc_count}};
        // Only read-only adapter weights are immutable; scratch/activation buffers are written within the same encoder.
        I.pso[LOOP_ENTRY_PREP]       = loop_tfc_pipeline(dev, lib, "tfc_loop_entry_prep" + esfx, fcs, 0xCu);
        I.pso[LOOP_MIXER_PREP]       = loop_tfc_pipeline(dev, lib, "tfc_loop_mixer_prep" + esfx, fcs, 0x2u);
        I.pso[LOOP_GEMM_M8]          = loop_tfc_pipeline(dev, lib, "tfc_loop_gemm_m8", {}, 0x2u);
        I.pso[LOOP_GEMM_T64]         = loop_tfc_pipeline(dev, lib, "tfc_loop_gemm_t64", {}, 0x2u);
        I.pso[LOOP_PROJ_A_REDUCE]    = loop_tfc_pipeline(dev, lib, "tfc_loop_proj_a_reduce", {}, 0x0u);
        I.pso[LOOP_ENTRY_MIX_REDUCE] = loop_tfc_pipeline(dev, lib, "tfc_loop_entry_mix_reduce", {}, 0x0u);
        I.pso[LOOP_ENTRY_APPLY]      = loop_tfc_pipeline(dev, lib, "tfc_loop_entry_apply" + esfx, fcs, 0x38u);
        I.pso[LOOP_MIXER_APPLY]      = loop_tfc_pipeline(dev, lib, "tfc_loop_mixer_apply" + esfx, fcs, 0x6u);
        I.pso[LOOP_CD]               = loop_tfc_pipeline(dev, lib, "tfc_loop_cd" + esfx, fcs, 0x0u);
    }

    // Scratch buffers
    auto alloc_priv = [&](size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModePrivate];
        if (b == nil) throw std::runtime_error("qwen4 loop: scratch allocation failed");
        I.owned_bufs.push_back(b);
        return b;
    };
    const uint32_t n_mix = static_cast<uint32_t>(I.mixers.size());
    const uint32_t max_n_all = I.can_fuse_mixers ? (1u + n_mix) * c.entry_rank : max_rank;
    I.na_byte_off = size_t(kLoopChunkRows) * S * sizeof(uint16_t);
    I.buf_cat     = alloc_priv(size_t(kLoopChunkRows) * 2u * S * sizeof(uint16_t));
    I.buf_z       = alloc_priv(size_t(kLoopChunkRows) * max_rank * sizeof(uint16_t));
    // Partials sized for worst case: (M <= 64 ? M*sk : M*sk) up to kLoopChunkRows * 4 * max_n_all or 64 * 16 * max_n_all
    const size_t part_floats = std::max<size_t>({size_t(kLoopChunkRows) * 4u * max_n_all,
                                                 size_t(64u) * 16u * max_n_all,
                                                 size_t(8u) * 32u * max_n_all});
    const size_t part_na_floats = std::max<size_t>({size_t(kLoopChunkRows) * 8u * c.entry_rank,
                                                    size_t(64u) * 16u * c.entry_rank,
                                                    size_t(8u) * 32u * c.entry_rank});
    I.buf_part    = alloc_priv(part_floats * sizeof(float));
    I.buf_part_na = alloc_priv(part_na_floats * sizeof(float));
    I.buf_stats   = alloc_priv(size_t(kLoopChunkRows) * c.hc_count * 4u * sizeof(float));

    if (I.can_fuse_mixers) {
        I.max_z_rows = std::max<uint32_t>(dims.max_rows, kLoopChunkRows);
        I.buf_z_mix  = alloc_priv(size_t(kLoopMaxSlots) * n_mix * I.max_z_rows * c.entry_rank * sizeof(uint16_t));
    }

    I.on = true;
    std::fprintf(stderr,
                 "[qwen4] Loop adapter loaded from %s: T=%d (core L%d..%d, %zu mixers%s, rank=%u, delta_rms_match=%d, s_hat=%s, cd_omega=%.2f)\n",
                 bundle.c_str(), c.num_passes, c.core_start, c.core_end - 1, c.mixer_layers.size(),
                 I.can_fuse_mixers ? " [fused-A MMA]" : " [MMA]",
                 c.entry_rank, c.delta_rms_match ? 1 : 0, c.s_hat_mode.c_str(), c.loop_cd_omega);
    return true;
}

bool LoopAdapter::active() const { return impl_->on; }
const LoopConfig& LoopAdapter::config() const { return impl_->cfg; }
bool LoopAdapter::has_mixer(int layer_idx) const { return impl_->mixer_by_layer.find(layer_idx) != impl_->mixer_by_layer.end(); }

std::vector<id> LoopAdapter::resident_buffers() const {
    const Impl& I = *impl_;
    std::vector<id> out;
    if (!I.on) return out;
    for (id b : I.store.mtl_buffers())
        if (b != nil) out.push_back(b);
    for (id b : I.owned_bufs)
        if (b != nil) out.push_back(b);
    return out;
}

void LoopAdapter::encode_workspace_entry(id enc_id, int pass_idx, id anchor, id s_prev, id h_out, uint32_t M,
                                         bool precompute_mixers, uint32_t slot) const {
    const Impl& I = *impl_;
    if (!I.on || M == 0u) return;
    if (pass_idx < 1 || pass_idx >= I.cfg.num_passes)
        throw std::out_of_range("qwen4 loop: invalid pass_idx " + std::to_string(pass_idx));
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LoopConfig& c = I.cfg;
    const Impl::EntryPass& ep = I.entry_passes[static_cast<size_t>(pass_idx - 1)];
    const uint32_t S = c.hc_count * c.hidden_size;
    const uint32_t R = c.entry_rank;
    const size_t row_bytes = size_t(S) * sizeof(float);
    const uint32_t s_hat_mul = (c.s_hat_mode == "mul_ref_rms") ? 1u : 0u;
    const bool do_fuse = precompute_mixers && I.can_fuse_mixers && slot < kLoopMaxSlots && M <= I.max_z_rows;
    const uint32_t n_mix = do_fuse ? static_cast<uint32_t>(I.mixers.size()) : 0u;
    const uint32_t N_ns = (1u + n_mix) * R;
    const size_t z_mix_slot_off = do_fuse ? (size_t(slot) * n_mix * I.max_z_rows * R * sizeof(uint16_t)) : 0u;
    const size_t cap_ns = [(id<MTLBuffer>)I.buf_part length] / sizeof(float);
    const size_t cap_na = [(id<MTLBuffer>)I.buf_part_na length] / sizeof(float);

    for (uint32_t m0 = 0; m0 < M; m0 += kLoopChunkRows) {
        const uint32_t sub = std::min(kLoopChunkRows, M - m0);
        const size_t off = size_t(m0) * row_bytes;

        const LoopPrepParamsHost pp{sub, c.eps, s_hat_mul, 0u};
        [enc setComputePipelineState:I.pso[LOOP_ENTRY_PREP]];
        bind_buffers(enc, {{anchor, off}, {s_prev, off}, {I.entry_norm_s.buf, I.entry_norm_s.off},
                           {I.entry_norm_a.buf, I.entry_norm_a.off},
                           I.buf_cat, {I.buf_cat, I.na_byte_off}, I.buf_stats});
        [enc setBytes:&pp length:sizeof(pp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        loop_barrier(enc);

        // Concurrent BF16 MMA down-projections:
        //   part_ns = ns @ [entry_a_s, mix_a'_0..n_mix-1]  and  part_na = na @ entry_a_a
        // Always split_k >= 2 so both write FP32 partials reduced & added cleanly by LOOP_ENTRY_MIX_REDUCE.
        const uint32_t sk_ns = std::max(2u, Impl::pick_split_k(sub, S, N_ns, cap_ns));
        const uint32_t sk_na = std::max(2u, Impl::pick_split_k(sub, S, R, cap_na));
        I.encode_gemm(enc, I.buf_cat, 0, do_fuse ? I.entry_and_mix_a_t : I.entry_a_s,
                      I.buf_part, 0, I.buf_part, sub, S, N_ns, sk_ns, /*out_bf16=*/true);
        I.encode_gemm(enc, I.buf_cat, I.na_byte_off, I.entry_a_a,
                      I.buf_part_na, 0, I.buf_part_na, sub, S, R, sk_na, /*out_bf16=*/true);
        loop_barrier(enc);

        const LoopEntryMixRedParamsHost rp{sub, R, sk_ns, sk_na, n_mix, I.max_z_rows, m0, 0u};
        [enc setComputePipelineState:I.pso[LOOP_ENTRY_MIX_REDUCE]];
        bind_buffers(enc, {I.buf_part, I.buf_part_na, I.buf_z,
                           {do_fuse ? I.buf_z_mix : I.buf_z, z_mix_slot_off}});
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u(R, 128u), sub, 1u + n_mix)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        loop_barrier(enc);

        I.encode_proj_b(enc, I.buf_z, 0, I.entry_b_t, sub, R, S);

        const LoopApplyParamsHost ap{sub, c.eps, c.delta_rms_match ? 1u : 0u, 0u};
        [enc setComputePipelineState:I.pso[LOOP_ENTRY_APPLY]];
        bind_buffers(enc, {I.buf_cat, {anchor, off}, {s_prev, off},
                           {I.entry_norm_s.buf, I.entry_norm_s.off}, {ep.gs_tanh.buf, ep.gs_tanh.off},
                           {ep.gm_eff.buf, ep.gm_eff.off}, I.buf_stats, {h_out, off}});
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        loop_barrier(enc);
    }
}

void LoopAdapter::encode_mixer(id enc_id, int pass_idx, int layer_idx, id h_cur, id m_source, uint32_t M,
                               bool z_precomputed, uint32_t slot) const {
    const Impl& I = *impl_;
    if (!I.on || M == 0u) return;
    auto it = I.mixer_by_layer.find(layer_idx);
    if (it == I.mixer_by_layer.end()) return;
    if (pass_idx < 1 || pass_idx >= I.cfg.num_passes)
        throw std::out_of_range("qwen4 loop: invalid pass_idx " + std::to_string(pass_idx));
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LoopConfig& c = I.cfg;
    const size_t mix_idx = it->second;
    const Impl::MixerSlot& ms = I.mixers[mix_idx];
    const Impl::MixerPass& mp = ms.passes[static_cast<size_t>(pass_idx - 1)];
    const uint32_t S = c.hc_count * c.hidden_size;
    const size_t row_bytes = size_t(S) * sizeof(float);
    const bool use_pre = z_precomputed && I.can_fuse_mixers && slot < kLoopMaxSlots && M <= I.max_z_rows;
    const size_t n_mix = I.mixers.size();
    const size_t z_base_off = use_pre
        ? ((size_t(slot) * n_mix + mix_idx) * I.max_z_rows * ms.rank * sizeof(uint16_t))
        : 0u;

    for (uint32_t m0 = 0; m0 < M; m0 += kLoopChunkRows) {
        const uint32_t sub = std::min(kLoopChunkRows, M - m0);
        const size_t off = size_t(m0) * row_bytes;

        if (use_pre) {
            const size_t z_off = z_base_off + size_t(m0) * ms.rank * sizeof(uint16_t);
            I.encode_proj_b(enc, I.buf_z_mix, z_off, ms.mix_b_t, sub, ms.rank, S);
        } else {
            const LoopPrepParamsHost pp{sub, c.eps, 0u, 0u};
            [enc setComputePipelineState:I.pso[LOOP_MIXER_PREP]];
            bind_buffers(enc, {{m_source, off}, {ms.norm_w.buf, ms.norm_w.off}, I.buf_cat});
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            loop_barrier(enc);

            I.encode_proj_a_single(enc, I.buf_cat, 0, ms.mix_a_t, sub, S, ms.rank);
            I.encode_proj_b(enc, I.buf_z, 0, ms.mix_b_t, sub, ms.rank, S);
        }

        const LoopApplyParamsHost ap{sub, c.eps, c.delta_rms_match ? 1u : 0u, 0u};
        [enc setComputePipelineState:I.pso[LOOP_MIXER_APPLY]];
        bind_buffers(enc, {I.buf_cat,
                           {mp.one_plus_dk_eff.buf, mp.one_plus_dk_eff.off},
                           {mp.gamma_eff.buf, mp.gamma_eff.off}, {h_cur, off}});
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        loop_barrier(enc);
    }
}

void LoopAdapter::encode_loop_cd(id enc_id, id s_final, id s_ref, id h_out, uint32_t M) const {
    const Impl& I = *impl_;
    if (!I.on || M == 0u || I.cfg.loop_cd_omega == 0.0f) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LoopConfig& c = I.cfg;
    const bool global_mode = (c.loop_cd_rms_mode == "global");
    const uint32_t flags = (c.loop_cd_rms_match ? 1u : 0u) | (global_mode ? 2u : 0u);
    const LoopCdParamsHost p{M, c.loop_cd_omega, c.eps, flags};
    [enc setComputePipelineState:I.pso[LOOP_CD]];
    bind_buffers(enc, {s_final, s_ref, h_out});
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(global_mode ? 1u : c.hc_count, M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    loop_barrier(enc);
}

}  // namespace q4m
