// Qwen4 Vision & 3D M-RoPE parity and integration test suite.
//
// Coverage:
//   1. QwenVisionTower lazy detection & encoding for BOTH Unsloth (`vision_tower.`, 5D [O,T,H,W,C])
//      and mlx-community (`model.vision_tower.`, 2D flattened [O, C*T*H*W]) layouts:
//        - zero weight mapping / shader compile before first encode (`loaded() == false`)
//        - `count_image_tokens_bytes` stays lazy (`loaded() == false`)
//        - `out_hidden_size == 2048`, finite non-zero embeddings, deterministic SHA-256 LRU cache hit
//        - cross-layout numerical parity between 5D NTHWC and 2D flattened NCTHW weights
//        - optional real-checkpoint vision tower verification if local HF snapshots are cached (<1 GiB VRAM)
//   2. Interleaved 3D M-RoPE (mrope_section=[11,11,10], rotary_dim=64, head_dim=256, rope_theta=1e7)
//      GPU parity vs FP64 CPU reference across ALL THREE Qwen4 RoPE kernel paths:
//        - AttnExec (`qwen_full_attn_q_prep_unified`, `qwen_full_attn_kv_prep_unified`)
//        - QSA Indexer (`tfc_qsa_prep_flat` with cross-chunk `first < pos` 3D block keys)
//        - Decode fused prep (`tfc_q4d_attn_prep_flat_f32` Q, K, QSA Q, and cross-chunk QSA block K)
//      AND bit-identical (`memcmp == 0`) parity vs 1D RoPE when `t == h == w == tok + rope_offset`
//      (for both `rope_offset == 0` and negative `rope_offset`).
//   3. End-to-end synthetic 2-layer Qwen4Model (GDN + QSA Full-Attn + 4-stream HyperConn + MoE + Vision):
//        - lazy vision zero-load on text-only `forward()`
//        - `forward_multimodal()` scatter into 4-stream HC hidden state (distinct logits vs text-only)
//        - multi-chunk (`MOMETAL_QWEN4_CHUNK=8`) vs single-chunk `forward_multimodal()` exact logit parity
//        - post-image decode across the 4-token QSA block boundary (`pos3d_tail_has_3d` path)
//        - multimodal RAM snapshot capture/restore, image-hash mismatch rejection, mid-image rejection
//        - `rewind_to()` exact multimodal rollback, unsnapshotted refusal, mid-image refusal, and `rewind_to(0)` reset
//        - multimodal MICACHE3 disk save/load round-trip (both v1 and v2 `pos3d_tail` paths) with exact post-load decode parity.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "attn_exec.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"
#include "qwen4.hpp"
#include "qwen4_qsa.hpp"
#include "vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& name, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::printf("  PASS  %s%s%s\n", name.c_str(), detail.empty() ? "" : " — ", detail.c_str());
    } else {
        ++g_fail;
        std::printf("  FAIL  %s%s%s\n", name.c_str(), detail.empty() ? "" : " — ", detail.c_str());
    }
    std::fflush(stdout);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    __fp16 v = 0;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

// Generate an in-memory colorful quadrant PNG using CoreGraphics + ImageIO.
std::vector<uint8_t> make_test_png(int w, int h, uint8_t seed_shift = 0) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* p = rgba.data() + (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            const bool top = (y < h / 2);
            const bool left = (x < w / 2);
            if (top && left)       { p[0] = static_cast<uint8_t>(220 ^ seed_shift); p[1] = 30;  p[2] = 30;  p[3] = 255; }
            else if (top && !left) { p[0] = 30;  p[1] = static_cast<uint8_t>(210 ^ seed_shift); p[2] = 40;  p[3] = 255; }
            else if (!top && left) { p[0] = 35;  p[1] = 60;  p[2] = static_cast<uint8_t>(230 ^ seed_shift); p[3] = 255; }
            else                   { p[0] = 240; p[1] = static_cast<uint8_t>(210 ^ seed_shift); p[2] = 25;  p[3] = 255; }
        }
    }
    std::vector<uint8_t> png_bytes;
    @autoreleasepool {
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef cg = CGBitmapContextCreate(
            rgba.data(), static_cast<size_t>(w), static_cast<size_t>(h), 8,
            static_cast<size_t>(w) * 4u, cs,
            static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big));
        CGImageRef img = CGBitmapContextCreateImage(cg);
        CFMutableDataRef data = CFDataCreateMutable(kCFAllocatorDefault, 0);
        CGImageDestinationRef dst = CGImageDestinationCreateWithData(data, CFSTR("public.png"), 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        const bool finalized = CGImageDestinationFinalize(dst);
        if (finalized) {
            const uint8_t* ptr = CFDataGetBytePtr(data);
            const CFIndex len = CFDataGetLength(data);
            png_bytes.assign(ptr, ptr + len);
        }
        CFRelease(dst);
        CFRelease(data);
        CGImageRelease(img);
        CGContextRelease(cg);
        CGColorSpaceRelease(cs);
    }
    if (png_bytes.empty()) throw std::runtime_error("Failed to generate synthetic PNG");
    return png_bytes;
}

// Minimal safetensors writer for synthetic tests.
struct StWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        size_t start = 0;
        size_t end = 0;
    };
    std::vector<Entry> entries;
    std::vector<uint8_t> blob;

    void add_bytes(const std::string& name, const std::string& dtype,
                   const std::vector<int64_t>& shape, const void* ptr, size_t nbytes) {
        while ((blob.size() & 15u) != 0u) blob.push_back(0u);
        const size_t s = blob.size();
        blob.resize(s + nbytes);
        if (nbytes > 0) std::memcpy(blob.data() + s, ptr, nbytes);
        entries.push_back(Entry{name, dtype, shape, s, s + nbytes});
    }

    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& vals) {
        add_bytes(name, "BF16", shape, vals.data(), vals.size() * 2u);
    }

    void add_q4_matrix(const std::string& prefix, uint32_t rows, uint32_t cols, std::mt19937& rng, float scale = 0.02f) {
        const uint32_t kw = cols / 8u;
        const uint32_t kg = cols / 64u;
        std::vector<uint32_t> w(static_cast<size_t>(rows) * kw);
        std::vector<uint16_t> s(static_cast<size_t>(rows) * kg);
        std::vector<uint16_t> b(static_cast<size_t>(rows) * kg);
        std::uniform_int_distribution<uint32_t> udist(0u, 0xFFFFFFFFu);
        std::uniform_real_distribution<float> sdist(0.5f * scale, 1.5f * scale);
        for (auto& x : w) x = udist(rng);
        for (size_t i = 0; i < s.size(); ++i) {
            const float sv = sdist(rng);
            s[i] = f32_to_bf16(sv);
            b[i] = f32_to_bf16(-7.5f * sv);
        }
        add_bytes(prefix + ".weight", "U32", {rows, kw}, w.data(), w.size() * 4u);
        add_bytes(prefix + ".scales", "BF16", {rows, kg}, s.data(), s.size() * 2u);
        add_bytes(prefix + ".biases", "BF16", {rows, kg}, b.data(), b.size() * 2u);
    }

    void add_q4_moe_tensor(const std::string& prefix, uint32_t experts, uint32_t rows, uint32_t cols,
                           std::mt19937& rng, float scale = 0.015f) {
        const uint32_t kw = cols / 8u;
        const uint32_t kg = cols / 64u;
        const size_t total_rows = static_cast<size_t>(experts) * rows;
        std::vector<uint32_t> w(total_rows * kw);
        std::vector<uint16_t> s(total_rows * kg);
        std::vector<uint16_t> b(total_rows * kg);
        std::uniform_int_distribution<uint32_t> udist(0u, 0xFFFFFFFFu);
        std::uniform_real_distribution<float> sdist(0.5f * scale, 1.5f * scale);
        for (auto& x : w) x = udist(rng);
        for (size_t i = 0; i < s.size(); ++i) {
            const float sv = sdist(rng);
            s[i] = f32_to_bf16(sv);
            b[i] = f32_to_bf16(-7.5f * sv);
        }
        add_bytes(prefix + ".weight", "U32", {experts, rows, kw}, w.data(), w.size() * 4u);
        add_bytes(prefix + ".scales", "BF16", {experts, rows, kg}, s.data(), s.size() * 2u);
        add_bytes(prefix + ".biases", "BF16", {experts, rows, kg}, b.data(), b.size() * 2u);
    }

    void write_to(const fs::path& path) const {
        std::ostringstream hdr;
        hdr << "{";
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (i > 0) hdr << ",";
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t j = 0; j < e.shape.size(); ++j) {
                if (j > 0) hdr << ",";
                hdr << e.shape[j];
            }
            hdr << "],\"data_offsets\":[" << e.start << "," << e.end << "]}";
        }
        hdr << "}";
        std::string hstr = hdr.str();
        while (((8u + hstr.size()) & 15u) != 0u) hstr.push_back(' ');
        const uint64_t hlen = hstr.size();
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot write safetensors file: " + path.string());
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        if (!blob.empty()) ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        if (!ofs) throw std::runtime_error("Short write to safetensors file: " + path.string());
    }
};

// Populate synthetic tiny Qwen4 ViT weights (`depth=2, hidden_size=144, intermediate_size=256, out_hidden_size=2048`).
// When `flatten_2d_ncthw == true`, stores patch_embed.proj.weight as 2D [144, 1536] in PyTorch NCTHW order (mlx-community);
// otherwise stores 5D [144, 2, 16, 16, 3] in MLX NTHWC order (Unsloth).
void append_synthetic_vit_weights(StWriter& st, const std::string& pfx, bool flatten_2d_ncthw, uint32_t seed) {
    constexpr int kDepth = 2;
    constexpr int kH = 144;
    constexpr int kInter = 256;
    constexpr int kOut = 2048;
    constexpr int kPs = 16;
    constexpr int kTps = 2;
    constexpr int kC = 3;
    constexpr int kPatchDim = kTps * kPs * kPs * kC; // 1536
    constexpr int kNumPos = 16; // 4x4
    constexpr int kMdim = kH * 4; // 576

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    auto rand_bf16 = [&](size_t n, float scale = 1.0f) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng) * scale);
        return v;
    };
    auto const_bf16 = [&](size_t n, float val) {
        return std::vector<uint16_t>(n, f32_to_bf16(val));
    };

    // Build canonical 5D [O, T, H, W, C] patch_embed weight, then transpose to [O, C, T, H, W] flattened if requested.
    const std::vector<uint16_t> pw_nthwc = rand_bf16(static_cast<size_t>(kH) * kPatchDim);
    if (!flatten_2d_ncthw) {
        st.add_bf16(pfx + "patch_embed.proj.weight", {kH, kTps, kPs, kPs, kC}, pw_nthwc);
    } else {
        std::vector<uint16_t> pw_ncthw(static_cast<size_t>(kH) * kPatchDim);
        for (int o = 0; o < kH; ++o) {
            for (int c = 0; c < kC; ++c) {
                for (int t = 0; t < kTps; ++t) {
                    for (int py = 0; py < kPs; ++py) {
                        for (int px = 0; px < kPs; ++px) {
                            const size_t src_i = (((static_cast<size_t>(o) * kTps + t) * kPs + py) * kPs + px) * kC + c;
                            const size_t dst_i = (((static_cast<size_t>(o) * kC + c) * kTps + t) * kPs + py) * kPs + px;
                            pw_ncthw[dst_i] = pw_nthwc[src_i];
                        }
                    }
                }
            }
        }
        st.add_bf16(pfx + "patch_embed.proj.weight", {kH, kPatchDim}, pw_ncthw);
    }
    st.add_bf16(pfx + "patch_embed.proj.bias", {kH}, rand_bf16(kH, 0.1f));
    st.add_bf16(pfx + "pos_embed.weight", {kNumPos, kH}, rand_bf16(static_cast<size_t>(kNumPos) * kH, 0.25f));

    for (int i = 0; i < kDepth; ++i) {
        const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
        st.add_bf16(bp + "norm1.weight", {kH}, const_bf16(kH, 1.0f));
        st.add_bf16(bp + "norm1.bias",   {kH}, const_bf16(kH, 0.0f));
        st.add_bf16(bp + "norm2.weight", {kH}, const_bf16(kH, 1.0f));
        st.add_bf16(bp + "norm2.bias",   {kH}, const_bf16(kH, 0.0f));
        st.add_bf16(bp + "attn.qkv.weight", {3 * kH, kH}, rand_bf16(static_cast<size_t>(3 * kH) * kH));
        st.add_bf16(bp + "attn.qkv.bias",   {3 * kH},     rand_bf16(3 * kH, 0.1f));
        st.add_bf16(bp + "attn.proj.weight", {kH, kH},    rand_bf16(static_cast<size_t>(kH) * kH));
        st.add_bf16(bp + "attn.proj.bias",   {kH},        rand_bf16(kH, 0.1f));
        st.add_bf16(bp + "mlp.linear_fc1.weight", {kInter, kH}, rand_bf16(static_cast<size_t>(kInter) * kH));
        st.add_bf16(bp + "mlp.linear_fc1.bias",   {kInter},     rand_bf16(kInter, 0.1f));
        st.add_bf16(bp + "mlp.linear_fc2.weight", {kH, kInter}, rand_bf16(static_cast<size_t>(kH) * kInter));
        st.add_bf16(bp + "mlp.linear_fc2.bias",   {kH},         rand_bf16(kH, 0.1f));
    }

    st.add_bf16(pfx + "merger.norm.weight",       {kH},           const_bf16(kH, 1.0f));
    st.add_bf16(pfx + "merger.norm.bias",         {kH},           const_bf16(kH, 0.0f));
    st.add_bf16(pfx + "merger.linear_fc1.weight", {kMdim, kMdim}, rand_bf16(static_cast<size_t>(kMdim) * kMdim));
    st.add_bf16(pfx + "merger.linear_fc1.bias",   {kMdim},        rand_bf16(kMdim, 0.1f));
    st.add_bf16(pfx + "merger.linear_fc2.weight", {kOut, kMdim},  rand_bf16(static_cast<size_t>(kOut) * kMdim));
    st.add_bf16(pfx + "merger.linear_fc2.bias",   {kOut},         rand_bf16(kOut, 0.1f));
}

void write_text_file(const fs::path& path, const std::string& content) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot write file: " + path.string());
    ofs << content;
}

std::string find_hf_snapshot(const std::string& repo_dir_name) {
    const char* home = std::getenv("HOME");
    if (!home) return "";
    const fs::path snap_root = fs::path(home) / ".cache/huggingface/hub" / repo_dir_name / "snapshots";
    std::error_code ec;
    if (!fs::is_directory(snap_root, ec) || ec) return "";
    for (const auto& entry : fs::directory_iterator(snap_root, ec)) {
        if (ec) break;
        if (entry.is_directory(ec) && fs::is_regular_file(entry.path() / "config.json", ec)) {
            return entry.path().string();
        }
    }
    return "";
}

// ============================================================================
// 1. Vision Tower Prefix Detection, Lazy Loading, and 5D vs 2D Layout Parity
// ============================================================================
void test_vision_tower_detection_and_parity(mi::MetalContext& ctx) {
    std::printf("\n[1] QwenVisionTower detection, lazy loading, LRU cache & 5D-vs-2D layout parity\n");
    const std::vector<uint8_t> png = make_test_png(64, 64, 0);

    const fs::path tmp_root = fs::temp_directory_path() / ("mometal_q4vis_vit_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    const fs::path dir_unsloth = tmp_root / "unsloth_5d";
    const fs::path dir_mlxcomm = tmp_root / "mlxcomm_2d";
    fs::create_directories(dir_unsloth);
    fs::create_directories(dir_mlxcomm);

    const std::string vis_cfg_json = R"({
  "model_type": "qwen4_moe",
  "vision_config": {
    "depth": 2,
    "hidden_size": 144,
    "intermediate_size": 256,
    "num_heads": 2,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": []
  }
})";
    write_text_file(dir_unsloth / "config.json", vis_cfg_json);
    write_text_file(dir_mlxcomm / "config.json", vis_cfg_json);

    {
        StWriter st_u;
        append_synthetic_vit_weights(st_u, "vision_tower.", /*flatten_2d_ncthw=*/false, 4242u);
        st_u.write_to(dir_unsloth / "model.safetensors");
    }
    {
        StWriter st_m;
        append_synthetic_vit_weights(st_m, "model.vision_tower.", /*flatten_2d_ncthw=*/true, 4242u);
        st_m.write_to(dir_mlxcomm / "model.safetensors");
    }

    auto vt_u = mi::QwenVisionTower::create_lazy(ctx, dir_unsloth.string());
    auto vt_m = mi::QwenVisionTower::create_lazy(ctx, dir_mlxcomm.string());

    check(vt_u && vt_u->ready() && !vt_u->loaded() && vt_u->out_hidden_size() == 2048,
          "lazy_detect_unsloth_prefix", "vision_tower., loaded=false, out_hidden=2048");
    check(vt_m && vt_m->ready() && !vt_m->loaded() && vt_m->out_hidden_size() == 2048,
          "lazy_detect_mlx_community_prefix", "model.vision_tower., loaded=false, out_hidden=2048");

    const int ntok_u = vt_u->count_image_tokens_bytes(png.data(), png.size());
    const int ntok_m = vt_m->count_image_tokens_bytes(png.data(), png.size());
    check(ntok_u == 64 && ntok_m == 64 && !vt_u->loaded() && !vt_m->loaded(),
          "count_image_tokens_stays_lazy", "tokens=" + std::to_string(ntok_u));

    const mi::EncodedImage emb_u = vt_u->encode_bytes(png.data(), png.size());
    const mi::EncodedImage emb_m = vt_m->encode_bytes(png.data(), png.size());
    const mi::EncodedImage emb_u2 = vt_u->encode_bytes(png.data(), png.size());

    check(vt_u->loaded() && vt_m->loaded(), "lazy_loads_on_first_encode");
    check(emb_u.num_tokens() == 64 && emb_u.embeddings_size() == 64u * 2048u &&
          emb_m.num_tokens() == 64 && emb_m.embeddings_size() == 64u * 2048u &&
          emb_u.content_hash != 0ull && emb_u.content_hash == emb_m.content_hash,
          "synthetic_vit_output_shape_and_hash");
    check(emb_u2.embeddings_data() == emb_u.embeddings_data(), "sha256_lru_cache_hit_shares_buffer");

    bool all_finite = true;
    double l2_u = 0.0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < emb_u.embeddings_size(); ++i) {
        const float vu = emb_u.embeddings_data()[i];
        const float vm = emb_m.embeddings_data()[i];
        if (!std::isfinite(vu) || !std::isfinite(vm)) all_finite = false;
        l2_u += double(vu) * double(vu);
        max_diff = std::max(max_diff, std::fabs(vu - vm));
    }
    check(all_finite && l2_u > 1e-3 && max_diff < 5e-3f,
          "vit_5d_nthwc_vs_2d_ncthw_parity",
          "l2=" + std::to_string(std::sqrt(l2_u)) + ", max_diff=" + std::to_string(max_diff));

    fs::remove_all(tmp_root, ec);

    // Optional real-checkpoint 27-layer Qwen4 Vision Tower parity check (uses <1 GiB VRAM, never loads text LLM).
    const std::string real_u = find_hf_snapshot("models--unsloth--Qwen4-35B-A3B-MLX-4bit");
    const std::string real_m = find_hf_snapshot("models--mlx-community--Qwen4-35B-A3B-4bit");
    if (!real_u.empty() && !real_m.empty()) {
        auto rvt_u = mi::QwenVisionTower::create_lazy(ctx, real_u);
        auto rvt_m = mi::QwenVisionTower::create_lazy(ctx, real_m);
        check(rvt_u->ready() && !rvt_u->loaded() && rvt_u->out_hidden_size() == 2048 &&
              rvt_m->ready() && !rvt_m->loaded() && rvt_m->out_hidden_size() == 2048,
              "real_ckpt_lazy_detect_both_qwen4_variants");
        const mi::EncodedImage re_u = rvt_u->encode_bytes(png.data(), png.size());
        const mi::EncodedImage re_m = rvt_m->encode_bytes(png.data(), png.size());
        const mi::EncodedImage re_m2 = rvt_m->encode_bytes(png.data(), png.size());
        bool r_fin = true;
        double rl2_u = 0.0, rl2_m = 0.0, rdot = 0.0, rdiff2 = 0.0;
        float rmax_diff = 0.0f;
        for (size_t i = 0; i < re_u.embeddings_size(); ++i) {
            const double a = re_u.embeddings_data()[i];
            const double b = re_m.embeddings_data()[i];
            if (!std::isfinite(a) || !std::isfinite(b)) r_fin = false;
            rl2_u += a * a;
            rl2_m += b * b;
            rdot  += a * b;
            const double d = a - b;
            rdiff2 += d * d;
            rmax_diff = std::max(rmax_diff, float(std::fabs(d)));
        }
        const double rcos = rdot / std::sqrt(std::max(rl2_u * rl2_m, 1e-30));
        const double rrel = std::sqrt(rdiff2 / std::max(rl2_u, 1e-30));
        // Permuting the K=1536 Conv3d dot-product summation order ([T,H,W,C] vs [C,T,H,W]) introduces ~1e-7
        // FP32 rounding that flips occasional block-0 values by 1 BF16 ULP (2^-7 = 0.0078125) through 27 BF16 blocks.
        // A wrong layout drops cosine similarity below 0.60 with max_diff > 8.0.
        check(r_fin && rl2_u > 1.0 && re_u.embeddings_size() == 64u * 2048u &&
              re_m2.embeddings_data() == re_m.embeddings_data() &&
              rcos > 0.9999 && rrel < 1.5e-2 && rmax_diff < 5e-2f,
              "real_ckpt_27L_unsloth_vs_mlx_community_parity",
              "cos=" + std::to_string(rcos) + ", rel_l2=" + std::to_string(rrel) +
              ", max_diff=" + std::to_string(rmax_diff));
    } else {
        std::printf("  SKIP  real_ckpt_27L_vision_parity (HF cache snapshots not both present)\n");
    }
}

// ============================================================================
// 2. Interleaved 3D M-RoPE FP64 Reference & GPU Parity (All 3 Qwen4 Paths)
// ============================================================================
void cpu_norm_mrope_f64(std::vector<double>& v, const std::vector<uint16_t>& w_bf16,
                        double eps, uint32_t rot, double theta,
                        const int32_t pos3d[3]) {
    const size_t n = v.size();
    double ss = 0.0;
    for (double x : v) ss += x * x;
    const double inv = 1.0 / std::sqrt(ss / double(n) + eps);
    for (size_t i = 0; i < n; ++i) v[i] = v[i] * inv * double(bf16_to_f32(w_bf16[i]));
    const uint32_t half = rot / 2u;
    for (uint32_t j = 0; j < half; ++j) {
        // mrope_section = [11, 11, 10] interleaved across 32 pairs: dim = j % 3 (0=T, 1=H, 2=W).
        const double p = double(pos3d[j % 3u]);
        const double freq = std::pow(theta, -double(2u * j) / double(rot));
        const double ang = p * freq;
        const double c = std::cos(ang), s = std::sin(ang);
        const double x0 = v[j], x1 = v[j + half];
        v[j]        = x0 * c - x1 * s;
        v[j + half] = x1 * c + x0 * s;
    }
}

void test_mrope_all_kernels_parity(mi::MetalContext& ctx) {
    std::printf("\n[2] 3D M-RoPE GPU parity vs FP64 reference + 1D bit-identity (AttnExec, QSA, Decode Prep)\n");
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    auto run_cb = [&](const std::function<void(id<MTLComputeCommandEncoder>)>& fn) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mi::MetalContext::check_command_buffer(cb, "test_qwen4_vision mrope");
        }
    };

    constexpr uint32_t kHq = 16, kHkv = 2, kDh = 256, kRot = 64;
    constexpr uint32_t kIH = 4, kID = 128, kCR = 4;
    constexpr float kTheta = 1e7f, kEps = 1e-6f;
    constexpr uint32_t kPrefix = 16u;
    constexpr uint32_t kPos = 6; // straddles QSA block 1 = [4, 5, 6, 7] (`first = 4 < pos = 6`)
    constexpr uint32_t kM = 6;   // tokens 6..11 -> completes block 1 (first=4) and block 2 (first=8)
    constexpr int32_t kNegDelta = -5;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Prepare random Q/K/V, norm weights, QSA projections & ring pre-filled for tokens 0..5.
    std::vector<float> q_proj(size_t(kM) * kHq * 2u * kDh);
    std::vector<float> k_proj(size_t(kM) * kHkv * kDh);
    std::vector<float> v_proj(size_t(kM) * kHkv * kDh);
    std::vector<float> qsa_proj(size_t(kM) * (kIH + 1u) * kID);
    std::vector<float> qsa_ring_init(size_t(1024) * kID, 0.0f);
    for (float& x : q_proj) x = nd(rng);
    for (float& x : k_proj) x = nd(rng);
    for (float& x : v_proj) x = nd(rng);
    for (float& x : qsa_proj) x = nd(rng);
    for (uint32_t tok = 0; tok < kPos; ++tok) {
        for (uint32_t d = 0; d < kID; ++d) qsa_ring_init[size_t(tok) * kID + d] = nd(rng);
    }
    std::vector<uint16_t> q_norm(kDh), k_norm(kDh), qsa_qln(kID), qsa_kln(kID);
    for (auto& x : q_norm)  x = f32_to_bf16(0.5f + 0.5f * std::fabs(nd(rng)));
    for (auto& x : k_norm)  x = f32_to_bf16(0.5f + 0.5f * std::fabs(nd(rng)));
    for (auto& x : qsa_qln) x = f32_to_bf16(0.5f + 0.5f * std::fabs(nd(rng)));
    for (auto& x : qsa_kln) x = f32_to_bf16(0.5f + 0.5f * std::fabs(nd(rng)));

    // Arbitrary 3D (t, h, w) coordinates covering prefix rows [kPos - 16 .. kPos - 1] + chunk rows [kPos .. kPos + kM - 1].
    // Token 4 (prefix row 14) and token 5 (prefix row 15) are distinct 3D image positions so block 1 (`first=4`)
    // MUST pick up token 4's exact 3D coordinate from the prefix buffer!
    std::vector<int32_t> pos3d_full((kPrefix + kM) * 3u, 0);
    auto set_p3d = [&](int32_t rel_from_pos, int32_t t, int32_t h, int32_t w) {
        const size_t row = static_cast<size_t>(static_cast<int32_t>(kPrefix) + rel_from_pos);
        pos3d_full[row * 3u + 0u] = t;
        pos3d_full[row * 3u + 1u] = h;
        pos3d_full[row * 3u + 2u] = w;
    };
    set_p3d(-6, 0, 0, 0);
    set_p3d(-5, 1, 1, 1);
    set_p3d(-4, 2, 2, 2);
    set_p3d(-3, 3, 3, 3);
    set_p3d(-2, 4, 7, 13);   // cache pos 4 (first of block 1!) — non-uniform 3D!
    set_p3d(-1, 4, 8, 14);   // cache pos 5
    set_p3d( 0, 4, 9, 15);   // cache pos 6 (t=0)
    set_p3d( 1, 4, 10, 16);  // cache pos 7 (t=1 -> completes block 1 using pos 4!)
    set_p3d( 2, 11, 21, 5);  // cache pos 8 (t=2 -> first of block 2!)
    set_p3d( 3, 11, 22, 6);  // cache pos 9 (t=3)
    set_p3d( 4, 11, 23, 7);  // cache pos 10 (t=4)
    set_p3d( 5, 18, 18, 18); // cache pos 11 (t=5 -> completes block 2 using pos 8!)

    // Also build a 1D-equivalent pos3d buffer where every row has (tok + delta, tok + delta, tok + delta).
    auto make_1d_pos3d = [&](int32_t delta) {
        std::vector<int32_t> p((kPrefix + kM) * 3u, 0);
        for (size_t row = 0; row < kPrefix + kM; ++row) {
            const int32_t tok = static_cast<int32_t>(kPos) - static_cast<int32_t>(kPrefix) + static_cast<int32_t>(row);
            const int32_t rp = tok + delta;
            p[row * 3u + 0u] = rp;
            p[row * 3u + 1u] = rp;
            p[row * 3u + 2u] = rp;
        }
        return p;
    };

    auto make_buf = [&](const void* src, size_t bytes) {
        id<MTLBuffer> b = ctx.alloc_shared(bytes);
        if (src) std::memcpy([b contents], src, bytes);
        return b;
    };
    auto make_tv_bf16 = [&](const std::vector<uint16_t>& v) {
        mi::TensorView tv{};
        tv.buffer = make_buf(v.data(), v.size() * 2u);
        tv.offset = 0;
        tv.nbytes = v.size() * 2u;
        tv.dtype = mi::DType::BF16;
        tv.shape = {static_cast<int64_t>(v.size())};
        tv.host_ptr = static_cast<const uint8_t*>([(id<MTLBuffer>)tv.buffer contents]);
        return tv;
    };

    id<MTLBuffer> b_qp = make_buf(q_proj.data(), q_proj.size() * 4u);
    id<MTLBuffer> b_kp = make_buf(k_proj.data(), k_proj.size() * 4u);
    id<MTLBuffer> b_vp = make_buf(v_proj.data(), v_proj.size() * 4u);
    mi::TensorView tv_qn = make_tv_bf16(q_norm);
    mi::TensorView tv_kn = make_tv_bf16(k_norm);
    mi::TensorView tv_qsa_qln = make_tv_bf16(qsa_qln);
    mi::TensorView tv_qsa_kln = make_tv_bf16(qsa_kln);
    id<MTLBuffer> b_p3d = make_buf(pos3d_full.data(), pos3d_full.size() * 4u);
    const std::vector<int32_t> p3d_1d_zero = make_1d_pos3d(0);
    const std::vector<int32_t> p3d_1d_neg  = make_1d_pos3d(kNegDelta);
    id<MTLBuffer> b_p3d_1d_0   = make_buf(p3d_1d_zero.data(), p3d_1d_zero.size() * 4u);
    id<MTLBuffer> b_p3d_1d_neg = make_buf(p3d_1d_neg.data(),  p3d_1d_neg.size() * 4u);

    // ---- Path A: AttnExec (`qwen_full_attn_{q,kv}_prep_unified`)
    {
        mi::blocks::AttnExec exec;
        mi::blocks::AttnExecConfig cfg{};
        cfg.Hq = kHq; cfg.Hkv = kHkv; cfg.Dh = kDh; cfg.kv_bits = 16;
        cfg.enable_p1_2d = true; cfg.enable_prep = true; cfg.enable_mrope = true; cfg.paged_kv = false;
        exec.init(dev, cfg);

        id<MTLBuffer> q_out  = ctx.alloc_shared(size_t(kM) * kHq * kDh * 4u);
        id<MTLBuffer> g_out  = ctx.alloc_shared(size_t(kM) * kHq * kDh * 4u);
        id<MTLBuffer> kc_buf = ctx.alloc_shared(size_t(kPos + kM) * kHkv * kDh * 2u);
        id<MTLBuffer> vc_buf = ctx.alloc_shared(size_t(kPos + kM) * kHkv * kDh * 2u);

        const mi::blocks::FullAttnParams fp{kM, kHq, kHkv, kDh, kRot, kPos, kPos + kM, kTheta, kEps,
                                            1.0f / std::sqrt(float(kDh)), 1u, 0, 0u, 0u};
        const size_t chunk_off = size_t(kPrefix) * 3u * sizeof(int32_t);
        run_cb([&](id<MTLComputeCommandEncoder> enc) {
            exec.encode_q_prep(enc, b_qp, tv_qn, q_out, g_out, fp, b_p3d, chunk_off);
            exec.encode_kv_prep(enc, b_kp, b_vp, tv_kn, fp, kc_buf, vc_buf, false, b_p3d, chunk_off);
        });

        const float* qg = static_cast<const float*>([q_out contents]);
        const uint16_t* kg = static_cast<const uint16_t*>([kc_buf contents]);
        float max_q_err = 0.0f, max_k_err = 0.0f;
        for (uint32_t t = 0; t < kM; ++t) {
            const int32_t* p3 = pos3d_full.data() + (kPrefix + t) * 3u;
            for (uint32_t h = 0; h < kHq; ++h) {
                std::vector<double> ref(kDh);
                const float* src = q_proj.data() + (size_t(t) * kHq + h) * (2u * kDh);
                for (uint32_t d = 0; d < kDh; ++d) ref[d] = src[d];
                cpu_norm_mrope_f64(ref, q_norm, kEps, kRot, kTheta, p3);
                const float* got = qg + (size_t(t) * kHq + h) * kDh;
                for (uint32_t d = 0; d < kDh; ++d) max_q_err = std::max(max_q_err, std::fabs(float(ref[d]) - got[d]));
            }
            for (uint32_t h = 0; h < kHkv; ++h) {
                std::vector<double> ref(kDh);
                const float* src = k_proj.data() + (size_t(t) * kHkv + h) * kDh;
                for (uint32_t d = 0; d < kDh; ++d) ref[d] = src[d];
                cpu_norm_mrope_f64(ref, k_norm, kEps, kRot, kTheta, p3);
                const uint16_t* got = kg + (size_t(kPos + t) * kHkv + h) * kDh;
                for (uint32_t d = 0; d < kDh; ++d) max_k_err = std::max(max_k_err, std::fabs(float(ref[d]) - f16_to_f32(got[d])));
            }
        }
        check(max_q_err < 1e-4f && max_k_err < 5e-3f, "attn_exec_3d_mrope_vs_fp64",
              "max_q_err=" + std::to_string(max_q_err) + ", max_k_err=" + std::to_string(max_k_err));

        // Bit-identity when t == h == w == tok + delta (both delta=0 and delta=-5).
        bool bit_exact = true;
        for (int32_t delta : {0, kNegDelta}) {
            id<MTLBuffer> q_1d = ctx.alloc_shared(size_t(kM) * kHq * kDh * 4u);
            id<MTLBuffer> q_3d = ctx.alloc_shared(size_t(kM) * kHq * kDh * 4u);
            id<MTLBuffer> k_1d = ctx.alloc_shared(size_t(kPos + kM) * kHkv * kDh * 2u);
            id<MTLBuffer> k_3d = ctx.alloc_shared(size_t(kPos + kM) * kHkv * kDh * 2u);
            const mi::blocks::FullAttnParams fp_d{kM, kHq, kHkv, kDh, kRot, kPos, kPos + kM, kTheta, kEps,
                                                  1.0f / std::sqrt(float(kDh)), 1u, delta, 0u, 0u};
            id<MTLBuffer> b_p1d = (delta == 0) ? b_p3d_1d_0 : b_p3d_1d_neg;
            run_cb([&](id<MTLComputeCommandEncoder> enc) {
                exec.encode_q_prep(enc, b_qp, tv_qn, q_1d, g_out, fp_d);
                exec.encode_kv_prep(enc, b_kp, b_vp, tv_kn, fp_d, k_1d, vc_buf, false);
                exec.encode_q_prep(enc, b_qp, tv_qn, q_3d, g_out, fp_d, b_p1d, chunk_off);
                exec.encode_kv_prep(enc, b_kp, b_vp, tv_kn, fp_d, k_3d, vc_buf, false, b_p1d, chunk_off);
            });
            if (std::memcmp([q_1d contents], [q_3d contents], [q_1d length]) != 0 ||
                std::memcmp([k_1d contents], [k_3d contents], [k_1d length]) != 0) {
                bit_exact = false;
            }
        }
        check(bit_exact, "attn_exec_1d_vs_3d_bit_identical_delta_0_and_neg");
    }

    // ---- Path B: QSA Indexer (`tfc_qsa_prep_flat`, cross-chunk block 1 + in-chunk block 2)
    {
        q4m::Qsa qsa;
        q4m::QsaDims qd{};
        qd.IH = kIH; qd.ID = kID; qd.compress = kCR; qd.topk = 64;
        qd.Hq = kHq; qd.Hkv = kHkv; qd.Dh = kDh; qd.rotary_dim = kRot;
        qd.rope_theta = kTheta; qd.eps = kEps; qd.max_rows = 64;
        qd.kv_bits = 16; qd.paged = false; qd.bkeys_f16 = false;
        qsa.init(dev, qd);

        q4m::QsaWeights qw{};
        qw.q_ln = tv_qsa_qln;
        qw.k_ln = tv_qsa_kln;
        q4m::QsaState qs = qsa.new_state(64);
        std::memcpy([(id<MTLBuffer>)qs.ring contents], qsa_ring_init.data(), qsa_ring_init.size() * 4u);
        std::memcpy([(id<MTLBuffer>)qsa.proj() contents], qsa_proj.data(), qsa_proj.size() * 4u);

        const size_t chunk_off = size_t(kPrefix) * 3u * sizeof(int32_t);
        const int32_t* p4 = pos3d_full.data() + (kPrefix - 2u) * 3u;
        q4m::RopeArgs rope_3d{};
        rope_3d.rope_offset = 0;
        rope_3d.pos3d = b_p3d;
        rope_3d.pos3d_off = chunk_off;
        rope_3d.partial_pos3d[0] = p4[0];
        rope_3d.partial_pos3d[1] = p4[1];
        rope_3d.partial_pos3d[2] = p4[2];
        rope_3d.has_partial_pos3d = true;

        run_cb([&](id<MTLComputeCommandEncoder> enc) {
            qsa.encode_prep(enc, qw, qs, kM, kPos, /*with_q=*/true, nil, rope_3d);
        });

        const float* q_got = static_cast<const float*>([(id<MTLBuffer>)qsa.q_buf() contents]);
        const float* bk_got = static_cast<const float*>([(id<MTLBuffer>)qs.bkeys contents]);
        float max_qq_err = 0.0f, max_bk_err = 0.0f;
        for (uint32_t t = 0; t < kM; ++t) {
            const int32_t* p3 = pos3d_full.data() + (kPrefix + t) * 3u;
            for (uint32_t h = 0; h < kIH; ++h) {
                std::vector<double> ref(kID);
                const float* src = qsa_proj.data() + size_t(t) * ((kIH + 1u) * kID) + size_t(h) * kID;
                for (uint32_t d = 0; d < kID; ++d) ref[d] = src[d];
                cpu_norm_mrope_f64(ref, qsa_qln, kEps, kRot, kTheta, p3);
                const float* got = q_got + (size_t(t) * kIH + h) * kID;
                for (uint32_t d = 0; d < kID; ++d) max_qq_err = std::max(max_qq_err, std::fabs(float(ref[d]) - got[d]));
            }
        }
        // Check completed block 1 (tokens 4,5,6,7 -> first=4 from prefix row!) and block 2 (tokens 8,9,10,11 -> first=8).
        for (uint32_t blk : {1u, 2u}) {
            const uint32_t first = blk * kCR;
            std::vector<double> ref(kID, 0.0);
            for (uint32_t r = 0; r < kCR; ++r) {
                const uint32_t row = first + r;
                const float* ksrc = (row >= kPos)
                    ? (qsa_proj.data() + size_t(row - kPos) * ((kIH + 1u) * kID) + size_t(kIH) * kID)
                    : (qsa_ring_init.data() + size_t(row) * kID);
                for (uint32_t d = 0; d < kID; ++d) ref[d] += ksrc[d];
            }
            for (uint32_t d = 0; d < kID; ++d) ref[d] /= double(kCR);
            const int32_t* p3_first = pos3d_full.data() + (kPrefix + int32_t(first) - int32_t(kPos)) * 3u;
            cpu_norm_mrope_f64(ref, qsa_kln, kEps, kRot, kTheta, p3_first);
            const float* got = bk_got + size_t(blk) * kID;
            for (uint32_t d = 0; d < kID; ++d) max_bk_err = std::max(max_bk_err, std::fabs(float(ref[d]) - got[d]));
        }
        check(max_qq_err < 1e-4f && max_bk_err < 1e-4f, "qsa_prep_3d_mrope_cross_chunk_vs_fp64",
              "max_q_err=" + std::to_string(max_qq_err) + ", max_bk_err=" + std::to_string(max_bk_err));

        // Bit-identity vs 1D QSA prep for delta=0 and delta=-5.
        bool qsa_bit_exact = true;
        for (int32_t delta : {0, kNegDelta}) {
            q4m::QsaState s1 = qsa.new_state(64);
            q4m::QsaState s3 = qsa.new_state(64);
            std::memcpy([(id<MTLBuffer>)s1.ring contents], qsa_ring_init.data(), qsa_ring_init.size() * 4u);
            std::memcpy([(id<MTLBuffer>)s3.ring contents], qsa_ring_init.data(), qsa_ring_init.size() * 4u);
            q4m::RopeArgs rope_1d{};
            rope_1d.rope_offset = delta;
            run_cb([&](id<MTLComputeCommandEncoder> enc) {
                qsa.encode_prep(enc, qw, s1, kM, kPos, true, nil, rope_1d);
            });
            std::vector<float> q1(size_t(kM) * kIH * kID);
            std::memcpy(q1.data(), [(id<MTLBuffer>)qsa.q_buf() contents], q1.size() * 4u);
            id<MTLBuffer> b_p1d = (delta == 0) ? b_p3d_1d_0 : b_p3d_1d_neg;
            q4m::RopeArgs rope_1d_as_3d{};
            rope_1d_as_3d.rope_offset = delta;
            rope_1d_as_3d.pos3d = b_p1d;
            rope_1d_as_3d.pos3d_off = chunk_off;
            rope_1d_as_3d.partial_pos3d[0] = 4 + delta;
            rope_1d_as_3d.partial_pos3d[1] = 4 + delta;
            rope_1d_as_3d.partial_pos3d[2] = 4 + delta;
            rope_1d_as_3d.has_partial_pos3d = true;
            run_cb([&](id<MTLComputeCommandEncoder> enc) {
                qsa.encode_prep(enc, qw, s3, kM, kPos, true, nil, rope_1d_as_3d);
            });
            if (std::memcmp(q1.data(), [(id<MTLBuffer>)qsa.q_buf() contents], q1.size() * 4u) != 0 ||
                std::memcmp([(id<MTLBuffer>)s1.bkeys contents], [(id<MTLBuffer>)s3.bkeys contents], size_t(3) * kID * 4u) != 0) {
                qsa_bit_exact = false;
            }
        }
        check(qsa_bit_exact, "qsa_prep_1d_vs_3d_bit_identical_delta_0_and_neg");
    }

    // ---- Path C: Fused Decode Attention+QSA Prep (`tfc_q4d_attn_prep_flat_f32`)
    {
        id<MTLLibrary> q4d_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
        check(q4d_lib != nil, "tfc_q4dec_metallib_loaded");
        const std::vector<std::pair<uint32_t, uint32_t>> u32_fc = {
            {mi::fc::FC_NUM_Q_HEADS, kHq}, {mi::fc::FC_NUM_KV_HEADS, kHkv}, {mi::fc::FC_KV_BITS, 16u},
            {mi::fc::FC_IDX_HEADS, kIH}, {mi::fc::FC_IDX_COMPRESS, kCR}
        };
        id pso_1d = mi::MetalContext::pipeline_fc_cached(dev, "test_q4vis", q4d_lib, "tfc_q4d_attn_prep_flat_f32",
                                                         u32_fc, {{mi::fc::FC_M_ROPE, false}}, mi::PipelineHints::immutable_buffers(0x0C18u, true));
        id pso_3d = mi::MetalContext::pipeline_fc_cached(dev, "test_q4vis", q4d_lib, "tfc_q4d_attn_prep_flat_f32",
                                                         u32_fc, {{mi::fc::FC_M_ROPE, true}}, mi::PipelineHints::immutable_buffers(0x0C18u, true));
        struct PrepRt {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q;
            int32_t rope_offset;
            float rope_theta, eps;
            int32_t partial_pos3d[3];
            uint32_t has_partial_pos3d;
        };
        id<MTLBuffer> b_qsa_proj = make_buf(qsa_proj.data(), qsa_proj.size() * 4u);
        const size_t chunk_off = size_t(kPrefix) * 3u * sizeof(int32_t);
        struct PrepOut { id<MTLBuffer> q, kc, qq, bk; };
        auto run_prep = [&](bool mrope, int32_t delta, id<MTLBuffer> p3d_buf,
                            const int32_t partial[3], bool has_partial) -> PrepOut {
            PrepOut out;
            out.q  = ctx.alloc_shared(size_t(kM) * kHq * kDh * 4u);
            id<MTLBuffer> g_out = ctx.alloc_shared(size_t(kM) * kHq * kDh * 4u);
            out.kc = ctx.alloc_shared(size_t(kPos + kM) * kHkv * kDh * 2u);
            id<MTLBuffer> vc = ctx.alloc_shared(size_t(kPos + kM) * kHkv * kDh * 2u);
            out.qq = ctx.alloc_shared(size_t(kM) * kIH * kID * 4u);
            id<MTLBuffer> ring = make_buf(qsa_ring_init.data(), qsa_ring_init.size() * 4u);
            out.bk = ctx.alloc_shared(size_t(8) * kID * 4u);
            const PrepRt rt{kM, kPos, kRot, (kIH + 1u) * kID, kIH * kID, 1023u, 1u, delta, kTheta, kEps,
                            {partial[0], partial[1], partial[2]}, has_partial ? 1u : 0u};
            run_cb([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(mrope ? pso_3d : pso_1d)];
                bind_buffers(enc, {b_qp, b_kp, b_vp, tv_qn, tv_kn, out.q, g_out, out.kc, vc,
                                   b_qsa_proj, tv_qsa_qln, tv_qsa_kln, out.qq, ring, out.bk});
                [enc setBytes:&rt length:sizeof(rt) atIndex:15];
                if (mrope) [enc setBuffer:p3d_buf offset:chunk_off atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(kHq + kHkv + kIH + 1u, kM, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            });
            return out;
        };

        const int32_t* p4 = pos3d_full.data() + (kPrefix - 2u) * 3u;
        PrepOut p3_out = run_prep(true, 0, b_p3d, p4, true);
        float max_q = 0.0f, max_k = 0.0f, max_qq = 0.0f, max_bk = 0.0f;
        const float* qg = static_cast<const float*>([p3_out.q contents]);
        const uint16_t* kg = static_cast<const uint16_t*>([p3_out.kc contents]);
        const float* qqg = static_cast<const float*>([p3_out.qq contents]);
        const float* bkg = static_cast<const float*>([p3_out.bk contents]);
        for (uint32_t t = 0; t < kM; ++t) {
            const int32_t* p3 = pos3d_full.data() + (kPrefix + t) * 3u;
            for (uint32_t h = 0; h < kHq; ++h) {
                std::vector<double> ref(kDh);
                const float* src = q_proj.data() + (size_t(t) * kHq + h) * (2u * kDh);
                for (uint32_t d = 0; d < kDh; ++d) ref[d] = src[d];
                cpu_norm_mrope_f64(ref, q_norm, kEps, kRot, kTheta, p3);
                const float* got = qg + (size_t(t) * kHq + h) * kDh;
                for (uint32_t d = 0; d < kDh; ++d) max_q = std::max(max_q, std::fabs(float(ref[d]) - got[d]));
            }
            for (uint32_t h = 0; h < kHkv; ++h) {
                std::vector<double> ref(kDh);
                const float* src = k_proj.data() + (size_t(t) * kHkv + h) * kDh;
                for (uint32_t d = 0; d < kDh; ++d) ref[d] = src[d];
                cpu_norm_mrope_f64(ref, k_norm, kEps, kRot, kTheta, p3);
                const uint16_t* got = kg + (size_t(kPos + t) * kHkv + h) * kDh;
                for (uint32_t d = 0; d < kDh; ++d) max_k = std::max(max_k, std::fabs(float(ref[d]) - f16_to_f32(got[d])));
            }
            for (uint32_t h = 0; h < kIH; ++h) {
                std::vector<double> ref(kID);
                const float* src = qsa_proj.data() + size_t(t) * ((kIH + 1u) * kID) + size_t(h) * kID;
                for (uint32_t d = 0; d < kID; ++d) ref[d] = src[d];
                cpu_norm_mrope_f64(ref, qsa_qln, kEps, kRot, kTheta, p3);
                const float* got = qqg + (size_t(t) * kIH + h) * kID;
                for (uint32_t d = 0; d < kID; ++d) max_qq = std::max(max_qq, std::fabs(float(ref[d]) - got[d]));
            }
        }
        for (uint32_t blk : {1u, 2u}) {
            const uint32_t first = blk * kCR;
            std::vector<double> ref(kID, 0.0);
            for (uint32_t r = 0; r < kCR; ++r) {
                const uint32_t row = first + r;
                const float* ksrc = (row >= kPos)
                    ? (qsa_proj.data() + size_t(row - kPos) * ((kIH + 1u) * kID) + size_t(kIH) * kID)
                    : (qsa_ring_init.data() + size_t(row) * kID);
                for (uint32_t d = 0; d < kID; ++d) ref[d] += ksrc[d];
            }
            for (uint32_t d = 0; d < kID; ++d) ref[d] /= double(kCR);
            const int32_t* p3_first = pos3d_full.data() + (kPrefix + int32_t(first) - int32_t(kPos)) * 3u;
            cpu_norm_mrope_f64(ref, qsa_kln, kEps, kRot, kTheta, p3_first);
            const float* got = bkg + size_t(blk) * kID;
            for (uint32_t d = 0; d < kID; ++d) max_bk = std::max(max_bk, std::fabs(float(ref[d]) - got[d]));
        }
        check(max_q < 1e-4f && max_k < 5e-3f && max_qq < 1e-4f && max_bk < 1e-4f,
              "q4d_attn_prep_3d_mrope_cross_chunk_vs_fp64",
              "q=" + std::to_string(max_q) + ", k=" + std::to_string(max_k) +
              ", qq=" + std::to_string(max_qq) + ", bk=" + std::to_string(max_bk));

        bool q4d_bit_exact = true;
        for (int32_t delta : {0, kNegDelta}) {
            id<MTLBuffer> bp = (delta == 0) ? b_p3d_1d_0 : b_p3d_1d_neg;
            const int32_t zero_p[3] = {0, 0, 0};
            const int32_t p1d_4[3] = {4 + delta, 4 + delta, 4 + delta};
            PrepOut o1 = run_prep(false, delta, nil, zero_p, false);
            PrepOut oa = run_prep(true,  delta, bp,  p1d_4,  true);
            if (std::memcmp([o1.q  contents], [oa.q  contents], [o1.q  length]) != 0 ||
                std::memcmp([o1.kc contents], [oa.kc contents], [o1.kc length]) != 0 ||
                std::memcmp([o1.qq contents], [oa.qq contents], [o1.qq length]) != 0 ||
                std::memcmp([o1.bk contents], [oa.bk contents], [o1.bk length]) != 0) {
                q4d_bit_exact = false;
            }
        }
        check(q4d_bit_exact, "q4d_attn_prep_1d_vs_3d_bit_identical_delta_0_and_neg");
    }
}

// ============================================================================
// 3. End-to-End Synthetic Qwen4Model Multimodal Integration & State Invariants
// ============================================================================
void build_synthetic_qwen4_model_dir(const fs::path& dir) {
    fs::create_directories(dir);
    constexpr uint32_t kD = 2048, kHC = 4, kR = 256;
    constexpr uint32_t kE = 64, kK = 4, kI = 128, kSI = 128;
    constexpr uint32_t kHk = 4, kHv = 8, kDk = 128, kDv = 128, kConv = 4;
    constexpr uint32_t kHq = 8, kHkv = 2, kDh = 256;
    constexpr uint32_t kIH = 4, kID = 128, kBudget = 16; // topk = 4 -> sparse QSA triggers at 20 tokens!
    constexpr uint32_t kVocab = 512, kImgTok = 500;
    constexpr uint32_t kC = 2u * kHk * kDk + kHv * kDv; // 2048

    const std::string cfg_json = R"({
  "model_type": "qwen4_moe",
  "image_token_id": 500,
  "quantization": {"group_size": 64, "bits": 4},
  "text_config": {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 2,
    "layer_types": ["linear_attention", "indexed_attention"],
    "hc_count": 4,
    "hc_lowrank": 256,
    "num_experts": 64,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "output_gate_type": "sigmoid",
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 16,
    "ple_layer_ids": [],
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": false,
    "eos_token_id": 511,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [11, 11, 10],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    }
  },
  "vision_config": {
    "depth": 2,
    "hidden_size": 144,
    "intermediate_size": 256,
    "num_heads": 2,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": []
  }
})";
    write_text_file(dir / "config.json", cfg_json);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    auto rand_bf16 = [&](size_t n, float mean = 0.0f, float sd = 0.03f) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(mean + nd(rng) * (sd / 0.03f));
        return v;
    };

    StWriter st;
    st.add_q4_matrix("model.embed_tokens", kVocab, kD, rng, 0.04f);
    st.add_q4_matrix("lm_head", kVocab, kD, rng, 0.03f);

    auto add_hc = [&](const std::string& pfx, bool is_final) {
        st.add_bf16(pfx + ".hc_norm.weight", {kHC * kD}, rand_bf16(size_t(kHC) * kD, 1.0f, 0.02f));
        const uint32_t dn_rows = is_final ? kR : (kR + kHC);
        st.add_q4_matrix(pfx + ".input_mix_weight_down", dn_rows, kHC * kD, rng, 0.01f);
        st.add_q4_matrix(pfx + ".input_mix_weight_up", kHC * kD, kR, rng, 0.01f);
    };
    add_hc("model.hyper_connection_mixer", true);

    for (int l = 0; l < 2; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        add_hc(p + ".attn_hyper_connection", false);
        add_hc(p + ".mlp_hyper_connection", false);

        // Sparse MoE
        const std::string mp = p + ".mlp";
        st.add_bf16(mp + ".gate.weight", {kE, kD}, rand_bf16(size_t(kE) * kD, 0.0f, 0.03f));
        st.add_q4_moe_tensor(mp + ".switch_mlp.gate_proj", kE, kI, kD, rng);
        st.add_q4_moe_tensor(mp + ".switch_mlp.up_proj",   kE, kI, kD, rng);
        st.add_q4_moe_tensor(mp + ".switch_mlp.down_proj", kE, kD, kI, rng);
        st.add_q4_matrix(mp + ".shared_expert.gate_proj", kSI, kD, rng);
        st.add_q4_matrix(mp + ".shared_expert.up_proj",   kSI, kD, rng);
        st.add_q4_matrix(mp + ".shared_expert.down_proj", kD, kSI, rng);
        st.add_q4_matrix(mp + ".shared_expert_gate", 1, kD, rng);

        if (l == 0) {
            // GatedDeltaNet
            const std::string gp = p + ".linear_attn";
            st.add_q4_matrix(gp + ".in_proj_qkv", kC, kD, rng);
            st.add_q4_matrix(gp + ".in_proj_z",   kHv * kDv, kD, rng);
            st.add_q4_matrix(gp + ".in_proj_a",   kHv, kD, rng);
            st.add_q4_matrix(gp + ".in_proj_b",   kHv, kD, rng);
            st.add_q4_matrix(gp + ".out_proj",    kD, kHv * kDv, rng);
            st.add_bf16(gp + ".conv1d.weight", {kC, kConv, 1}, rand_bf16(size_t(kC) * kConv, 0.0f, 0.05f));
            st.add_bf16(gp + ".A_log",         {kHv}, rand_bf16(kHv, -1.0f, 0.2f));
            st.add_bf16(gp + ".dt_bias",       {kHv}, rand_bf16(kHv, 0.0f, 0.1f));
            st.add_bf16(gp + ".norm.weight",   {kDv}, rand_bf16(kDv, 1.0f, 0.02f));
        } else {
            // QSA Indexed Attention
            const std::string ap = p + ".self_attn";
            st.add_q4_matrix(ap + ".q_proj", 2u * kHq * kDh, kD, rng);
            st.add_q4_matrix(ap + ".k_proj", kHkv * kDh, kD, rng);
            st.add_q4_matrix(ap + ".v_proj", kHkv * kDh, kD, rng);
            st.add_q4_matrix(ap + ".o_proj", kD, kHq * kDh, rng);
            st.add_bf16(ap + ".q_norm.weight", {kDh}, rand_bf16(kDh, 1.0f, 0.02f));
            st.add_bf16(ap + ".k_norm.weight", {kDh}, rand_bf16(kDh, 1.0f, 0.02f));
            st.add_q4_matrix(ap + ".indexer.index_qk_proj", (kIH + 1u) * kID, kD, rng);
            st.add_bf16(ap + ".indexer.q_layernorm.weight", {kID}, rand_bf16(kID, 1.0f, 0.02f));
            st.add_bf16(ap + ".indexer.k_layernorm.weight", {kID}, rand_bf16(kID, 1.0f, 0.02f));
        }
    }
    st.write_to(dir / "model-00001-of-00002.safetensors");

    StWriter st_vis;
    append_synthetic_vit_weights(st_vis, "model.vision_tower.", /*flatten_2d_ncthw=*/true, 9999u);
    st_vis.write_to(dir / "model-00002-of-00002.safetensors");

    // Write model.safetensors.index.json mapping both text and vision shards (so text load skips shard 2!).
    std::ostringstream idx;
    idx << "{\"metadata\":{},\"weight_map\":{";
    bool first = true;
    for (const auto& e : st.entries) {
        if (!first) idx << ",";
        first = false;
        idx << "\"" << e.name << "\":\"model-00001-of-00002.safetensors\"";
    }
    for (const auto& e : st_vis.entries) {
        if (!first) idx << ",";
        first = false;
        idx << "\"" << e.name << "\":\"model-00002-of-00002.safetensors\"";
    }
    idx << "}}";
    write_text_file(dir / "model.safetensors.index.json", idx.str());

    (void)kK; (void)kBudget; (void)kImgTok;
}

void test_synthetic_qwen4_multimodal_e2e(mi::MetalContext& ctx) {
    std::printf("\n[3] Synthetic Qwen4Model multimodal scatter, multi-chunk parity, QSA tail, snapshots, rewind_to & MICACHE3\n");
    ::setenv("MOMETAL_NO_TILE_CACHE", "1", 1);

    const fs::path tmp_root = fs::temp_directory_path() / ("mometal_q4vis_e2e_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    const fs::path model_dir = tmp_root / "model";
    build_synthetic_qwen4_model_dir(model_dir);

    mi::Qwen4Model m(ctx, model_dir.string(), /*max_seq_len=*/512, /*ane=*/{}, /*mtp_dir=*/"off",
                     /*mtp_depth=*/0, /*enable_pld=*/false, /*kv_bits=*/16, /*dflash_dir=*/"off");

    check(m.has_vision() && m.image_token_id() == 500, "qwen4_has_vision_and_image_token_id");

    // Build two distinct synthetic EncodedImages (grid 4x6 -> 6 tokens; grid 4x4 -> 4 tokens) with large-enough
    // embeddings so visual scatter clearly changes the hidden state vs text-only embed_tokens(500).
    auto make_synth_img = [](int gh, int gw, uint64_t hash, uint32_t seed) {
        mi::EncodedImage img;
        img.content_hash = hash;
        img.grid_t = 1;
        img.grid_h = gh;
        img.grid_w = gw;
        const size_t n = static_cast<size_t>(img.num_tokens()) * 2048u;
        auto vec = std::make_shared<std::vector<float>>(n);
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.8f);
        for (float& x : *vec) x = nd(rng);
        img.embeddings_shared = std::move(vec);
        return img;
    };
    const mi::EncodedImage img1 = make_synth_img(4, 6, 0x1111222233334444ull, 101u); // 6 tokens (max dim 3 -> delta -3)
    const mi::EncodedImage img2 = make_synth_img(4, 4, 0x5555666677778888ull, 202u); // 4 tokens (max dim 2 -> delta -2)

    // Prompt: 3 text + 6 img1 + 5 text + 4 img2 + 1 text = 19 tokens (note: ends at pos=19, 19 % 4 == 3,
    // wait: use 2 text after img2 -> 20 tokens? No, use 1 text after img2 -> pos=19 so token 17 (img2) is in
    // incomplete QSA block [16, 17, 18, 19] when decoding token 19 -> tests pos3d_tail_has_3d across decode!).
    std::vector<int> prompt = {10, 20, 30,
                               500, 500, 500, 500, 500, 500,
                               40, 41, 42, 43, 44,
                               500, 500, 500, 500,
                               55};
    const std::vector<int> dec_toks = {60, 61, 62, 63, 64, 65}; // pushes pos from 19 -> 25 (triggers sparse QSA at pos>=20!)
    const int V = m.info().vocab_size;

    // A. Text-only forward on the same token IDs (no vision scatter), plus text-only chunk=8 baseline.
    int am_txt = -1;
    const float* lg_txt_ptr = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am_txt);
    std::vector<float> lg_txt(lg_txt_ptr, lg_txt_ptr + V);
    ::setenv("MOMETAL_QWEN4_CHUNK", "8", 1);
    m.reset();
    const float* lg_txt_c8 = m.forward(prompt.data(), static_cast<int>(prompt.size()));
    float txt_c8_diff = 0.0f;
    for (int i = 0; i < V; ++i) txt_c8_diff = std::max(txt_c8_diff, std::fabs(lg_txt[i] - lg_txt_c8[i]));
    ::unsetenv("MOMETAL_QWEN4_CHUNK");
    std::printf("  INFO  text_only_chunk8_baseline_diff = %.6f\n", txt_c8_diff);

    // B. Single-chunk forward_multimodal + decode steps.
    m.reset();
    int am_mm = -1;
    const float* lg_mm_ptr = m.forward_multimodal(prompt.data(), static_cast<int>(prompt.size()), {img1, img2}, &am_mm);
    std::vector<float> lg_mm(lg_mm_ptr, lg_mm_ptr + V);

    float diff_vs_txt = 0.0f;
    bool mm_finite = true;
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(lg_mm[static_cast<size_t>(i)])) mm_finite = false;
        diff_vs_txt = std::max(diff_vs_txt, std::fabs(lg_mm[static_cast<size_t>(i)] - lg_txt[static_cast<size_t>(i)]));
    }
    check(mm_finite && m.position() == static_cast<int>(prompt.size()) && diff_vs_txt > 1e-2f,
          "qwen4_multimodal_scatter_changes_logits",
          "pos=" + std::to_string(m.position()) + ", max_diff_vs_text=" + std::to_string(diff_vs_txt));

    // Also run decode tokens 1-by-1 across the QSA block boundary [16..19] and into sparse QSA (>=20).
    std::vector<float> lg_dec_ref(V);
    int am_dec_ref = -1;
    for (int t : dec_toks) {
        const float* p = m.forward(&t, 1, &am_dec_ref);
        std::memcpy(lg_dec_ref.data(), p, size_t(V) * 4u);
    }

    // C1. Same-kernel-path multi-chunk parity (`MOMETAL_QWEN4_CHUNK=10`: chunks [0..9) M=9 and [9..19) M=10,
    // both on the M>8 prefill path, crossing image + QSA 4-token block boundaries).
    ::setenv("MOMETAL_QWEN4_CHUNK", "10", 1);
    m.reset();
    int am_mm_c10 = -1;
    const float* lg_mc10_ptr = m.forward_multimodal(prompt.data(), static_cast<int>(prompt.size()), {img1, img2}, &am_mm_c10);
    std::vector<float> lg_mc10(lg_mc10_ptr, lg_mc10_ptr + V);
    std::vector<float> lg_dec_c10(V);
    int am_dec_c10 = -1;
    for (int t : dec_toks) {
        const float* p = m.forward(&t, 1, &am_dec_c10);
        std::memcpy(lg_dec_c10.data(), p, size_t(V) * 4u);
    }
    ::unsetenv("MOMETAL_QWEN4_CHUNK");
    float c10_prompt_diff = 0.0f, c10_dec_diff = 0.0f;
    for (int i = 0; i < V; ++i) {
        c10_prompt_diff = std::max(c10_prompt_diff, std::fabs(lg_mm[i] - lg_mc10[i]));
        c10_dec_diff = std::max(c10_dec_diff, std::fabs(lg_dec_ref[i] - lg_dec_c10[i]));
    }
    check(am_mm_c10 == am_mm && c10_prompt_diff < std::max(2e-2f, txt_c8_diff * 1.5f) &&
          am_dec_c10 == am_dec_ref && c10_dec_diff < std::max(2e-2f, txt_c8_diff * 1.5f),
          "qwen4_multimodal_multichunk_prefill_parity",
          "prompt_diff=" + std::to_string(c10_prompt_diff) + ", dec_diff=" + std::to_string(c10_dec_diff) +
          ", txt_c8_baseline=" + std::to_string(txt_c8_diff));

    // C2. Cross-path multi-chunk parity (`MOMETAL_QWEN4_CHUNK=8`: chunks [0..9) M=9, [9..18) M=9, [18..19) M=1 decode
    // with 3D M-RoPE on the fused decode path!) vs single-chunk prefill.
    ::setenv("MOMETAL_QWEN4_CHUNK", "8", 1);
    m.reset();
    int am_mm_chunked = -1;
    const float* lg_mc_ptr = m.forward_multimodal(prompt.data(), static_cast<int>(prompt.size()), {img1, img2}, &am_mm_chunked);
    std::vector<float> lg_mc(lg_mc_ptr, lg_mc_ptr + V);
    std::vector<float> lg_dec_chunked(V);
    int am_dec_chunked = -1;
    for (int t : dec_toks) {
        const float* p = m.forward(&t, 1, &am_dec_chunked);
        std::memcpy(lg_dec_chunked.data(), p, size_t(V) * 4u);
    }
    ::unsetenv("MOMETAL_QWEN4_CHUNK");

    float chunk_prompt_diff = 0.0f, chunk_dec_diff = 0.0f;
    for (int i = 0; i < V; ++i) {
        chunk_prompt_diff = std::max(chunk_prompt_diff, std::fabs(lg_mm[i] - lg_mc[i]));
        chunk_dec_diff = std::max(chunk_dec_diff, std::fabs(lg_dec_ref[i] - lg_dec_chunked[i]));
    }
    check(am_mm_chunked == am_mm && chunk_prompt_diff < std::max(5e-2f, txt_c8_diff * 2.0f) &&
          am_dec_chunked == am_dec_ref && chunk_dec_diff < std::max(5e-2f, txt_c8_diff * 2.0f),
          "qwen4_multimodal_multichunk_and_qsa_tail_parity",
          "prompt_diff=" + std::to_string(chunk_prompt_diff) + ", dec_diff=" + std::to_string(chunk_dec_diff) +
          ", txt_c8_baseline=" + std::to_string(txt_c8_diff));

    // D. Multimodal RAM snapshot, mismatch rejection, rewind_to, and MICACHE3 v2 disk round-trip!
    const std::vector<uint64_t> img_hashes = {img1.content_hash, img2.content_hash};
    m.reset();
    m.forward_multimodal(prompt.data(), static_cast<int>(prompt.size()), {img1, img2});
    check(m.save_ram_snapshot(prompt, img_hashes), "qwen4_multimodal_save_ram_snapshot");

    // Save MICACHE3 right at pos=19 (where pos3d_tail_has_3d == true -> exercises v2 pos3d_tail persistence!).
    const fs::path cache_v2 = tmp_root / "mm_v2.micache";
    check(m.save_state_to_file(cache_v2.string(), prompt, img_hashes), "qwen4_multimodal_save_micache_v2");
    m.wait_pending_save();

    // Advance by 4 tokens, then test rewind_to invariants.
    m.forward(dec_toks.data(), 4);
    check(m.position() == static_cast<int>(prompt.size()) + 4, "qwen4_advance_after_mm_snap");
    check(!m.rewind_to(static_cast<int>(prompt.size()) + 2), "qwen4_rewind_refuses_unsnapshotted_pos");
    check(m.position() == static_cast<int>(prompt.size()) + 4, "qwen4_rewind_refusal_preserves_pos");
    check(!m.rewind_to(5), "qwen4_rewind_refuses_mid_image_span");
    check(m.rewind_to(static_cast<int>(prompt.size())), "qwen4_rewind_to_mm_snapshot_succeeds");
    check(m.position() == static_cast<int>(prompt.size()), "qwen4_position_restored_after_rewind");

    // Continue decoding after rewind_to and compare against reference!
    std::vector<float> lg_after_rw(V);
    int am_after_rw = -1;
    for (int t : dec_toks) {
        const float* p = m.forward(&t, 1, &am_after_rw);
        std::memcpy(lg_after_rw.data(), p, size_t(V) * 4u);
    }
    float rw_diff = 0.0f;
    for (int i = 0; i < V; ++i) rw_diff = std::max(rw_diff, std::fabs(lg_dec_ref[i] - lg_after_rw[i]));
    check(am_after_rw == am_dec_ref && rw_diff < 1e-4f, "qwen4_multimodal_rewind_logit_parity",
          "max_diff=" + std::to_string(rw_diff));

    // Check RAM snapshot restore rejects mismatched image hashes and accepts matching hashes.
    std::vector<int> extended = prompt;
    extended.push_back(dec_toks[0]);
    std::vector<int> out_toks;
    std::vector<uint64_t> out_imgs;
    const int bad_hit = m.restore_best_ram_snapshot(extended, out_toks, {0xDEADBEEFull, img2.content_hash}, &out_imgs);
    const int good_hit = m.restore_best_ram_snapshot(extended, out_toks, img_hashes, &out_imgs);
    check(bad_hit == 0 && good_hit == static_cast<int>(prompt.size()) && out_imgs == img_hashes,
          "qwen4_multimodal_ram_snapshot_hash_isolation");

    // Test MICACHE3 v2 reload (from clean reset state) and verify exact post-load decode parity!
    check(m.rewind_to(0) && m.position() == 0, "qwen4_rewind_to_0_resets_cleanly");
    std::vector<int> loaded_toks;
    std::vector<uint64_t> loaded_imgs;
    check(m.load_state_from_file(cache_v2.string(), loaded_toks, loaded_imgs) &&
          loaded_toks == prompt && loaded_imgs == img_hashes && m.position() == static_cast<int>(prompt.size()),
          "qwen4_multimodal_load_micache_v2");
    std::vector<float> lg_after_disk(V);
    int am_after_disk = -1;
    for (int t : dec_toks) {
        const float* p = m.forward(&t, 1, &am_after_disk);
        std::memcpy(lg_after_disk.data(), p, size_t(V) * 4u);
    }
    float disk_diff = 0.0f;
    for (int i = 0; i < V; ++i) disk_diff = std::max(disk_diff, std::fabs(lg_dec_ref[i] - lg_after_disk[i]));
    check(am_after_disk == am_dec_ref && disk_diff < 1e-4f, "qwen4_multimodal_micache_v2_post_load_parity",
          "max_diff=" + std::to_string(disk_diff));

    // Also test real `encode_image_url` on the synthetic model's lazy vision tower via a base64 PNG data URI!
    const std::vector<uint8_t> png = make_test_png(32, 32, 7);
    auto to_b64 = [](const std::vector<uint8_t>& d) {
        static constexpr char kT[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string s;
        for (size_t i = 0; i < d.size(); i += 3u) {
            const uint32_t v = (uint32_t(d[i]) << 16) |
                               ((i + 1u < d.size() ? uint32_t(d[i + 1u]) : 0u) << 8) |
                               (i + 2u < d.size() ? uint32_t(d[i + 2u]) : 0u);
            s.push_back(kT[(v >> 18) & 63u]);
            s.push_back(kT[(v >> 12) & 63u]);
            s.push_back((i + 1u < d.size()) ? kT[(v >> 6) & 63u] : '=');
            s.push_back((i + 2u < d.size()) ? kT[v & 63u] : '=');
        }
        return s;
    };
    const std::string data_uri = "data:image/png;base64," + to_b64(png);
    const int cnt = m.count_image_tokens_url(data_uri);
    const mi::EncodedImage enc_png = m.encode_image_url(data_uri);
    check(cnt == enc_png.num_tokens() && enc_png.num_tokens() == 64 && enc_png.embeddings_size() == 64u * 2048u,
          "qwen4_encode_image_url_data_uri");

    fs::remove_all(tmp_root, ec);
}

} // namespace

int main() {
    std::printf("=== Qwen4 Vision & 3D M-RoPE Test Suite ===\n");
    try {
        mi::MetalContext ctx;
        test_vision_tower_detection_and_parity(ctx);
        test_mrope_all_kernels_parity(ctx);
        test_synthetic_qwen4_multimodal_e2e(ctx);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", ex.what());
        return 1;
    }
    std::printf("\n=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
