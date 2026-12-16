// Qwen4-35B-A3B end-to-end harness: runs the full model on reference prompts and writes the engine's outputs to files,
// for comparison with mlx-lm's reference dump. Not a ctest: it loads the whole model.
//
//   qwen4_e2e [--ane PACK_DIR [--ane-min N]] [--dflash DFLASH_DIR] MODEL_DIR OUT_DIR REF_DIR PROMPT...
//
// --ane runs prefill with the dense projections on the Neural Engine (Qwen4AneConfig, packs from mometal build-ane), for
// forward calls of at least N tokens (default 640). --dflash loads the DFlash 2 drafter.
//
// REF_DIR/PROMPT holds prefill_tokens.i32 and decode_inputs.i32 (int32, little-endian), as the reference dump writes
// them. For each PROMPT it writes into OUT_DIR/PROMPT:
//   prefill/f0_argmax.i32   int32 [n]        prefill argmax of every position  (MOMETAL_QWEN4_DUMP hook, see qwen4_forward.mm)
//   prefill/f0_logits.f32   float32 [64, V]  prefill logits of the last 64 positions (MOMETAL_QWEN4_DUMP_LAST changes 64)
//   prefill/f0_L<i>.f32     float32 [n, HC, D]  h after layer i, only with MOMETAL_QWEN4_DUMP_LAYERS=1
//   decode_tf_logits.f32    float32 [S, V]   the S decode steps after the prefill, fed the reference's decode inputs
//   decode_tf_argmax.i32    int32 [S]        their argmax
//   greedy.i32              int32 [S + 1]    free greedy decode after a fresh prefill: the prefill argmax, then S steps
//   timing.txt              prefill and decode wall times
#import <Foundation/Foundation.h>

#include "metal_ctx.hpp"
#include "qwen4.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int> read_i32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize n = f.tellg();
    if (n <= 0 || n % 4 != 0) throw std::runtime_error("bad int32 file " + path);
    std::vector<int> v(static_cast<size_t>(n / 4));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

void write_raw(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!f) throw std::runtime_error("cannot write " + path);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    mi::Qwen4AneConfig ane;
    std::string dflash = "off";
    int kv_bits = 8;
    while (argc > 2 && (std::string(argv[1]) == "--ane" || std::string(argv[1]) == "--ane-min" ||
                        std::string(argv[1]) == "--dflash" || std::string(argv[1]) == "--kv-bits")) {
        if (std::string(argv[1]) == "--ane") ane.dir = argv[2];
        else if (std::string(argv[1]) == "--dflash") dflash = argv[2];
        else if (std::string(argv[1]) == "--kv-bits") kv_bits = std::atoi(argv[2]);
        else ane.min_tokens = std::atoi(argv[2]);
        argv += 2;
        argc -= 2;
    }
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s [--ane PACK_DIR [--ane-min N]] [--dflash DFLASH_DIR] [--kv-bits 16|8|4] MODEL_DIR OUT_DIR REF_DIR PROMPT...\n", argv[0]);
        return 2;
    }
    try {
        @autoreleasepool {
            const std::string model_dir = argv[1], out_dir = argv[2], ref_dir = argv[3];
            mi::MetalContext ctx;
            mi::Qwen4Model model(ctx, model_dir, mi::Qwen4Model::kDefaultMaxContext, ane, "off", 0, true, kv_bits, dflash);
            if (dflash != "off" && !model.has_mtp()) throw std::runtime_error("DFlash drafter did not load from " + dflash);
            const int V = model.info().vocab_size;
            std::fprintf(stderr, "[qwen4_e2e] model loaded in %.0f ms\n", model.info().load_time_ms);
            for (int a = 4; a < argc; ++a) {
                const std::string name = argv[a], od = out_dir + "/" + name;
                std::filesystem::create_directories(od + "/prefill");
                const std::vector<int> prompt = read_i32(ref_dir + "/" + name + "/prefill_tokens.i32");
                const std::vector<int> dec_in = read_i32(ref_dir + "/" + name + "/decode_inputs.i32");
                const int S = static_cast<int>(dec_in.size());

                // Prefill with the dump hook, then teacher-forced decode.
                model.reset();
                setenv("MOMETAL_QWEN4_DUMP", (od + "/prefill").c_str(), 1);
                auto t0 = std::chrono::steady_clock::now();
                int am = -1;
                model.forward(prompt.data(), static_cast<int>(prompt.size()), &am);
                const double dump_prefill_ms = ms_since(t0);
                unsetenv("MOMETAL_QWEN4_DUMP");
                std::vector<float> tf_logits(static_cast<size_t>(S) * V);
                std::vector<int> tf_argmax(static_cast<size_t>(S));
                for (int s = 0; s < S; ++s) {
                    const float* lg = model.forward(&dec_in[static_cast<size_t>(s)], 1, &tf_argmax[static_cast<size_t>(s)]);
                    std::copy(lg, lg + V, tf_logits.begin() + static_cast<ptrdiff_t>(s) * V);
                }
                write_raw(od + "/decode_tf_logits.f32", tf_logits.data(), tf_logits.size() * 4);
                write_raw(od + "/decode_tf_argmax.i32", tf_argmax.data(), tf_argmax.size() * 4);

                // Free greedy decode after a fresh prefill (no dump).
                model.reset();
                t0 = std::chrono::steady_clock::now();
                int tok = -1;
                model.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                const double prefill_ms = ms_since(t0);
                std::vector<int> greedy{tok};
                t0 = std::chrono::steady_clock::now();
                for (int s = 0; s < S; ++s) greedy.push_back(tok = model.forward_greedy(tok));
                const double decode_ms = ms_since(t0);
                write_raw(od + "/greedy.i32", greedy.data(), greedy.size() * 4);
                std::ofstream t(od + "/timing.txt");
                t << "prompt_tokens " << prompt.size() << "\nprefill_ms " << prefill_ms << "\nprefill_with_dump_ms " << dump_prefill_ms
                  << "\ndecode_steps " << S << "\ndecode_ms " << decode_ms << "\n";
                std::fprintf(stderr, "[qwen4_e2e] %s: %zu tokens, prefill %.0f ms, %d decode steps %.0f ms; greedy", name.c_str(),
                             prompt.size(), prefill_ms, S, decode_ms);
                for (int g : greedy) std::fprintf(stderr, " %d", g);
                std::fprintf(stderr, "\n");
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4_e2e: %s\n", e.what());
        return 1;
    }
    return 0;
}
