// CLI flag definitions, usage printer, strict numeric parsers, and argument validator.
#pragma once

#include "model_spec.hpp"
#include "runtime.hpp"
#include "sampler.hpp"
#include "version.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mi {

inline void print_version() {
    std::fprintf(stdout, "mometal %s (%s)\n", mometal_version(), mometal_git_hash());
}

inline void print_usage() {
    std::fprintf(stderr,
        "mometal - C++20/Metal/ANE inference engine for Apple Silicon\n\n"
        "Usage:\n"
        "  mometal serve     [<model>] [--model <dir|file.gguf|org/repo|alias>] [--host 127.0.0.1] [--port 8089] [options]\n"
        "  mometal run       [<model>] [--model <dir|file.gguf|org/repo|alias>] --prompt <text> [options]\n"
        "  mometal chat      [<model>] [--model <dir|file.gguf|org/repo|alias>] [options]\n"
        "  mometal bench     [<model>] [--model <dir|file.gguf|org/repo|alias>] [--prompt-tokens N] [--gen-tokens N] [--concurrency N] [--shared-prefix K] [options]\n"
        "  mometal verify    [<model>] [--model <dir|file.gguf|org/repo|alias>] --tokens 1,2,3 [--top 10]\n"
        "  mometal eval-ppl  [<model>] [--model <dir|file.gguf|org/repo|alias>] --tokens-file <path> [--prefix-len 256] [--eval-score-tokens N] [--full-vocab-kl] [--compare-ane] [--save-ref <file> | --eval-ref <file>]\n"
        "  mometal build-ane [<model>] [--model <dir|file.gguf|org/repo|alias>] [--out <dir>] [--format auto|w8a8|f16|i8] [--ane-rows N] [--workers N]\n"
        "                    (Qwen4 input-projection packs; auto = w8a8 on M4+, f16 on M1-M3)\n"
        "  mometal pull      <org/repo|alias> [--revision REV] [--file NAME]\n"
        "                    (native zero-Python download into ~/.cache/huggingface/hub)\n"
        "  mometal transcribe <audio.wav> [--model cohere-transcribe-2-nano|cohere-transcribe-2|<dir>] [--language en|auto|...] [--mode clean|verbatim] [--json]\n"
        "  mometal doctor    [--json] [--memory-budget-mb N]\n"
        "  mometal cache     ls|rm [--cache-dir <dir>] [--all]\n"
        "  mometal triage    <model_dir|file.gguf> [--json]\n"
        "  mometal router    --route id=spec [--route ...] [--max-resident N] [--host 127.0.0.1] [--port 8089] [--cors-origin ORIGIN] [--api-key KEY]\n"
        "  mometal -V | --version | -h | --help\n\n"
        "Model specs:\n"
        "  Local safetensors/GGUF directory, single .gguf file, HuggingFace repo ID cached locally (org/repo), or alias (qwen4, qwen4-dflash, qwen3.8, qwen3.5-9b, qwen3.5-4b, cohere-transcribe-2-nano, cohere-transcribe-2).\n\n"
        "Options:\n"
        "  -m, --model SPEC       Model directory, single .gguf file, cached HuggingFace org/repo, or alias (also accepted positionally)\n"
        "  -p, --prompt TEXT      Prompt text (run)\n"
        "  -n, --max-tokens N     Max tokens to generate (default: 256)\n"
        "  --max-seq N            KV cache capacity for full-attention layers (default: min(131072, max_position_embeddings) on BlockGraphModel, 32768 on Qwen4, 8192 on Inkling 2; alias: --max-context)\n"
        "  --kv-bits N            Full-attention KV cache precision: 16|8|4 (default: 8)\n"
        "  --sparse-kv-budget N   Optional Quest query-aware block-sparse decode budget (0 = exact dense, e.g. 8192 or 12288)\n"
        "  --temp T               Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-k K              Top-k cutoff (default: 20)\n"
        "  --top-p P              Nucleus top-p (default: 0.95)\n"
        "  --presence-penalty P   Presence penalty (default: 0.0; CLI only, rejected in serve)\n"
        "  --seed N               RNG seed for stochastic sampling (default: 42)\n"
        "  --effort LEVEL         Reasoning effort: none|minimal|low|medium|high|xhigh|max (default: none)\n"
        "  --system TEXT          System prompt\n"
        "  --raw                  Skip chat template, tokenize prompt directly\n"
        "  --synthetic            Use uniform random token IDs as the bench prompt\n"
        "  -c, --concurrency N    Bench: number of concurrent batched decode streams (default: 1)\n"
        "  --shared-prefix K      Bench: shared COW prefix length across concurrent streams (0 = independent, or up to --prompt-tokens)\n"
        "  --mtp MODE             Inkling2 MTP speculative decoding: auto|off|<path> (default: auto; not supported on BlockPlan models)\n"
        "  --mtp-depth N          Inkling2 MTP speculative draft tokens per round (default: auto [3 Inkling2])\n"
        "  --dflash [DIR]         DFlash 2 speculative drafter: auto|off|<dir> (default: auto)\n"
        "  --no-dflash            Disable DFlash 2 speculative drafter\n"
        "  --loop [DIR]           Qwen4 recurrent-depth loop adapter: auto|off|<dir> (default: off)\n"
        "  --no-loop              Disable Qwen4 recurrent-depth loop adapter\n"
        "  --loop-depth N         Qwen4 loop passes T (default: adapter default, e.g. 3; 1 disables looping)\n"
        "  --loop-cd-omega F      Qwen4 LoopCD-Hidden extrapolation weight (default: adapter default, e.g. 0.15)\n"
        "  --loop-cd-ref MODE     Qwen4 LoopCD reference pass: first|prev (default: adapter default)\n"
        "  --edit PATH            Qwen4 runtime rank-r output projection (e.g. edit.safetensors, exact FP32)\n"
        "  --edit-scale F         Override runtime edit projection strength s (default: value in safetensors)\n"
        "  --no-pld               Disable suffix-cache & Wide-DAG prompt-lookup speculative drafting\n"
        "  --suffix-dir DIR       Index source/text directory into suffix cache for speculative drafting (repeatable)\n"
        "  --ane-models DIR       ANE pack directory: auto|off|<dir> (default: auto; --ane-models off forces GPU-only)\n"
        "  --dyn-prec MODE        Dynamic-precision decode (Qwen4 MoE): off|hq|q4|fast (default: off)\n"
        "  --fast-lmhead MODE     Two-stage zero-cal lm_head: off|auto|slc_q2|slc_q4|hq_q2|hq_q4 (default: auto; --invariant forces off)\n"
        "  --qtip-moe MODE        Qwen4 Apple9 Zero-LUT QTIP-256st MoE: off|fisher_c|fisher_a|fisher_e|fisher_2|fisher_16g|fisher_w3|fisher_hq|r20|r25|r30|r35 (default: off)\n"
        "  --smc-particles N      Feynman-Kac Twisted SMC parallel worlds in run/bench: 0 (off) or 2..16 (default: 0)\n"
        "  --smc-beta B           Feynman-Kac SMC tempering twist exponent beta >= 0 (default: 1.5)\n"
        "  --smc-ess F            Feynman-Kac SMC ESS resampling threshold in [0, 1] (default: 0.5)\n"
        "  --ane-split MODE       Universal ANE-Split v2 (FWHT-W8A8): off|none|auto|N across all 20 quants (dense SwiGLU, GeGLU, and MoE shared experts; policy-auto default, disabled by --invariant)\n"
        "  --ane-tag TAG          Qwen4 ANE linear pack tag: auto|w8a8|f16|i8 (default: auto per chip gen)\n"
        "  --ane-rows N           ANE batch rows per dispatch: multiple of 16 in 64..512 (default: 256)\n"
        "  --cache-dir DIR        Enable disk-backed prefix/state cache in DIR\n"
        "  --max-disk-cache-gb N  Disk prefix cache size cap in GiB (default: 6; 0 = unlimited)\n"
        "  --min-cache-tokens N   Minimum prompt/turn tokens before saving a .micache checkpoint to SSD (default: 1024)\n"
        "  --model-name ID        Model ID reported by HTTP server (default: basename of --model; alias: --served-model-name)\n"
        "  --invariant            Disable approximate/async-split fast paths (FastLmHead and ANE-Split)\n"
        "  --route ID=SPEC        Router: register model route (repeatable)\n"
        "  --max-resident N       Router: max concurrent resident child model processes (default: 1)\n"
        "  --no-strip-attribution Keep x-anthropic-billing-header attribution blocks in Anthropic requests\n"
        "  --prefix-chunk N       eval-ppl: prefill prefix in fixed N-token chunks\n"
        "  --memory-budget-mb N   doctor: memory cap in MiB for the reference checkpoint fit table\n"
        "  --json                 Machine-readable JSON output (doctor, triage)\n"
        "  --cors-origin ORIGIN   Extra web origin allowed to call the server, or '*' for any (default: pages on this machine only)\n"
        "  --api-key KEY          Require 'Authorization: Bearer KEY' or 'x-api-key: KEY' on every request (default: $MOMETAL_API_KEY, else none)\n"
        "  --no-keep-warm         Disable periodic idle GPU/ANE keep-warm pings in serve mode\n"
        "  --stt SPEC             Enable built-in speech-to-text in serve mode: off|auto|<spec> (default: off; serves POST /v1/audio/transcriptions)\n"
        "  --language LANG        Speech-to-text language code for transcribe: en|de|fr|...|auto (default: en)\n"
        "  --mode MODE            Speech-to-text mode for transcribe: clean|verbatim (default: clean)\n"
        "  --no-nvfp4-act         Inkling2: skip NVFP4 activation rounding (faster, slight diff)\n"
        "  --allow-lossy-q4       Permit Q4 repacking for non-Q4 checkpoints when explicitly requested\n"
        "  --checked              Enable Checked Metal dispatch validation proxy\n"
        "  --dispatch-log PATH    Write Checked Metal dispatch tape JSON to PATH (implies --checked)\n"
    );
}

inline bool is_eos_token(int tok, const std::vector<int>& eos_ids) {
    for (int e : eos_ids) if (tok == e) return true;
    return false;
}

inline int parse_strict_int(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("Invalid integer for " + flag + ": empty");
    size_t pos = 0;
    int v = std::stoi(s, &pos);
    if (pos != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
    return v;
}

inline uint64_t parse_strict_u64(const std::string& s, const std::string& flag) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) {
        throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
    }
    size_t pos = 0;
    unsigned long long v = std::stoull(s, &pos);
    if (pos != s.size()) throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
    return static_cast<uint64_t>(v);
}

inline float parse_strict_float(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("Invalid float for " + flag + ": empty");
    size_t pos = 0;
    float v = std::stof(s, &pos);
    if (pos != s.size() || !std::isfinite(v)) throw std::runtime_error("Invalid float for " + flag + ": " + s);
    return v;
}

inline std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        if (b > a) out.push_back(parse_strict_int(item.substr(a, b - a), "--tokens"));
    }
    return out;
}

struct FullVocabKlResult {
    double kl = 0.0;
    double lse_ref = 0.0;
    double lse_cand = 0.0;
    double max_abs_logit_diff = 0.0;
    int argmax_ref = -1;
    int argmax_cand = -1;
};

// Exact full-vocabulary KL(P_ref || Q_cand) in FP64 over two FP32 logit rows of length V.
inline FullVocabKlResult compute_full_vocab_kl_f32(const float* ref_logits, const float* cand_logits, int V) {
    if (!ref_logits || !cand_logits || V <= 0) {
        throw std::runtime_error("compute_full_vocab_kl_f32: invalid logits pointer or vocab size");
    }
    float max_r = -std::numeric_limits<float>::infinity();
    float max_c = -std::numeric_limits<float>::infinity();
    int argmax_r = -1, argmax_c = -1;
    double max_abs = 0.0;
    for (int v = 0; v < V; ++v) {
        const float rv = ref_logits[v];
        const float cv = cand_logits[v];
        if (!std::isfinite(rv) || !std::isfinite(cv)) {
            throw std::runtime_error("compute_full_vocab_kl_f32: non-finite logit at vocab index " + std::to_string(v));
        }
        if (rv > max_r) { max_r = rv; argmax_r = v; }
        if (cv > max_c) { max_c = cv; argmax_c = v; }
        const double d = std::fabs(static_cast<double>(rv) - static_cast<double>(cv));
        if (d > max_abs) max_abs = d;
    }
    double sum_r = 0.0, sum_c = 0.0;
    for (int v = 0; v < V; ++v) {
        sum_r += std::exp(static_cast<double>(ref_logits[v]) - static_cast<double>(max_r));
        sum_c += std::exp(static_cast<double>(cand_logits[v]) - static_cast<double>(max_c));
    }
    const double lse_r = static_cast<double>(max_r) + std::log(sum_r);
    const double lse_c = static_cast<double>(max_c) + std::log(sum_c);
    if (!std::isfinite(lse_r) || !std::isfinite(lse_c)) {
        throw std::runtime_error("compute_full_vocab_kl_f32: non-finite log-sum-exp");
    }
    double kl = 0.0;
    for (int v = 0; v < V; ++v) {
        const double log_p = static_cast<double>(ref_logits[v]) - lse_r;
        const double log_q = static_cast<double>(cand_logits[v]) - lse_c;
        const double p = std::exp(log_p);
        if (p > 0.0) kl += p * (log_p - log_q);
    }
    if (!std::isfinite(kl)) {
        throw std::runtime_error("compute_full_vocab_kl_f32: non-finite KL divergence");
    }
    return FullVocabKlResult{std::max(0.0, kl), lse_r, lse_c, max_abs, argmax_r, argmax_c};
}

struct CliOptions {
    std::string cmd;
    std::string model_dir;
    std::string prompt;
    std::string system_prompt;
    std::string effort = "none";
    std::string host = "127.0.0.1";
    std::string tokens_csv;
    std::string tokens_file;
    std::string save_ref_path;
    std::string eval_ref_path;
    std::string mtp_dir = "auto";
    std::string dflash_dir = "auto";
    bool mtp_explicit = false;
    bool dflash_explicit = false;
    LoopAdapterOptions loop_opt;
    EditAdapterOptions edit_opt;
    std::string ane_models_dir = "auto";
    bool ane_unaligned = false;
    std::string vision_sock_path;
    std::string stt_model = "off";
    bool stt_explicit = false;
    std::string stt_audio_path;
    std::string stt_language = "en";
    std::string stt_mode = "clean";
    std::string dyn_prec_mode = "off";
    bool dyn_prec_explicit = false;
    std::string fast_lmhead_mode = "auto";
    bool fast_lmhead_explicit = false;
    std::string qtip_moe_mode = "off";
    bool qtip_moe_explicit = false;
    int smc_particles = 0; // 0 = off, 2..16 = Feynman-Kac Twisted SMC parallel worlds
    bool smc_particles_explicit = false;
    float smc_beta = 1.5f;
    bool smc_beta_explicit = false;
    double smc_ess = 0.5;
    int ane_split_inter = -2; // -2 = policy auto, -1 = forced auto, 0 = off, >0 = explicit width
    bool ane_split_explicit = false;
    std::string ane_tag = "auto";
    std::string ane_out_dir;
    std::string ane_format = "auto";
    int ane_rows = 256;
    bool ane_rows_explicit = false;
    int ane_workers = 0; // 0 = auto: hardware_concurrency clamped to 4..12, at most 4 for large layers
    std::string cache_dir;
    std::string model_name;
    std::string cors_origin;
    std::string api_key;
    bool enable_keep_warm = true;
    bool strip_attribution = true;
    int max_disk_cache_gb = 6;
    int min_disk_cache_tokens = 1024;
    std::vector<std::string> suffix_dirs;
    int mtp_depth = 0; // 0 = auto per arch (3 Inkling2)
    int port = 8089;
    int parent_pid = 0;
    int max_tokens = 256;
    // Defect #30 (NORTH_STAR.md 4.9): default context is 32,768 (covers 21k-25k agent prompts, backed by byte budget).
    int max_seq = 32768;
    bool max_seq_explicit = false;
    bool json_output = false;
    bool cache_rm_all = false;
    bool invariant_mode = false;
    std::vector<std::string> router_routes;
    int max_resident = 1;
    std::string self_exe_path = "mometal";
    std::string cache_subcmd;
    std::string pull_revision = "main";
    std::string pull_file_filter;
    uint64_t memory_budget_mb = 0;
    bool show_help = false;
    int kv_bits = 8;
    bool kv_bits_explicit = false;
    std::string explicit_penalty_flag;
    bool has_temp = false;
    bool has_top_k = false;
    bool has_top_p = false;
    bool has_seed = false;
    int sparse_kv_budget = 0;
    int prompt_tokens_bench = 128;
    bool prompt_tokens_bench_explicit = false;
    bool bench_synthetic = false;
    int gen_tokens_bench = 64;
    int bench_concurrency = 1;
    int bench_shared_prefix = 0;
    int top_verify = 10;
    int eval_prefix_len = 256;
    int eval_prefix_chunk = 0;
    int eval_score_tokens = 0; // 0 = score all remaining tokens in each passage
    bool eval_full_vocab_kl = false;
    bool eval_compare_ane = false;
    bool raw_prompt = false;
    bool exact_nvfp4_act = true;
    bool allow_lossy_q4 = false;
    bool enable_pld = true;
    bool checked_metal = false;
    std::string dispatch_log_path;
    SamplerConfig sc{0.0f, 20, 0.95f, 0.0f, 1.0f, 42};
    // Byte cap of the disk prefix cache, from --max-disk-cache-gb.
    uint64_t cache_max_bytes = 0;

    // Effective env overrides applied before load_model():
    // --invariant forces MOMETAL_FAST_LMHEAD=off; explicit flags override env; otherwise preserve user env.
    std::optional<std::string> resolved_fast_lmhead_env() const {
        if (invariant_mode) return std::string("off");
        if (fast_lmhead_explicit) return fast_lmhead_mode;
        if (!options::is_set(options::OptionId::FastLmHead)) return fast_lmhead_mode;
        return std::nullopt;
    }
    std::optional<std::string> resolved_qtip_moe_env() const {
        if (qtip_moe_explicit) return qtip_moe_mode;
        return std::nullopt;
    }
    int resolved_smc_particles() const {
        if (smc_particles_explicit) return smc_particles;
        if (auto env_p = options::get_int(options::OptionId::SmcParticles)) return *env_p;
        return smc_particles;
    }
    float resolved_smc_beta() const {
        if (smc_beta_explicit) return smc_beta;
        if (auto env_b = options::get_double(options::OptionId::SmcBeta)) return static_cast<float>(*env_b);
        return smc_beta;
    }

    bool parse_args(int argc, char** argv);
};

inline bool CliOptions::parse_args(int argc, char** argv) {
    if (cmd != "run" && cmd != "chat" && cmd != "bench" && cmd != "verify" &&
        cmd != "eval-ppl" && cmd != "serve" && cmd != "build-ane" && cmd != "pull" &&
        cmd != "transcribe" && cmd != "doctor" && cmd != "cache" && cmd != "triage" &&
        cmd != "router") {
        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return false;
    }

    try {
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "-h" || a == "--help") {
                show_help = true;
                print_usage();
                return true;
            }
            else if (a == "--model" || a == "-m") model_dir = next();
            else if (a == "--prompt" || a == "-p") prompt = next();
            else if (a == "--system") system_prompt = next();
            else if (a == "--max-tokens" || a == "-n") max_tokens = parse_strict_int(next(), a);
            else if (a == "--max-seq") { max_seq = parse_strict_int(next(), a); max_seq_explicit = true; }
            else if (a == "--kv-bits") { kv_bits = parse_strict_int(next(), a); kv_bits_explicit = true; }
            else if (a == "--allow-lossy-q4") allow_lossy_q4 = true;
            else if (a == "--temp") { sc.temperature = parse_strict_float(next(), a); has_temp = true; }
            else if (a == "--top-k") { sc.top_k = parse_strict_int(next(), a); has_top_k = true; }
            else if (a == "--top-p") { sc.top_p = parse_strict_float(next(), a); has_top_p = true; }
            else if (a == "--presence-penalty") { sc.presence_penalty = parse_strict_float(next(), a); explicit_penalty_flag = a; }
            else if (a == "--seed") { sc.seed = parse_strict_u64(next(), a); has_seed = true; }
            else if (a == "--effort") effort = next();
            else if (a == "--host") host = next();
            else if (a == "--port") port = parse_strict_int(next(), a);
            else if (a == "--parent-pid") parent_pid = parse_strict_int(next(), a);
            else if (a == "--tokens") tokens_csv = next();
            else if (a == "--tokens-file") tokens_file = next();
            else if (a == "--prefix-len") eval_prefix_len = parse_strict_int(next(), a);
            else if (a == "--prefix-chunk") eval_prefix_chunk = parse_strict_int(next(), a);
            else if (a == "--eval-score-tokens") eval_score_tokens = parse_strict_int(next(), a);
            else if (a == "--full-vocab-kl") eval_full_vocab_kl = true;
            else if (a == "--compare-ane") { eval_compare_ane = true; eval_full_vocab_kl = true; }
            else if (a == "--save-ref") save_ref_path = next();
            else if (a == "--eval-ref") eval_ref_path = next();
            else if (a == "--top") top_verify = parse_strict_int(next(), a);
            else if (a == "--prompt-tokens") { prompt_tokens_bench = parse_strict_int(next(), a); prompt_tokens_bench_explicit = true; }
            else if (a == "--gen-tokens") gen_tokens_bench = parse_strict_int(next(), a);
            else if (a == "--concurrency" || a == "-c") bench_concurrency = parse_strict_int(next(), a);
            else if (a == "--shared-prefix") bench_shared_prefix = parse_strict_int(next(), a);
            else if (a == "--synthetic") bench_synthetic = true;
            else if (a == "--mtp") { mtp_dir = next(); mtp_explicit = true; }
            else if (a == "--mtp-depth") mtp_depth = parse_strict_int(next(), a);
            else if (a == "--dflash") {
                if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                    dflash_dir = argv[++i];
                } else {
                    dflash_dir = "auto";
                }
                dflash_explicit = true;
            }
            else if (a == "--no-dflash") { dflash_dir = "off"; dflash_explicit = true; }
            else if (a == "--loop") {
                if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                    loop_opt.dir = argv[++i];
                } else {
                    loop_opt.dir = "auto";
                }
            }
            else if (a == "--no-loop") { loop_opt.dir = "off"; }
            else if (a == "--loop-depth") { loop_opt.depth = parse_strict_int(next(), a); }
            else if (a == "--loop-cd-omega") { loop_opt.cd_omega = parse_strict_float(next(), a); }
            else if (a == "--loop-cd-ref") { loop_opt.cd_ref = next(); }
            else if (a == "--edit") { edit_opt.path = next(); }
            else if (a == "--edit-scale") { edit_opt.scale = parse_strict_float(next(), a); }
            else if (a == "--no-pld") enable_pld = false;
            else if (a == "--ane-models") ane_models_dir = next();
            else if (a == "--ane-unaligned") ane_unaligned = true;
            else if (a == "--vision-sock") vision_sock_path = next();
            else if (a == "--stt" || a.rfind("--stt=", 0) == 0) {
                if (a == "--stt") {
                    if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                        stt_model = argv[++i];
                    } else {
                        stt_model = "auto";
                    }
                } else {
                    stt_model = a.substr(6);
                }
                stt_explicit = true;
            }
            else if (a == "--language" || a == "--lang") stt_language = next();
            else if (a == "--mode") stt_mode = next();
            else if (a == "--dyn-prec") {
                dyn_prec_mode = next();
                dyn_prec_explicit = true;
                if (dyn_prec_mode != "off" && dyn_prec_mode != "hq" && dyn_prec_mode != "q4" &&
                    dyn_prec_mode != "fast") {
                    throw std::runtime_error("Invalid --dyn-prec value: " + dyn_prec_mode + " (expected off, hq, q4, or fast)");
                }
            } else if (a.rfind("--dyn-prec=", 0) == 0) {
                dyn_prec_mode = a.substr(11);
                dyn_prec_explicit = true;
                if (dyn_prec_mode != "off" && dyn_prec_mode != "hq" && dyn_prec_mode != "q4" &&
                    dyn_prec_mode != "fast") {
                    throw std::runtime_error("Invalid --dyn-prec value: " + dyn_prec_mode + " (expected off, hq, q4, or fast)");
                }
            } else if (a == "--fast-lmhead" || a.rfind("--fast-lmhead=", 0) == 0) {
                fast_lmhead_mode = (a == "--fast-lmhead") ? next() : a.substr(14);
                fast_lmhead_explicit = true;
                if (fast_lmhead_mode != "off" && fast_lmhead_mode != "auto" &&
                    fast_lmhead_mode != "slc_q2" && fast_lmhead_mode != "slc_q4" &&
                    fast_lmhead_mode != "hq_q2" && fast_lmhead_mode != "hq_q4") {
                    throw std::runtime_error(
                        "Invalid --fast-lmhead value: " + fast_lmhead_mode +
                        " (expected off, auto, slc_q2, slc_q4, hq_q2, or hq_q4)");
                }
            } else if (a == "--qtip-moe" || a.rfind("--qtip-moe=", 0) == 0) {
                qtip_moe_mode = (a == "--qtip-moe") ? next() : a.substr(11);
                qtip_moe_explicit = true;
                if (qtip_moe_mode != "off" && qtip_moe_mode != "fisher_c" &&
                    qtip_moe_mode != "fisher_a" && qtip_moe_mode != "fisher_e" &&
                    qtip_moe_mode != "fisher_2" && qtip_moe_mode != "fisher_16g" &&
                    qtip_moe_mode != "fisher_w3" && qtip_moe_mode != "fisher_hq" &&
                    qtip_moe_mode != "r20" && qtip_moe_mode != "r25" &&
                    qtip_moe_mode != "r30" && qtip_moe_mode != "r35") {
                    throw std::runtime_error(
                        "Invalid --qtip-moe value: " + qtip_moe_mode +
                        " (expected off, fisher_c, fisher_a, fisher_e, fisher_2, fisher_16g, fisher_w3, fisher_hq, r20, r25, r30, or r35)");
                }
            } else if (a == "--smc-particles" || a.rfind("--smc-particles=", 0) == 0) {
                const std::string val = (a == "--smc-particles") ? next() : a.substr(16);
                smc_particles = parse_strict_int(val, "--smc-particles");
                smc_particles_explicit = true;
            } else if (a == "--smc-beta" || a.rfind("--smc-beta=", 0) == 0) {
                const std::string val = (a == "--smc-beta") ? next() : a.substr(11);
                smc_beta = parse_strict_float(val, "--smc-beta");
                smc_beta_explicit = true;
            } else if (a == "--smc-ess" || a.rfind("--smc-ess=", 0) == 0) {
                const std::string val = (a == "--smc-ess") ? next() : a.substr(10);
                smc_ess = static_cast<double>(parse_strict_float(val, "--smc-ess"));
            } else if (a == "--ane-split" || a.rfind("--ane-split=", 0) == 0) {
                std::string val = (a == "--ane-split") ? next() : a.substr(12);
                ane_split_explicit = true;
                if (val == "off" || val == "none" || val == "0") {
                    ane_split_inter = 0;
                } else if (val == "auto") {
                    ane_split_inter = -1;
                } else {
                    ane_split_inter = parse_strict_int(val, "--ane-split");
                    if (ane_split_inter < 64 || ane_split_inter > 32768 || (ane_split_inter % 64) != 0) {
                        throw std::runtime_error("Invalid --ane-split value: " + val + " (expected off, none, auto, or multiple of 64 in 64..32768)");
                    }
                }
            } else if (a == "--ane-tag" || a.rfind("--ane-tag=", 0) == 0) {
                ane_tag = (a == "--ane-tag") ? next() : a.substr(10);
                if (ane_tag != "auto" && ane_tag != "w8a8" && ane_tag != "f16" && ane_tag != "i8") {
                    throw std::runtime_error("Invalid --ane-tag value: " + ane_tag +
                                             " (expected auto, w8a8, f16, or i8)");
                }
            }
            else if (a == "--ane-rows") { ane_rows = parse_strict_int(next(), a); ane_rows_explicit = true; }
            else if (a == "--out") ane_out_dir = next();
            else if (a == "--format") ane_format = next();
            else if (a == "--workers") ane_workers = parse_strict_int(next(), a);
            else if (a == "--sparse-kv-budget") sparse_kv_budget = parse_strict_int(next(), a);
            else if (a == "--cache-dir") cache_dir = next();
            else if (a == "--max-disk-cache-gb") max_disk_cache_gb = parse_strict_int(next(), a);
            else if (a == "--min-cache-tokens") min_disk_cache_tokens = parse_strict_int(next(), a);
            else if (a == "--model-name" || a == "--served-model-name") model_name = next();
            else if (a == "--max-context") { max_seq = parse_strict_int(next(), a); max_seq_explicit = true; }
            else if (a == "--no-strip-attribution") strip_attribution = false;
            else if (a == "--cors-origin") cors_origin = next();
            else if (a == "--api-key") api_key = next();
            else if (a == "--no-keep-warm") enable_keep_warm = false;
            else if (a == "--suffix-dir") suffix_dirs.push_back(next());
            else if (a == "--raw") raw_prompt = true;
            else if (a == "--no-nvfp4-act") exact_nvfp4_act = false;
            else if (a == "--checked") checked_metal = true;
            else if (a == "--dispatch-log") { dispatch_log_path = next(); checked_metal = true; }
            else if (a == "--json") json_output = true;
            else if (a == "--all") cache_rm_all = true;
            else if (a == "--revision") pull_revision = next();
            else if (a == "--file") pull_file_filter = next();
            else if (a == "--invariant") invariant_mode = true;
            else if (a == "--route") router_routes.push_back(next());
            else if (a == "--max-resident") max_resident = parse_strict_int(next(), a);
            else if (a == "--memory-budget-mb") {
                memory_budget_mb = parse_strict_u64(next(), a);
                if (memory_budget_mb >= (1ull << 44u)) {
                    throw std::runtime_error("--memory-budget-mb out of range (must be < 17592186044416)");
                }
            }
            else if (cmd == "cache" && cache_subcmd.empty() && !a.empty() && a[0] != '-') {
                cache_subcmd = a;
            }
            else if (cmd == "transcribe" && stt_audio_path.empty() && !a.empty() && a[0] != '-') {
                stt_audio_path = a;
            }
            else if (cmd != "cache" && cmd != "doctor" && cmd != "router" && cmd != "transcribe" &&
                     model_dir.empty() && !a.empty() && a[0] != '-') {
                model_dir = a;
            }
            else {
                std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
                return false;
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Argument error: %s\n", ex.what());
        return false;
    }

    if (mtp_explicit && !dflash_explicit && mtp_dir != "off" && mtp_dir != "none") {
        dflash_dir = "off";
    }

    // NORTH_STAR.md 4.9: server-default sampling flags (--temp, --top-k, --top-p, --seed) fall back
    // after the request body; penalties never fall back and apply only when explicitly sent in a request.
    if (cmd == "serve" && !explicit_penalty_flag.empty()) {
        std::fprintf(stderr,
                     "Error: %s is not accepted by `mometal serve` (penalties never fall back; "
                     "send them explicitly in the HTTP request body).\n",
                     explicit_penalty_flag.c_str());
        return false;
    }

    if (cmd == "router") {
        if (router_routes.empty()) {
            std::fprintf(stderr, "Error: `mometal router` requires at least one --route id=spec.\n");
            return false;
        }
        if (port < 0 || port > 65535) {
            std::fprintf(stderr, "Error: --port must be in 0..65535 (got %d).\n", port);
            return false;
        }
        if (max_resident <= 0) {
            std::fprintf(stderr, "Error: --max-resident must be > 0 (got %d).\n", max_resident);
            return false;
        }
        if (cors_origin.find('\r') != std::string::npos || cors_origin.find('\n') != std::string::npos) {
            std::fprintf(stderr, "Error: --cors-origin must not contain CR or LF characters.\n");
            return false;
        }
        if (api_key.empty()) {
            if (auto env_key = options::get_string(options::OptionId::ApiKey)) api_key = *env_key;
        }
        if (api_key.empty() && host != "127.0.0.1" && host != "localhost" && host != "::1" && host != "[::1]") {
            std::fprintf(stderr, "Error: refusing to bind router on non-loopback host '%s' without --api-key.\n",
                         host.c_str());
            return false;
        }
        return true;
    }
    if (cmd == "doctor") {
        return true;
    }
    if (cmd == "pull") {
        if (model_dir.empty()) {
            std::fprintf(stderr, "Error: `mometal pull` requires <org/repo|alias> (e.g. `mometal pull qwen4`).\n");
            return false;
        }
        return true;
    }
    if (cmd == "transcribe") {
        if (stt_audio_path.empty()) {
            std::fprintf(stderr, "Error: `mometal transcribe` requires <audio.wav> (e.g. `mometal transcribe clip.wav`).\n");
            return false;
        }
        stt_audio_path = expand_tilde(stt_audio_path);
        if (stt_mode != "clean" && stt_mode != "verbatim") {
            std::fprintf(stderr, "Error: --mode must be 'clean' or 'verbatim' (got '%s').\n", stt_mode.c_str());
            return false;
        }
        if (max_tokens <= 0) max_tokens = 512;
        if (!model_dir.empty()) {
            try {
                model_dir = resolve_model_spec(model_dir, /*require_config=*/true);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "Error: %s\n", ex.what());
                return false;
            }
        }
        return true;
    }
    if (cmd == "triage") {
        if (model_dir.empty()) {
            std::fprintf(stderr, "Error: `mometal triage` requires <model_dir>.\n");
            return false;
        }
        model_dir = expand_tilde(model_dir);
        return true;
    }
    if (cmd == "cache") {
        if (cache_subcmd.empty()) cache_subcmd = "ls";
        if (cache_subcmd != "ls" && cache_subcmd != "rm") {
            std::fprintf(stderr, "Error: `mometal cache` expects `ls` or `rm` (got '%s').\n", cache_subcmd.c_str());
            return false;
        }
        if (!cache_dir.empty()) cache_dir = expand_tilde(cache_dir);
        return true;
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: model path, HuggingFace repo ID, or alias is required (e.g. `mometal serve qwen4` or `--model <dir>`).\n");
        return false;
    }
    try {
        model_dir = resolve_model_spec(model_dir, /*require_config=*/true);
        if (dflash_dir != "auto" && dflash_dir != "off" && dflash_dir != "none" && !dflash_dir.empty()) {
            dflash_dir = resolve_model_spec(dflash_dir, /*require_config=*/true);
        }
        if (loop_opt.dir != "auto" && loop_opt.dir != "off" && loop_opt.dir != "none" && !loop_opt.dir.empty()) {
            loop_opt.dir = resolve_model_spec(loop_opt.dir, /*require_config=*/false);
        }
        if (!edit_opt.path.empty()) edit_opt.path = expand_tilde(edit_opt.path);
        if (!cache_dir.empty()) cache_dir = expand_tilde(cache_dir);
        if (!mtp_dir.empty() && mtp_dir != "auto" && mtp_dir != "off" && mtp_dir != "none") {
            mtp_dir = expand_tilde(mtp_dir);
        }
        if (!ane_models_dir.empty() && ane_models_dir != "auto" && ane_models_dir != "off" && ane_models_dir != "none") {
            ane_models_dir = expand_tilde(ane_models_dir);
        }
        if (!ane_out_dir.empty()) ane_out_dir = expand_tilde(ane_out_dir);
        if (!tokens_file.empty()) tokens_file = expand_tilde(tokens_file);
        if (!save_ref_path.empty()) save_ref_path = expand_tilde(save_ref_path);
        if (!eval_ref_path.empty()) eval_ref_path = expand_tilde(eval_ref_path);
        for (auto& sd : suffix_dirs) sd = expand_tilde(sd);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error: %s\n", ex.what());
        return false;
    }
    if (max_seq <= 0) {
        std::fprintf(stderr, "Error: --max-seq must be > 0 (got %d).\n", max_seq);
        return false;
    }
    if (max_tokens < 0) {
        std::fprintf(stderr, "Error: --max-tokens must be >= 0 (got %d).\n", max_tokens);
        return false;
    }
    if (sc.temperature < 0.0f) {
        std::fprintf(stderr, "Error: --temp must be >= 0 (got %g).\n", sc.temperature);
        return false;
    }
    if (sc.top_k < 0) {
        std::fprintf(stderr, "Error: --top-k must be >= 0 (got %d).\n", sc.top_k);
        return false;
    }
    if (sc.top_p <= 0.0f || sc.top_p > 1.0f) {
        std::fprintf(stderr, "Error: --top-p must be in (0, 1] (got %g).\n", sc.top_p);
        return false;
    }
    if (mtp_depth < 0) {
        std::fprintf(stderr, "Error: --mtp-depth must be >= 0 (got %d).\n", mtp_depth);
        return false;
    }
    if (loop_opt.depth < 0) {
        std::fprintf(stderr, "Error: --loop-depth must be >= 0 (got %d).\n", loop_opt.depth);
        return false;
    }
    if (!std::isnan(loop_opt.cd_omega) && (!std::isfinite(loop_opt.cd_omega) || loop_opt.cd_omega < 0.0f)) {
        std::fprintf(stderr, "Error: --loop-cd-omega must be >= 0 (got %g).\n", loop_opt.cd_omega);
        return false;
    }
    if (!loop_opt.cd_ref.empty() && loop_opt.cd_ref != "first" && loop_opt.cd_ref != "prev") {
        std::fprintf(stderr, "Error: --loop-cd-ref must be 'first' or 'prev' (got '%s').\n",
                     loop_opt.cd_ref.c_str());
        return false;
    }
    if (kv_bits != 16 && kv_bits != 8 && kv_bits != 4) {
        std::fprintf(stderr, "Error: --kv-bits must be 16, 8, or 4 (got %d).\n", kv_bits);
        return false;
    }
    if (port < 0 || port > 65535) {
        std::fprintf(stderr, "Error: --port must be in 0..65535 (got %d).\n", port);
        return false;
    }
    if (parent_pid < 0) {
        std::fprintf(stderr, "Error: --parent-pid must be >= 0 (got %d).\n", parent_pid);
        return false;
    }
    if (top_verify <= 0) {
        std::fprintf(stderr, "Error: --top must be > 0 (got %d).\n", top_verify);
        return false;
    }
    if (prompt_tokens_bench <= 0 || gen_tokens_bench <= 0) {
        std::fprintf(stderr, "Error: --prompt-tokens and --gen-tokens must be > 0.\n");
        return false;
    }
    if (bench_concurrency <= 0) {
        std::fprintf(stderr, "Error: --concurrency must be > 0 (got %d).\n", bench_concurrency);
        return false;
    }
    if (bench_shared_prefix < 0) {
        std::fprintf(stderr, "Error: --shared-prefix must be >= 0 (got %d).\n", bench_shared_prefix);
        return false;
    }
    if (smc_particles != 0 && (smc_particles < 2 || smc_particles > 16)) {
        std::fprintf(stderr, "Error: --smc-particles must be 0 (off) or in 2..16 (got %d).\n", smc_particles);
        return false;
    }
    if (smc_beta < 0.0f || !std::isfinite(smc_beta)) {
        std::fprintf(stderr, "Error: --smc-beta must be >= 0 (got %g).\n", smc_beta);
        return false;
    }
    if (smc_ess < 0.0 || smc_ess > 1.0 || !std::isfinite(smc_ess)) {
        std::fprintf(stderr, "Error: --smc-ess must be in [0, 1] (got %g).\n", smc_ess);
        return false;
    }
    if (resolved_smc_particles() > 0 && bench_concurrency > 1) {
        std::fprintf(stderr, "Error: --smc-particles cannot be combined with --concurrency > 1.\n");
        return false;
    }
    if (eval_prefix_len <= 0) {
        std::fprintf(stderr, "Error: --prefix-len must be > 0 (got %d).\n", eval_prefix_len);
        return false;
    }
    if (eval_prefix_chunk < 0) {
        std::fprintf(stderr, "Error: --prefix-chunk must be >= 0 (got %d).\n", eval_prefix_chunk);
        return false;
    }
    if (eval_score_tokens < 0) {
        std::fprintf(stderr, "Error: --eval-score-tokens must be >= 0 (got %d).\n", eval_score_tokens);
        return false;
    }
    if (ane_workers < 0) {
        std::fprintf(stderr, "Error: --workers must be >= 0 (got %d).\n", ane_workers);
        return false;
    }
    if (ane_rows < 64 || (ane_rows % 16) != 0 || ane_rows > 512) {
        std::fprintf(stderr, "Error: --ane-rows must be a multiple of 16 in 64..512 (got %d). Packs below 64 rows are not supported; the default is 256.\n", ane_rows);
        return false;
    }
    if (sparse_kv_budget < 0) {
        std::fprintf(stderr, "Error: --sparse-kv-budget must be >= 0 (got %d).\n", sparse_kv_budget);
        return false;
    }
    if (max_disk_cache_gb < 0) {
        std::fprintf(stderr, "Error: --max-disk-cache-gb must be >= 0 (got %d).\n", max_disk_cache_gb);
        return false;
    }
    if (min_disk_cache_tokens < 0) {
        std::fprintf(stderr, "Error: --min-cache-tokens must be >= 0 (got %d).\n", min_disk_cache_tokens);
        return false;
    }
    if (cors_origin.find('\r') != std::string::npos || cors_origin.find('\n') != std::string::npos) {
        std::fprintf(stderr, "Error: --cors-origin must not contain CR or LF characters.\n");
        return false;
    }
    if (api_key.empty()) {
        if (auto env_key = options::get_string(options::OptionId::ApiKey)) api_key = *env_key;
    }
    if (cmd == "serve" && api_key.empty() && host != "127.0.0.1" && host != "localhost" && host != "::1" && host != "[::1]") {
        std::fprintf(stderr, "Error: refusing to listen on non-loopback host '%s' without --api-key (or $MOMETAL_API_KEY).\n",
                     host.c_str());
        return false;
    }
    // Lowercase and validate --effort: chat_templates.cpp compares the value exactly, so "NONE" would not match.
    for (char& c : effort) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (effort == "off") effort = "none";
    if (effort != "none" && effort != "minimal" && effort != "low" &&
        effort != "medium" && effort != "high" && effort != "xhigh" && effort != "max") {
        std::fprintf(stderr, "Error: invalid --effort \"%s\" (expected none|minimal|low|medium|high|xhigh|max).\n",
                     effort.c_str());
        return false;
    }
    cache_max_bytes = static_cast<uint64_t>(max_disk_cache_gb) * 1024ull * 1024ull * 1024ull;
    return true;
}

} // namespace mi
