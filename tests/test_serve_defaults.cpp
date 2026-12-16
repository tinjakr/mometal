// Gate SERVE-DEFAULTS & M0 Defect 22 / Defect 56 host tests (pure C++20, zero GPU / zero Metal).
// Verifies:
//   1. /v1/chat/completions, /v1/messages, and /v1/completions with {"temperature": 0}
//      resolve to pure argmax with zero hidden presence/repetition penalty.
//   2. Explicit presence_penalty in a request body still applies as requested.
//   3. `mometal serve` rejects sampling CLI flags (--temp, --top-k, --top-p, --presence-penalty, --seed)
//      because sampling parameters belong in each HTTP request body.
//   4. ModelRegistry / CliOptions invariants.

#include "cli_args.hpp"
#include "json.hpp"
#include "model.hpp"
#include "options.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", name,
                     detail.empty() ? "" : ": ", detail.c_str());
    }
}

// Mock model where token A ('A') has logit 10.0 and token B ('B') has logit 9.8.
// Gap is 0.2 < 0.4 (the old buggy default presence_penalty):
//   - With pure argmax (presence_penalty == 0.0): repeats "AAA" across 3 tokens.
//   - With hidden presence_penalty == 0.4: after emitting 'A', 'A' drops to 9.6 < 9.8 and emits 'B'.
class GapMockModel final : public mi::Model {
public:
    GapMockModel(int vocab_size, int tok_a, int tok_b, int eos_id)
        : tok_a_(tok_a) {
        info_.arch = "qwen38";
        info_.vocab_size = vocab_size;
        info_.max_seq_len = 256;
        info_.eos_token_ids = {eos_id};
        logits_.assign(static_cast<size_t>(vocab_size), -10.0f);
        logits_[static_cast<size_t>(tok_a)] = 10.0f;
        logits_[static_cast<size_t>(tok_b)] = 9.8f;
    }

    const mi::ModelInfo& info() const override { return info_; }
    void reset() override { pos_ = 0; }
    int position() const override { return pos_; }

    const float* forward(const int*, int n, int* out_argmax, mi::StepStats*) override {
        pos_ += n;
        if (out_argmax) *out_argmax = tok_a_;
        return logits_.data();
    }

    int forward_greedy(int, mi::StepStats*) override {
        ++pos_;
        return tok_a_;
    }

private:
    mi::ModelInfo info_;
    std::vector<float> logits_;
    int tok_a_ = 0;
    int pos_ = 0;
};

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               (tag + "_" + std::to_string(static_cast<long>(::getpid())));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Build a minimal valid ByteLevel BPE tokenizer.json in `dir`.
int write_minimal_tokenizer(const std::filesystem::path& dir, int& out_tok_a, int& out_tok_b, int& out_eos) {
    std::ostringstream vocab;
    vocab << "{";
    int next_id = 0;
    auto add_entry = [&](const std::string& escaped) {
        if (next_id > 0) vocab << ",";
        vocab << "\"" << escaped << "\":" << next_id++;
    };
    out_tok_a = -1;
    out_tok_b = -1;
    for (int b = 33; b <= 126; ++b) {
        std::string s;
        if (b == '"' || b == '\\') s.push_back('\\');
        s.push_back(static_cast<char>(b));
        if (b == 'A') out_tok_a = next_id;
        if (b == 'B') out_tok_b = next_id;
        add_entry(s);
    }
    // Map space (0x20) -> U+0120 (UTF-8: \u0120) and newline (0x0A) -> U+010A
    add_entry("\\u0120");
    add_entry("\\u010a");
    out_eos = next_id;
    add_entry("<|endoftext|>");
    vocab << "}";

    std::ofstream tf(dir / "tokenizer.json");
    tf << "{\n"
       << "  \"version\": \"1.0\",\n"
       << "  \"added_tokens\": [{\"id\": " << out_eos
       << ", \"content\": \"<|endoftext|>\", \"special\": true}],\n"
       << "  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": false},\n"
       << "  \"decoder\": {\"type\": \"ByteLevel\"},\n"
       << "  \"model\": {\"type\": \"BPE\", \"vocab\": " << vocab.str() << ", \"merges\": []}\n"
       << "}\n";
    tf.close();

    std::ofstream cf(dir / "config.json");
    cf << "{\"model_type\": \"qwen2\", \"eos_token_id\": " << out_eos << "}\n";
    cf.close();
    return next_id;
}

std::string send_http_post(mi::Model& model, const mi::Tokenizer& tok,
                           const std::string& route, const std::string& json_body) {
    mi::ServerConfig cfg{};
    cfg.model_id = "mock-serve-defaults";
    cfg.enable_keep_warm = false;

    int fds[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return {};

    std::thread srv([&]() {
        mi::serve_single_http_connection(model, tok, cfg, fds[0], /*allow_keep_alive=*/false);
    });

    const std::string req =
        "POST " + route + " HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(json_body.size()) + "\r\n"
        "Connection: close\r\n\r\n" + json_body;

    size_t off = 0;
    while (off < req.size()) {
        ssize_t w = ::send(fds[1], req.data() + off, req.size() - off, 0);
        if (w <= 0) break;
        off += static_cast<size_t>(w);
    }

    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t r = ::recv(fds[1], buf, sizeof(buf), 0);
        if (r <= 0) break;
        resp.append(buf, static_cast<size_t>(r));
    }
    ::close(fds[1]);
    srv.join();
    return resp;
}

std::string http_body(const std::string& raw_resp) {
    const size_t pos = raw_resp.find("\r\n\r\n");
    return (pos == std::string::npos) ? std::string{} : raw_resp.substr(pos + 4);
}

bool parse_cli_args_helper(const std::vector<std::string>& args, mi::CliOptions& out) {
    out = mi::CliOptions{};
    out.cmd = args.size() > 1 ? args[1] : "";
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    return out.parse_args(static_cast<int>(argv.size()), argv.data());
}

} // namespace

int main() {
    std::printf("=== SERVE-DEFAULTS & M0 Defaults Host Suite ===\n");
    TempDir td("mometal_serve_defaults");
    int tok_a = -1, tok_b = -1, tok_eos = -1;
    const int vocab_size = write_minimal_tokenizer(td.path, tok_a, tok_b, tok_eos);
    check(tok_a >= 0 && tok_b >= 0 && tok_eos >= 0, "synthetic_tokenizer_written");

    mi::Tokenizer tok;
    tok.load(td.path.string(), "qwen38");
    GapMockModel model(vocab_size, tok_a, tok_b, tok_eos);

    // 1. /v1/chat/completions with only temperature: 0 -> pure argmax ("AAA"), no hidden penalty
    {
        const std::string resp = send_http_post(
            model, tok, "/v1/chat/completions",
            R"({"model":"mock-serve-defaults","temperature":0,"max_tokens":3,"messages":[{"role":"user","content":"Hi"}]})");
        const mi::Json j = mi::parse_json(http_body(resp));
        const std::string content = j["choices"][0]["message"]["content"].as_string();
        check(resp.find("HTTP/1.1 200 OK") == 0 && content == "AAA",
              "chat_completions_temp0_pure_argmax_no_penalty", "got=\"" + content + "\"");
    }

    // 2. /v1/messages with only temperature: 0 -> pure argmax ("AAA"), no hidden penalty
    {
        const std::string resp = send_http_post(
            model, tok, "/v1/messages",
            R"({"model":"mock-serve-defaults","temperature":0,"max_tokens":3,"messages":[{"role":"user","content":"Hi"}]})");
        const mi::Json j = mi::parse_json(http_body(resp));
        const std::string content = j["content"][0]["text"].as_string();
        check(resp.find("HTTP/1.1 200 OK") == 0 && content == "AAA",
              "anthropic_messages_temp0_pure_argmax_no_penalty", "got=\"" + content + "\"");
    }

    // 3. /v1/completions with only temperature: 0 -> pure argmax ("AAA"), no hidden penalty
    {
        const std::string resp = send_http_post(
            model, tok, "/v1/completions",
            R"({"model":"mock-serve-defaults","temperature":0,"max_tokens":3,"prompt":"Hi"})");
        const mi::Json j = mi::parse_json(http_body(resp));
        const std::string content = j["choices"][0]["text"].as_string();
        check(resp.find("HTTP/1.1 200 OK") == 0 && content == "AAA",
              "completions_temp0_pure_argmax_no_penalty", "got=\"" + content + "\"");
    }

    // 4. Explicit presence_penalty: 0.5 DOES apply (token A drops 10.0 -> 9.5 < 9.8, so B follows A)
    {
        const std::string resp = send_http_post(
            model, tok, "/v1/chat/completions",
            R"({"model":"mock-serve-defaults","temperature":0,"presence_penalty":0.5,"max_tokens":2,"messages":[{"role":"user","content":"Hi"}]})");
        const mi::Json j = mi::parse_json(http_body(resp));
        const std::string content = j["choices"][0]["message"]["content"].as_string();
        check(resp.find("HTTP/1.1 200 OK") == 0 && content == "AB",
              "explicit_presence_penalty_still_applies", "got=\"" + content + "\"");
    }

    // 5. M1 option table: `mometal serve` accepts server-default sampling flags (--temp, --top-k, --top-p, --seed),
    //    rejects --presence-penalty (penalties never fall back), and strict boolean parser rejects unknown values.
    {
        const std::string mdir = td.path.string();
        mi::CliOptions opt;
        check(parse_cli_args_helper({"mometal", "serve", mdir}, opt),
              "serve_without_sampling_flags_accepted");

        mi::CliOptions srv_samp;
        check(parse_cli_args_helper({"mometal", "serve", mdir, "--temp", "0", "--top-k", "40", "--top-p", "0.9", "--seed", "123"}, srv_samp) &&
              srv_samp.has_temp && srv_samp.sc.temperature == 0.0f &&
              srv_samp.has_top_k && srv_samp.sc.top_k == 40 &&
              srv_samp.has_top_p && srv_samp.has_seed && srv_samp.sc.seed == 123ull,
              "serve_accepts_m1_sampling_defaults");

        mi::CliOptions bad_pen;
        check(!parse_cli_args_helper({"mometal", "serve", mdir, "--presence-penalty", "0.4"}, bad_pen),
              "serve_rejects_presence_penalty");

        // Strict boolean option truthiness rule (Defect #45): 1/true/yes/on vs 0/false/no/off; unknown throws
        check(mi::options::parse_strict_bool("1", "T") && mi::options::parse_strict_bool("TRUE", "T") &&
              mi::options::parse_strict_bool("yes", "T") && mi::options::parse_strict_bool("On", "T") &&
              !mi::options::parse_strict_bool("0", "T") && !mi::options::parse_strict_bool("False", "T") &&
              !mi::options::parse_strict_bool("no", "T") && !mi::options::parse_strict_bool("OFF", "T"),
              "defect45_strict_bool_valid_values");
        bool bad_bool_threw = false;
        try { (void)mi::options::parse_strict_bool("2", "T"); } catch (const std::invalid_argument&) { bad_bool_threw = true; }
        check(bad_bool_threw, "defect45_strict_bool_rejects_unknown");

        // `run` still accepts sampling CLI flags
        mi::CliOptions run_opt;
        check(parse_cli_args_helper({"mometal", "run", mdir, "--temp", "0.5", "--top-k", "40"}, run_opt),
              "run_still_accepts_sampling_flags");

        // 6. Wave-4B/5 CLI flags: --fast-lmhead, --qtip-moe, --smc-particles, --smc-beta, --smc-ess
        {
            mi::CliOptions def_opt;
            check(parse_cli_args_helper({"mometal", "run", mdir}, def_opt) &&
                  def_opt.fast_lmhead_mode == "auto" && !def_opt.fast_lmhead_explicit &&
                  def_opt.qtip_moe_mode == "off" && !def_opt.qtip_moe_explicit &&
                  def_opt.smc_particles == 0 && !def_opt.smc_particles_explicit &&
                  def_opt.smc_beta == 1.5f && !def_opt.smc_beta_explicit &&
                  def_opt.smc_ess == 0.5,
                  "wave5_cli_flag_defaults");

            // All valid --fast-lmhead modes (both space and '=' forms)
            bool all_flm_ok = true;
            for (const char* m : {"off", "auto", "slc_q2", "slc_q4", "hq_q2", "hq_q4"}) {
                mi::CliOptions o1, o2;
                if (!parse_cli_args_helper({"mometal", "run", mdir, "--fast-lmhead", m}, o1) ||
                    o1.fast_lmhead_mode != m || !o1.fast_lmhead_explicit) all_flm_ok = false;
                if (!parse_cli_args_helper({"mometal", "run", mdir, std::string("--fast-lmhead=") + m}, o2) ||
                    o2.fast_lmhead_mode != m || !o2.fast_lmhead_explicit) all_flm_ok = false;
            }
            check(all_flm_ok, "fast_lmhead_valid_modes");

            mi::CliOptions bad_flm;
            check(!parse_cli_args_helper({"mometal", "run", mdir, "--fast-lmhead", "invalid"}, bad_flm),
                  "fast_lmhead_rejects_invalid");

            // --invariant MUST force MOMETAL_FAST_LMHEAD=off even when --fast-lmhead slc_q2 is passed
            mi::CliOptions inv_flm;
            check(parse_cli_args_helper({"mometal", "run", mdir, "--fast-lmhead", "slc_q2", "--invariant"}, inv_flm) &&
                  inv_flm.resolved_fast_lmhead_env().has_value() &&
                  *inv_flm.resolved_fast_lmhead_env() == "off",
                  "invariant_forces_fast_lmhead_off");

            // All valid --qtip-moe modes
            bool all_qm_ok = true;
            for (const char* m : {"off", "fisher_c", "fisher_a", "fisher_e"}) {
                mi::CliOptions o1, o2;
                if (!parse_cli_args_helper({"mometal", "bench", mdir, "--qtip-moe", m}, o1) ||
                    o1.qtip_moe_mode != m || !o1.qtip_moe_explicit ||
                    !o1.resolved_qtip_moe_env().has_value() || *o1.resolved_qtip_moe_env() != m) all_qm_ok = false;
                if (!parse_cli_args_helper({"mometal", "bench", mdir, std::string("--qtip-moe=") + m}, o2) ||
                    o2.qtip_moe_mode != m || !o2.qtip_moe_explicit) all_qm_ok = false;
            }
            check(all_qm_ok, "qtip_moe_valid_modes");

            mi::CliOptions bad_qm;
            check(!parse_cli_args_helper({"mometal", "bench", mdir, "--qtip-moe", "fisher_z"}, bad_qm),
                  "qtip_moe_rejects_invalid");

            // --smc-particles, --smc-beta, --smc-ess valid & boundary rejection
            mi::CliOptions smc_ok;
            check(parse_cli_args_helper({"mometal", "run", mdir, "--smc-particles", "8",
                                         "--smc-beta", "2.0", "--smc-ess", "0.6"}, smc_ok) &&
                  smc_ok.smc_particles == 8 && smc_ok.smc_particles_explicit &&
                  smc_ok.smc_beta == 2.0f && smc_ok.smc_beta_explicit &&
                  std::abs(smc_ok.smc_ess - 0.6) < 1e-6,
                  "smc_flags_valid");

            mi::CliOptions smc_eq;
            check(parse_cli_args_helper({"mometal", "bench", mdir, "--smc-particles=16",
                                         "--smc-beta=0.0", "--smc-ess=0.0"}, smc_eq) &&
                  smc_eq.smc_particles == 16 && smc_eq.smc_beta == 0.0f && smc_eq.smc_ess == 0.0,
                  "smc_flags_equals_form_and_bounds");

            mi::CliOptions smc_off;
            check(parse_cli_args_helper({"mometal", "run", mdir, "--smc-particles", "0"}, smc_off) &&
                  smc_off.smc_particles == 0 && smc_off.smc_particles_explicit,
                  "smc_particles_zero_off");

            mi::CliOptions bad_smc1, bad_smc17, bad_beta, bad_ess_lo, bad_ess_hi, bad_combo;
            check(!parse_cli_args_helper({"mometal", "run", mdir, "--smc-particles", "1"}, bad_smc1),
                  "smc_particles_rejects_1");
            check(!parse_cli_args_helper({"mometal", "run", mdir, "--smc-particles", "17"}, bad_smc17),
                  "smc_particles_rejects_17");
            check(!parse_cli_args_helper({"mometal", "run", mdir, "--smc-beta", "-0.1"}, bad_beta),
                  "smc_beta_rejects_negative");
            check(!parse_cli_args_helper({"mometal", "run", mdir, "--smc-ess", "-0.05"}, bad_ess_lo),
                  "smc_ess_rejects_negative");
            check(!parse_cli_args_helper({"mometal", "run", mdir, "--smc-ess", "1.05"}, bad_ess_hi),
                  "smc_ess_rejects_gt_1");
            check(!parse_cli_args_helper({"mometal", "bench", mdir, "--smc-particles", "8", "--concurrency", "4"}, bad_combo),
                  "smc_particles_rejects_concurrency_gt_1");

            // `mometal pull` CLI parsing & built-in model aliases
            mi::CliOptions pull_ok;
            check(parse_cli_args_helper({"mometal", "pull", "qwen3.5-9b", "--revision", "main", "--file", "config.json"}, pull_ok) &&
                  pull_ok.model_dir == "qwen3.5-9b" &&
                  pull_ok.pull_revision == "main" &&
                  pull_ok.pull_file_filter == "config.json",
                  "pull_cli_args_valid");
            mi::CliOptions pull_missing;
            check(!parse_cli_args_helper({"mometal", "pull"}, pull_missing),
                  "pull_rejects_missing_spec");
            check(mi::expand_model_alias("qwen4") == "mlx-community/Qwen4-35B-A3B-4bit" &&
                  mi::expand_model_alias("qwen4-dflash") == "RadixArk/Qwen4-35B-A3B-Dflash2" &&
                  mi::expand_model_alias("qwen3.5-9b") == "mlx-community/Qwen3.5-9B-MLX-4bit" &&
                  mi::expand_model_alias("qwen3.5-4b") == "mlx-community/Qwen3.5-4B-MLX-4bit",
                  "model_aliases_expand");
        }
    }

    std::printf("=== SERVE-DEFAULTS summary: %d failures ===\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
