// CLI runtime state and command declarations (100% pure C++20).
#pragma once

#include "cli_args.hpp"
#include "runtime.hpp"
#include "tokenizer.hpp"

#include <exception>
#include <memory>
#include <thread>

namespace mi {

struct Cli : CliOptions {
    // The tokenizer loads on a second thread while the model initializes. The guard joins the thread before
    // tok is destroyed; the model and the runtime context are destroyed first.
    Tokenizer tok;
    std::thread tok_thread;
    std::exception_ptr tok_err;
    double tok_load_ms = 0.0;
    bool tok_started = false;
    struct TokJoinGuard {
        std::thread& t;
        ~TokJoinGuard() { if (t.joinable()) t.join(); }
    } tok_join_guard{tok_thread};
    std::unique_ptr<RuntimeContext> rt_ctx;
    std::unique_ptr<Model> model;
    std::unique_ptr<SttEngine> stt;

    ModelLoadConfig make_load_config() const;
    int build_ane();
    int pull_cmd();
    int transcribe_cmd();
    int doctor();
    int cache_cmd();
    int triage();
    int router_cmd();
    void prepare_ane_models();
    int run_command();
    void wait_for_tokenizer();
    void index_suffix_dirs();

    int verify();
    int eval_ppl();
    int bench();
    int serve();
    int run();
    int chat();
};

} // namespace mi
