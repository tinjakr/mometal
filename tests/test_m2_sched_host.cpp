// M2 Wave 2 pure-C++20 host tests (zero GPU / zero Metal):
// Covers SCHED-SIM (Defects #20, #21, #24, #27, #61: slot-safe reset, per-job fault isolation,
// Qwen4 ANE chunk grid >= 640, SRF + aging + prefix coalescing, traffic-independent cuts)
// and CACHE-HIT (Defects #18, #26: batched disk prefix cache restore/save, immediate SSE admission
// bytes, and Anthropic cache_creation_input_tokens on the batched path).

#include "batch_scheduler.hpp"
#include "json.hpp"
#include "model.hpp"
#include "prefix_cache.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
std::string g_filter;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", name,
                     detail.empty() ? "" : ": ", detail.c_str());
    }
}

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

// Pure-CPU multi-sequence mock model with exact RAM snapshots, MICACHE3 disk state I/O,
// per-sequence prefill chunk recording, and deterministic fault injection.
class SimBatchModel final : public mi::Model {
public:
    SimBatchModel(int vocab_size, int eos_id, int max_seq = 4096,
                  std::string arch = "qwen38", bool ane_on = false)
        : eos_id_(eos_id), ane_on_(ane_on) {
        info_.arch = std::move(arch);
        info_.vocab_size = vocab_size;
        info_.max_seq_len = max_seq;
        info_.num_layers = 4;
        info_.eos_token_ids = {eos_id};
        slots_.resize(kMaxSlots);
        slots_[kDefaultSeq].in_use = true;
        logits_buf_.assign(static_cast<size_t>(kMaxSlots) * static_cast<size_t>(vocab_size), -10.0f);
    }

    static constexpr int kMaxSlots = 16;

    struct Slot {
        bool in_use = false;
        std::vector<int> tokens;
        std::vector<int> prefill_chunks;
    };

    struct Snap {
        std::vector<int> tokens;
        int pin_priority = 0;
    };

    // Fault injection hooks & counters
    int fail_prefill_on_tok = -1;     // throws if any token in prefill chunk equals this
    int reset_calls = 0;
    int clear_snapshots_calls = 0;
    int save_snap_calls = 0;
    int last_snap_pin_prio = -1;
    int disk_load_calls = 0;
    int disk_save_calls = 0;
    std::map<int, std::vector<int>> recorded_prefills_by_tag; // keyed by prompt[0]
    std::vector<int> target_prefix_to_track;
    std::vector<int> tracked_target_chunks;

    const mi::ModelInfo& info() const override { return info_; }
    bool has_ane() const noexcept override { return ane_on_; }
    bool supports_batched_decode() const override { return true; }
    int max_batch_seqs() const override { return kMaxSlots - 1; }

    int forward_greedy(int token, mi::StepStats* st = nullptr) override {
        int am = eos_id_;
        (void)prefill_seq_chunk(kDefaultSeq, &token, 1, true, &am, st);
        return am;
    }

    void reset() override {
        ++reset_calls;
        reset_seq(kDefaultSeq);
    }

    void reset_seq(SeqId seq) override {
        if (seq < 0 || seq >= kMaxSlots) return;
        slots_[static_cast<size_t>(seq)].tokens.clear();
        slots_[static_cast<size_t>(seq)].prefill_chunks.clear();
    }

    int position() const override {
        return static_cast<int>(slots_[kDefaultSeq].tokens.size());
    }

    int seq_position(SeqId seq) const override {
        if (seq < 0 || seq >= kMaxSlots || !slots_[static_cast<size_t>(seq)].in_use) return -1;
        return static_cast<int>(slots_[static_cast<size_t>(seq)].tokens.size());
    }

    SeqId alloc_seq() override {
        for (int s = 1; s < kMaxSlots; ++s) {
            if (!slots_[static_cast<size_t>(s)].in_use) {
                slots_[static_cast<size_t>(s)] = Slot{};
                slots_[static_cast<size_t>(s)].in_use = true;
                return s;
            }
        }
        return kInvalidSeq;
    }

    SeqId fork_seq(SeqId src) override {
        if (src < 0 || src >= kMaxSlots || !slots_[static_cast<size_t>(src)].in_use) return kInvalidSeq;
        SeqId dst = alloc_seq();
        if (dst == kInvalidSeq) return kInvalidSeq;
        slots_[static_cast<size_t>(dst)].tokens = slots_[static_cast<size_t>(src)].tokens;
        return dst;
    }

    void free_seq(SeqId seq) override {
        if (seq == kDefaultSeq) {
            reset_seq(kDefaultSeq);
            return;
        }
        if (seq > 0 && seq < kMaxSlots) {
            slots_[static_cast<size_t>(seq)] = Slot{};
        }
    }

    bool save_ram_snapshot(const std::vector<int>& tokens,
                           const std::vector<uint64_t>& = {},
                           int pin_priority = 0) override {
        return save_seq_ram_snapshot(kDefaultSeq, tokens, pin_priority);
    }

    bool save_seq_ram_snapshot(SeqId seq, const std::vector<int>& tokens, int pin_priority = 0) override {
        if (seq < 0 || seq >= kMaxSlots || !slots_[static_cast<size_t>(seq)].in_use) return false;
        if (tokens.empty() || slots_[static_cast<size_t>(seq)].tokens != tokens) return false;
        ++save_snap_calls;
        last_snap_pin_prio = pin_priority;
        for (auto& s : snaps_) {
            if (s.tokens == tokens) {
                s.pin_priority = std::max(s.pin_priority, pin_priority);
                return true;
            }
        }
        snaps_.push_back(Snap{tokens, pin_priority});
        return true;
    }

    int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                  std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override {
        if (out_image_hashes) out_image_hashes->clear();
        int best_idx = -1;
        size_t best_len = 0;
        for (size_t i = 0; i < snaps_.size(); ++i) {
            const auto& t = snaps_[i].tokens;
            if (t.size() < target_tokens.size() && t.size() > best_len &&
                std::equal(t.begin(), t.end(), target_tokens.begin())) {
                best_len = t.size();
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx < 0) return 0;
        slots_[kDefaultSeq].tokens = snaps_[static_cast<size_t>(best_idx)].tokens;
        out_tokens = slots_[kDefaultSeq].tokens;
        return static_cast<int>(best_len);
    }

    void clear_ram_snapshots() override {
        ++clear_snapshots_calls;
        snaps_.clear();
    }

    size_t ram_snapshot_count() const { return snaps_.size(); }

    int attach_cached_prefix(SeqId seq, const std::vector<int>& tokens, bool allow_exact = false) override {
        if (seq < 0 || seq >= kMaxSlots || !slots_[static_cast<size_t>(seq)].in_use) return 0;
        if (!slots_[static_cast<size_t>(seq)].tokens.empty()) return 0;
        const size_t max_match = allow_exact ? tokens.size() : (tokens.empty() ? 0u : tokens.size() - 1u);
        size_t best_len = 0;
        const std::vector<int>* best_src = nullptr;

        for (int s = 0; s < kMaxSlots; ++s) {
            if (s == seq || !slots_[static_cast<size_t>(s)].in_use) continue;
            const auto& t = slots_[static_cast<size_t>(s)].tokens;
            if (t.size() > best_len && t.size() <= max_match &&
                std::equal(t.begin(), t.end(), tokens.begin())) {
                best_len = t.size();
                best_src = &t;
            }
        }
        for (const auto& sn : snaps_) {
            const auto& t = sn.tokens;
            if (t.size() > best_len && t.size() <= max_match &&
                std::equal(t.begin(), t.end(), tokens.begin())) {
                best_len = t.size();
                best_src = &t;
            }
        }
        if (!best_src) return 0;
        slots_[static_cast<size_t>(seq)].tokens = *best_src;
        return static_cast<int>(best_len);
    }

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override {
        return save_state_to_file(path, tokens, {});
    }

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                            const std::vector<uint64_t>&) override {
        if (tokens.empty() || slots_[kDefaultSeq].tokens != tokens) return false;
        ++disk_save_calls;
        mi::PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = mi::compute_model_hash(info_);
        hdr.pos = static_cast<uint32_t>(tokens.size());
        hdr.reserved = mi::MICACHE_FLAG_ALIGNED16;
        const uint8_t dummy_state[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        hdr.state_bytes = sizeof(dummy_state);

        mi::MultimodalCacheMeta meta{};
        mi::MicacheV3Ext ext{};
        ext.flags = mi::MICACHE_V3_FLAG_HAS_CHECKSUM;
        const uint64_t seed = mi::compute_micache_v3_header_seed(
            hdr, ext, tokens.data(), tokens.size() * sizeof(int), meta, nullptr, 0);
        mi::MicacheFastHasher h(seed);
        h.update(dummy_state, sizeof(dummy_state));
        ext.payload_hash = h.finalize();

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(tokens.data()),
                  static_cast<std::streamsize>(tokens.size() * sizeof(int)));
        ofs.write(reinterpret_cast<const char*>(&meta), sizeof(meta));
        ofs.write(reinterpret_cast<const char*>(&ext), sizeof(ext));
        const size_t raw_off = sizeof(hdr) + tokens.size() * sizeof(int) + sizeof(meta) + sizeof(ext);
        const size_t pad = mi::micache_align16(raw_off) - raw_off;
        if (pad > 0) {
            const char zeros[16] = {};
            ofs.write(zeros, static_cast<std::streamsize>(pad));
        }
        ofs.write(reinterpret_cast<const char*>(dummy_state), sizeof(dummy_state));
        return static_cast<bool>(ofs);
    }

    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override {
        std::vector<uint64_t> imgs;
        return load_state_from_file(path, out_tokens, imgs);
    }

    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                              std::vector<uint64_t>& out_image_hashes) override {
        out_image_hashes.clear();
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        mi::PrefixCacheHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || hdr.model_hash != mi::compute_model_hash(info_)) return false;
        out_tokens.resize(hdr.pos);
        ifs.read(reinterpret_cast<char*>(out_tokens.data()),
                 static_cast<std::streamsize>(out_tokens.size() * sizeof(int)));
        if (!ifs) return false;
        slots_[kDefaultSeq].tokens = out_tokens;
        ++disk_load_calls;
        return true;
    }

    const float* forward(const int* ids, int n, int* out_argmax, mi::StepStats*) override {
        return prefill_seq_chunk(kDefaultSeq, ids, n, true, out_argmax, nullptr);
    }

    const float* prefill_seq_chunk(SeqId seq, const int* tokens, int n_tokens,
                                   bool compute_logits, int* out_argmax, mi::StepStats*) override {
        if (seq < 0 || seq >= kMaxSlots || !slots_[static_cast<size_t>(seq)].in_use) {
            throw std::runtime_error("SimBatchModel: invalid seq");
        }
        for (int i = 0; i < n_tokens; ++i) {
            if (fail_prefill_on_tok >= 0 && tokens[i] == fail_prefill_on_tok) {
                throw std::runtime_error("injected prefill GPU fault");
            }
        }
        auto& sl = slots_[static_cast<size_t>(seq)];
        const int tag = sl.tokens.empty() ? (n_tokens > 0 ? tokens[0] : -1) : sl.tokens[0];
        sl.prefill_chunks.push_back(n_tokens);
        recorded_prefills_by_tag[tag].push_back(n_tokens);
        sl.tokens.insert(sl.tokens.end(), tokens, tokens + n_tokens);
        if (!target_prefix_to_track.empty() && sl.tokens == target_prefix_to_track) {
            tracked_target_chunks = sl.prefill_chunks;
        }
        if (!compute_logits) return nullptr;
        const int nxt = next_tok_for(sl);
        if (out_argmax) *out_argmax = nxt;
        return fill_logits_row(0, nxt);
    }

    const float* forward_batch_decode(const SeqId* seqs, const int* tokens, int B,
                                      bool want_logits, int* out_argmax, mi::StepStats*) override {
        for (int b = 0; b < B; ++b) {
            const SeqId seq = seqs[b];
            if (seq < 0 || seq >= kMaxSlots || !slots_[static_cast<size_t>(seq)].in_use) {
                throw std::runtime_error("SimBatchModel: invalid batch seq");
            }
            auto& sl = slots_[static_cast<size_t>(seq)];
            sl.tokens.push_back(tokens[b]);
            const int nxt = next_tok_for(sl);
            if (out_argmax) out_argmax[b] = nxt;
            if (want_logits) fill_logits_row(b, nxt);
        }
        return want_logits ? logits_buf_.data() : nullptr;
    }

private:
    int next_tok_for(const Slot& sl) const {
        if (sl.tokens.empty()) return eos_id_;
        // Deterministic token derived solely from this slot's own token count & first token.
        const int base = 5 + (sl.tokens[0] % 4);
        const int step = static_cast<int>(sl.tokens.size()) % 6;
        return (step == 5) ? eos_id_ : (base + (step % 3));
    }

    const float* fill_logits_row(int row, int tok) {
        const size_t V = static_cast<size_t>(info_.vocab_size);
        float* p = logits_buf_.data() + static_cast<size_t>(row) * V;
        std::fill(p, p + V, -10.0f);
        if (tok >= 0 && tok < info_.vocab_size) p[tok] = 20.0f;
        return p;
    }

    mi::ModelInfo info_{};
    int eos_id_ = 2;
    bool ane_on_ = false;
    std::vector<Slot> slots_;
    std::vector<Snap> snaps_;
    std::vector<float> logits_buf_;
};

// Minimal real BPE tokenizer with 64-token vocabulary for live loopback HTTP tests.
void write_minimal_tokenizer(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "tokenizer_config.json")
        << R"({"eos_token":"<|im_end|>","bos_token":"<|im_start|>","chat_template":"qwen"})";
    std::ofstream(dir / "tokenizer.json")
        << R"({"version":"1.0","added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true},{"id":2,"content":"<|endoftext|>","special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"<|endoftext|>":2,"a":3,"b":4,"c":5,"d":6,"e":7,"f":8,"g":9,"h":10,"i":11,"j":12,"k":13,"l":14,"m":15,"n":16,"o":17,"p":18,"q":19,"r":20,"s":21,"t":22,"u":23,"v":24,"w":25,"x":26,"y":27,"z":28," ":29,"\n":30,".":31,":":32,"-":33,"0":34,"1":35,"2":36,"3":37,"4":38,"5":39,"6":40,"7":41,"8":42,"9":43,"A":44,"B":45,"C":46,"D":47,"E":48,"F":49,"G":50,"H":51,"I":52,"J":53,"K":54,"L":55,"M":56,"N":57,"O":58,"P":59,"Q":60,"R":61,"S":62,"T":63,"U":64,"V":65,"W":66,"X":67,"Y":68,"Z":69,"\u0120":70,"\u010a":71},"merges":[]}})";
}

std::string do_http_post(mi::Model& model, const mi::Tokenizer& tok, const mi::ServerConfig& cfg,
                         const std::string& path, const std::string& body) {
    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return {};
    std::thread srv([&]() {
        mi::serve_single_http_connection(model, tok, cfg, sv[1], /*allow_keep_alive=*/false);
    });
    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:8089\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    const std::string r = req.str();
    size_t sent = 0;
    while (sent < r.size()) {
        ssize_t n = ::send(sv[0], r.data() + sent, r.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    ::shutdown(sv[0], SHUT_WR);
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(sv[0], buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(sv[0]);
    srv.join();
    return resp;
}

// ============================================================================
// Suite 1: SCHED-SIM (Defects #20, #21, #24, #27, #61)
// ============================================================================
void run_sched_sim() {
    // 1. Defect #21: per-job fault isolation (prefill throw + decode callback throw)
    {
        SimBatchModel m(64, /*eos=*/2);
        // Seed a RAM snapshot that must survive isolated job failures.
        std::vector<int> snap_toks(80, 7);
        (void)m.prefill_seq_chunk(mi::Model::kDefaultSeq, snap_toks.data(),
                                  static_cast<int>(snap_toks.size()), false, nullptr, nullptr);
        (void)m.save_ram_snapshot(snap_toks, {}, 2);
        const size_t snaps_before = m.ram_snapshot_count();
        m.fail_prefill_on_tok = 55;

        mi::BatchScheduler sched(m);
        bool ok_a = true, ok_b = false;
        std::string err_a;
        std::vector<int> toks_b;

        mi::BatchRequestSpec a;
        a.prompt_ids = {11, 12, 55, 14, 15};
        a.max_tokens = 4;
        a.sampler_cfg.temperature = 0.0f;
        a.on_request_done = [&](bool ok, const std::string& e) { ok_a = ok; err_a = e; };

        mi::BatchRequestSpec b;
        b.prompt_ids = {21, 22, 23, 24, 25};
        b.max_tokens = 4;
        b.sampler_cfg.temperature = 0.0f;
        b.on_token = [&](int, int t) { toks_b.push_back(t); return true; };
        b.on_request_done = [&](bool ok, const std::string&) { ok_b = ok; };

        sched.submit(std::move(a));
        sched.submit(std::move(b));
        while (sched.step()) {}

        const auto st = sched.stats();
        check(!ok_a && ok_b && toks_b.size() == 4 &&
                  st.isolated_job_failures >= 1 &&
                  m.clear_snapshots_calls == 0 &&
                  m.ram_snapshot_count() >= snaps_before,
              "SCHED-SIM.defect21_prefill_fault_isolated",
              "ok_a=" + std::to_string(ok_a) + " ok_b=" + std::to_string(ok_b) +
                  " toks_b=" + std::to_string(toks_b.size()) +
                  " clear_snaps=" + std::to_string(m.clear_snapshots_calls));
    }

    // 2. Defect #21b: decode callback throw isolates only faulting lane
    {
        SimBatchModel m(64, /*eos=*/2);
        mi::BatchScheduler sched(m);
        bool ok_a = true, ok_b = false;
        std::vector<int> toks_b;
        int a_seen = 0;

        mi::BatchRequestSpec a;
        a.prompt_ids = {10, 11, 12, 13};
        a.max_tokens = 5;
        a.sampler_cfg.temperature = 0.0f;
        a.on_token = [&](int, int) -> bool {
            if (++a_seen == 2) throw std::runtime_error("injected decode cb fault");
            return true;
        };
        a.on_request_done = [&](bool ok, const std::string&) { ok_a = ok; };

        mi::BatchRequestSpec b;
        b.prompt_ids = {20, 21, 22, 23};
        b.max_tokens = 5;
        b.sampler_cfg.temperature = 0.0f;
        b.on_token = [&](int, int t) { toks_b.push_back(t); return true; };
        b.on_request_done = [&](bool ok, const std::string&) { ok_b = ok; };

        sched.submit(std::move(a));
        sched.submit(std::move(b));
        while (sched.step()) {}

        check(!ok_a && ok_b && toks_b.size() == 5 && m.clear_snapshots_calls == 0,
              "SCHED-SIM.defect21_decode_fault_isolated",
              "ok_a=" + std::to_string(ok_a) + " ok_b=" + std::to_string(ok_b) +
                  " toks_b=" + std::to_string(toks_b.size()));
    }

    // 3. Defect #20: slot-scoped reset_seq(kDefaultSeq) preserves live batch slots
    {
        SimBatchModel m(64, /*eos=*/2);
        mi::Model::SeqId s1 = m.alloc_seq();
        std::vector<int> p = {31, 32, 33, 34};
        (void)m.prefill_seq_chunk(s1, p.data(), static_cast<int>(p.size()), false, nullptr, nullptr);
        m.reset_seq(mi::Model::kDefaultSeq);
        check(m.seq_position(s1) == 4 && m.position() == 0,
              "SCHED-SIM.defect20_slot_scoped_reset",
              "s1_pos=" + std::to_string(m.seq_position(s1)));
        m.free_seq(s1);
    }

    // 4. Defect #27: SRF + aging preempts long BACKGROUND prefill at chunk boundary for short INTERACTIVE job
    {
        SimBatchModel m(64, /*eos=*/2);
        mi::BatchScheduler sched(m);
        int tick = 0;
        int long_prefill_done_tick = -1;
        int short_prefill_done_tick = -1;
        bool ok_long = false, ok_short = false;

        mi::BatchRequestSpec long_bg;
        long_bg.prompt_ids.assign(2048, 8);
        long_bg.prompt_ids[0] = 8;
        long_bg.max_tokens = 3;
        long_bg.prefill_chunk_tokens = 512;
        long_bg.priority = mi::JobPriority::BACKGROUND;
        long_bg.sampler_cfg.temperature = 0.0f;
        long_bg.on_prefill_done = [&](int) { long_prefill_done_tick = tick; };
        long_bg.on_request_done = [&](bool ok, const std::string&) { ok_long = ok; };

        sched.submit(std::move(long_bg));
        // Advance 1 tick so long_bg prefills its first 512-token chunk.
        ++tick;
        sched.step();

        mi::BatchRequestSpec short_int;
        short_int.prompt_ids.assign(128, 9);
        short_int.prompt_ids[0] = 9;
        short_int.max_tokens = 3;
        short_int.prefill_chunk_tokens = 512;
        short_int.priority = mi::JobPriority::INTERACTIVE;
        short_int.sampler_cfg.temperature = 0.0f;
        short_int.on_prefill_done = [&](int) { short_prefill_done_tick = tick; };
        short_int.on_request_done = [&](bool ok, const std::string&) { ok_short = ok; };
        sched.submit(std::move(short_int));

        while (sched.step()) { ++tick; }

        check(ok_long && ok_short && short_prefill_done_tick > 0 &&
                  short_prefill_done_tick < long_prefill_done_tick,
              "SCHED-SIM.defect27_srf_preempts_long_bg_prefill",
              "short_tick=" + std::to_string(short_prefill_done_tick) +
                  " long_tick=" + std::to_string(long_prefill_done_tick));
    }

    // 5. Defect #27b: prefix coalescing avoids duplicating shared prefill across concurrent siblings
    {
        SimBatchModel m(64, /*eos=*/2);
        mi::BatchScheduler sched(m);
        std::vector<int> shared(640, 12);
        bool ok[3] = {};
        for (int i = 0; i < 3; ++i) {
            mi::BatchRequestSpec r;
            r.prompt_ids = shared;
            r.prompt_ids.push_back(20 + i);
            r.prompt_ids.push_back(25 + i);
            r.max_tokens = 2;
            r.prefill_chunk_tokens = 512;
            r.sampler_cfg.temperature = 0.0f;
            r.on_request_done = [&, i](bool done, const std::string&) { ok[i] = done; };
            sched.submit(std::move(r));
        }
        while (sched.step()) {}
        const auto st = sched.stats();
        check(ok[0] && ok[1] && ok[2] && st.prefix_tokens_reused >= 2u * 512u,
              "SCHED-SIM.defect27_prefix_coalescing_reuses_grid",
              "reused=" + std::to_string(st.prefix_tokens_reused));
    }

    // 6. Defect #61: prefill chunk partition is strictly traffic-independent (no sibling-derived cuts)
    {
        std::vector<int> target(700);
        for (size_t i = 0; i < target.size(); ++i) target[i] = 10 + static_cast<int>(i % 30);
        target[0] = 42; // unique tag

        std::vector<int> solo_chunks;
        {
            SimBatchModel m(64, /*eos=*/2);
            m.target_prefix_to_track = target;
            mi::BatchScheduler sched(m);
            mi::BatchRequestSpec r;
            r.prompt_ids = target;
            r.max_tokens = 2;
            r.prefill_chunk_tokens = 512;
            r.sampler_cfg.temperature = 0.0f;
            sched.submit(std::move(r));
            while (sched.step()) {}
            solo_chunks = m.tracked_target_chunks;
        }

        std::vector<int> crowded_chunks;
        {
            SimBatchModel m(64, /*eos=*/2);
            m.target_prefix_to_track = target;
            mi::BatchScheduler sched(m);
            mi::BatchRequestSpec r;
            r.prompt_ids = target;
            r.max_tokens = 2;
            r.prefill_chunk_tokens = 512;
            r.sampler_cfg.temperature = 0.0f;
            sched.submit(std::move(r));

            // Concurrent siblings sharing prefixes of lengths 100, 300, and 450 with `target`.
            for (size_t lcp : {size_t{100}, size_t{300}, size_t{450}}) {
                mi::BatchRequestSpec sib;
                sib.prompt_ids = target;
                sib.prompt_ids[lcp] = 60; // diverge right at lcp
                sib.prompt_ids.resize(lcp + 20);
                sib.max_tokens = 2;
                sib.prefill_chunk_tokens = 512;
                sib.sampler_cfg.temperature = 0.0f;
                sched.submit(std::move(sib));
            }
            while (sched.step()) {}
            crowded_chunks = m.tracked_target_chunks;
        }

        check(!solo_chunks.empty() && solo_chunks == crowded_chunks,
              "SCHED-SIM.defect61_traffic_independent_prefill_partition",
              "solo_n=" + std::to_string(solo_chunks.size()) +
                  " crowded_n=" + std::to_string(crowded_chunks.size()));
    }

    // 7. Defect #24: Qwen4 with ANE uses >= 640-token prefill chunks (1024) on served batched path
    {
        TempDir td("mometal_sched_ane");
        write_minimal_tokenizer(td.path);
        mi::Tokenizer tok;
        tok.load(td.path.string(), "qwen4");

        SimBatchModel m(80, /*eos=*/1, /*max_seq=*/4096, /*arch=*/"qwen4", /*ane_on=*/true);
        mi::ServerConfig cfg{};
        cfg.host = "127.0.0.1";
        cfg.port = 8089;
        cfg.model_id = "sim-qwen4";

        const std::string long_prompt(1200, 'a');
        const std::string body = std::string(R"({"model":"sim-qwen4","prompt":")") + long_prompt +
                                 R"(","max_tokens":2,"temperature":0})";
        const std::string resp = do_http_post(m, tok, cfg, "/v1/completions", body);

        int max_chunk = 0;
        for (const auto& kv : m.recorded_prefills_by_tag) {
            for (int c : kv.second) max_chunk = std::max(max_chunk, c);
        }
        check(resp.find("200 OK") != std::string::npos && max_chunk >= 640,
              "SCHED-SIM.defect24_qwen4_ane_chunk_ge_640",
              "max_chunk=" + std::to_string(max_chunk));
    }
}

// ============================================================================
// Suite 2: CACHE-HIT (Defects #18, #26)
// ============================================================================
void run_cache_hit() {
    TempDir td("mometal_cache_hit");
    const auto tok_dir = td.path / "tok";
    const auto cache_dir = td.path / "cache";
    write_minimal_tokenizer(tok_dir);
    std::filesystem::create_directories(cache_dir);

    mi::Tokenizer tok;
    tok.load(tok_dir.string(), "qwen38");

    // 1. Defect #18: batched path restores from disk prefix cache on RAM miss & saves after turn
    {
        SimBatchModel m(80, /*eos=*/1, /*max_seq=*/4096, /*arch=*/"qwen38", /*ane_on=*/false);
        const std::string pfx_text(128, 'a');
        const std::string full_text = pfx_text + std::string(600, 'b');
        const std::vector<int> pfx_ids = tok.encode(pfx_text, false);

        // Pre-seed a valid MICACHE3 checkpoint on disk, then clear all in-RAM state & snapshots.
        (void)m.prefill_seq_chunk(mi::Model::kDefaultSeq, pfx_ids.data(),
                                  static_cast<int>(pfx_ids.size()), false, nullptr, nullptr);
        mi::PrefixCacheManager seed_mgr(cache_dir.string(), 64ull << 20);
        check(seed_mgr.save(m, pfx_ids, {}, 0, false), "CACHE-HIT.seed_disk_checkpoint");
        m.reset();
        m.clear_ram_snapshots();
        m.disk_load_calls = 0;
        m.disk_save_calls = 0;

        mi::ServerConfig cfg{};
        cfg.host = "127.0.0.1";
        cfg.port = 8089;
        cfg.cache_dir = cache_dir.string();
        cfg.min_disk_cache_tokens = 64;
        cfg.model_id = "sim-qwen38";

        const std::string body = std::string(R"({"model":"sim-qwen38","prompt":")") + full_text +
                                 R"(","max_tokens":3,"temperature":0})";
        const std::string resp = do_http_post(m, tok, cfg, "/v1/completions", body);

        const size_t body_pos = resp.find("\r\n\r\n");
        const std::string jbody = (body_pos != std::string::npos) ? resp.substr(body_pos + 4) : "";
        check(resp.find("200 OK") != std::string::npos &&
                  m.disk_load_calls >= 1 &&
                  jbody.find("\"cached_tokens\":128") != std::string::npos,
              "CACHE-HIT.defect18_batched_disk_restore",
              "disk_loads=" + std::to_string(m.disk_load_calls) + " body=" + jbody);
        check(m.disk_save_calls >= 1,
              "CACHE-HIT.defect18_batched_disk_save",
              "disk_saves=" + std::to_string(m.disk_save_calls));
    }

    // 2. Defect #26: batched SSE sends immediate ': admitted\n\n' and reports cache_creation_input_tokens > 0
    {
        SimBatchModel m(80, /*eos=*/1, /*max_seq=*/4096, /*arch=*/"qwen38", /*ane_on=*/false);
        mi::ServerConfig cfg{};
        cfg.host = "127.0.0.1";
        cfg.port = 8089;
        cfg.model_id = "sim-qwen38";

        const std::string sys_text(100, 'c');
        const std::string body =
            std::string(R"({"model":"sim-qwen38","max_tokens":3,"temperature":0,"stream":true,)") +
            R"("system":[{"type":"text","text":")" + sys_text + R"(","cache_control":{"type":"ephemeral"}}],)" +
            R"("messages":[{"role":"user","content":"hello world"}]})";
        const std::string resp1 = do_http_post(m, tok, cfg, "/v1/messages", body);
        const std::string resp2 = do_http_post(m, tok, cfg, "/v1/messages", body);

        const size_t bp1 = resp1.find("\r\n\r\n");
        const std::string sse1 = (bp1 != std::string::npos) ? resp1.substr(bp1 + 4) : "";
        const bool has_admitted = (sse1.find(": admitted\n\n") != std::string::npos);
        const bool has_cache_create =
            (sse1.find("\"cache_creation_input_tokens\":0") == std::string::npos) &&
            (sse1.find("\"cache_creation_input_tokens\":") != std::string::npos);
        check(resp1.find("200 OK") != std::string::npos && has_admitted,
              "CACHE-HIT.defect26_batched_sse_immediate_admitted");
        check(has_cache_create,
              "CACHE-HIT.defect26_batched_cache_creation_nonzero",
              sse1.substr(0, std::min<size_t>(sse1.size(), 400)));

        const size_t bp2 = resp2.find("\r\n\r\n");
        const std::string sse2 = (bp2 != std::string::npos) ? resp2.substr(bp2 + 4) : "";
        const bool has_cache_read =
            (sse2.find("\"cache_read_input_tokens\":0") == std::string::npos) &&
            (sse2.find("\"cache_read_input_tokens\":") != std::string::npos);
        check(has_cache_read,
              "CACHE-HIT.defect26_second_turn_cache_read_nonzero",
              sse2.substr(0, std::min<size_t>(sse2.size(), 400)));
    }

    // 3. CachePromptMode::PREFIX_ONLY ("prefix") + 32-token min cut: saves prefix cut ONCE (pin_priority=1),
    //    reuses it on clause 2+ with zero RAM snapshot churn, and HTTP validates "prefix" vs invalid string.
    {
        SimBatchModel m(80, /*eos=*/1, /*max_seq=*/4096, /*arch=*/"qwen4", /*ane_on=*/false);
        mi::BatchScheduler sched(m);

        std::vector<int> sys40(40);
        for (int i = 0; i < 40; ++i) sys40[static_cast<size_t>(i)] = 10 + (i % 25);

        int cached1 = -1, cached2 = -1;
        bool ok1 = false, ok2 = false, disk1 = false, disk2 = false;

        mi::BatchRequestSpec c1{};
        c1.prompt_ids = sys40;
        for (int i = 0; i < 30; ++i) c1.prompt_ids.push_back(40 + (i % 15));
        c1.max_tokens = 4;
        c1.prefill_chunk_tokens = 512;
        c1.snapshot_cut_pos = 40;
        c1.priority = mi::JobPriority::BACKGROUND;
        c1.cache_prompt = mi::CachePromptMode::PREFIX_ONLY;
        c1.sampler_cfg.temperature = 0.0f;
        c1.on_prefill_done = [&](int c) { cached1 = c; };
        c1.on_disk_save_candidate = [&](std::vector<int>) { disk1 = true; };
        c1.on_request_done = [&](bool ok, const std::string&) { ok1 = ok; };
        sched.submit(std::move(c1));
        while (sched.step()) {}

        const int saves_after_c1 = m.save_snap_calls;
        const size_t snaps_after_c1 = m.ram_snapshot_count();
        const int prio_after_c1 = m.last_snap_pin_prio;

        mi::BatchRequestSpec c2{};
        c2.prompt_ids = sys40;
        for (int i = 0; i < 24; ++i) c2.prompt_ids.push_back(55 + (i % 15));
        c2.max_tokens = 4;
        c2.prefill_chunk_tokens = 512;
        c2.snapshot_cut_pos = 40;
        c2.priority = mi::JobPriority::BACKGROUND;
        c2.cache_prompt = mi::CachePromptMode::PREFIX_ONLY;
        c2.sampler_cfg.temperature = 0.0f;
        c2.on_prefill_done = [&](int c) { cached2 = c; };
        c2.on_disk_save_candidate = [&](std::vector<int>) { disk2 = true; };
        c2.on_request_done = [&](bool ok, const std::string&) { ok2 = ok; };
        sched.submit(std::move(c2));
        while (sched.step()) {}

        check(ok1 && ok2 && !disk1 && !disk2 &&
                  cached1 == 0 && cached2 == 40 &&
                  saves_after_c1 == 1 && snaps_after_c1 == 1u && prio_after_c1 == 1 &&
                  m.save_snap_calls == 1 && m.ram_snapshot_count() == 1u,
              "CACHE-HIT.prefix_only_40tok_cut_once_zero_churn",
              "c1=" + std::to_string(cached1) + " c2=" + std::to_string(cached2) +
                  " saves1=" + std::to_string(saves_after_c1) + " saves2=" + std::to_string(m.save_snap_calls) +
                  " snaps=" + std::to_string(m.ram_snapshot_count()) + " prio=" + std::to_string(prio_after_c1));

        // HTTP JSON parsing: "cache_prompt": "prefix" accepted (200), invalid string rejected (400).
        mi::ServerConfig cfg{};
        cfg.host = "127.0.0.1";
        cfg.port = 8089;
        cfg.model_id = "sim-qwen4";
        const std::string sys40_txt(40, 'a');
        const std::string r_ok1 = do_http_post(
            m, tok, cfg, "/v1/chat/completions",
            R"({"model":"sim-qwen4","max_tokens":2,"temperature":0,"priority":"background","cache_prompt":"prefix",)"
            R"("messages":[{"role":"system","content":")" + sys40_txt + R"("},{"role":"user","content":"clause one"}]})");
        const int saves_http1 = m.save_snap_calls;
        const std::string r_ok2 = do_http_post(
            m, tok, cfg, "/v1/chat/completions",
            R"({"model":"sim-qwen4","max_tokens":2,"temperature":0,"priority":"background","cache_prompt":"prefix",)"
            R"("messages":[{"role":"system","content":")" + sys40_txt + R"("},{"role":"user","content":"clause two"}]})");
        const std::string r_bad = do_http_post(
            m, tok, cfg, "/v1/chat/completions",
            R"({"model":"sim-qwen4","max_tokens":2,"cache_prompt":"bogus","messages":[{"role":"user","content":"hi"}]})");
        check(r_ok1.find("200 OK") != std::string::npos &&
                  r_ok2.find("200 OK") != std::string::npos &&
                  saves_http1 == 2 && m.save_snap_calls == 2 &&
                  r_bad.find("400 Bad Request") != std::string::npos,
              "CACHE-HIT.http_cache_prompt_prefix_json_and_400",
              "saves1=" + std::to_string(saves_http1) + " saves2=" + std::to_string(m.save_snap_calls));
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
            g_filter = argv[++i];
        }
    }
    if (g_filter.empty() || g_filter == "SCHED-SIM") run_sched_sim();
    if (g_filter.empty() || g_filter == "CACHE-HIT") run_cache_hit();

    std::printf("SUMMARY pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0 && g_pass > 0) ? 0 : 1;
}
