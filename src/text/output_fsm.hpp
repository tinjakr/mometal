#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mi::text {

// Length of the longest suffix of `s` that is a proper prefix of `tag`.
inline size_t partial_tag_overlap(std::string_view s, std::string_view tag) noexcept {
    const size_t tlen = tag.size();
    if (tlen <= 1u || s.empty()) return 0u;
    const size_t max_k = std::min(s.size(), tlen - 1u);
    for (size_t k = max_k; k > 0u; --k) {
        if (s.compare(s.size() - k, k, tag.data(), k) == 0) return k;
    }
    return 0u;
}

// Moves every complete RFC 3629 UTF-8 code point from `buf` to `out`.
// Incomplete trailing multi-byte sequences stay in `buf` unless `flush_all` is true.
// Invalid byte sequences are replaced with U+FFFD.
inline void drain_valid_utf8(std::string& buf, std::string& out, bool flush_all) {
    static constexpr const char kRepl[4] = "\xEF\xBF\xBD";
    const size_t n = buf.size();
    size_t i = 0u;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(buf[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t need = 0u;
        unsigned char b1_lo = 0x80u, b1_hi = 0xBFu;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2u;
        } else if (b0 == 0xE0u) {
            need = 3u; b1_lo = 0xA0u; b1_hi = 0xBFu;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            need = 3u;
        } else if (b0 == 0xEDu) {
            need = 3u; b1_lo = 0x80u; b1_hi = 0x9Fu;
        } else if (b0 == 0xF0u) {
            need = 4u; b1_lo = 0x90u; b1_hi = 0xBFu;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            need = 4u;
        } else if (b0 == 0xF4u) {
            need = 4u; b1_lo = 0x80u; b1_hi = 0x8Fu;
        } else {
            out.append(kRepl, 3u);
            ++i;
            continue;
        }

        const size_t avail = std::min(need, n - i);
        size_t bad_at = 0u;
        for (size_t k = 1u; k < avail; ++k) {
            const unsigned char bk = static_cast<unsigned char>(buf[i + k]);
            const unsigned char lo = (k == 1u) ? b1_lo : 0x80u;
            const unsigned char hi = (k == 1u) ? b1_hi : 0xBFu;
            if (bk < lo || bk > hi) {
                bad_at = k;
                break;
            }
        }
        if (bad_at > 0u) {
            out.append(kRepl, 3u);
            i += bad_at;
            continue;
        }
        if (avail < need) {
            if (flush_all) {
                out.append(kRepl, 3u);
                i = n;
            }
            break;
        }
        out.append(buf, i, need);
        i += need;
    }
    if (i == n) buf.clear();
    else if (i > 0u) buf.erase(0u, i);
}

inline std::string sanitize_utf8(std::string_view s) {
    std::string copy(s);
    std::string out;
    out.reserve(s.size());
    drain_valid_utf8(copy, out, /*flush_all=*/true);
    return out;
}

enum class OutputEventKind {
    TEXT_DELTA,
    REASONING_DELTA,
    TOOL_CALL_START,
    TOOL_CALL_DELTA,
    TOOL_CALL_END,
    STOP_HIT,
};

struct OutputEvent {
    OutputEventKind kind = OutputEventKind::TEXT_DELTA;
    std::string     text;
};

struct OutputFsmConfig {
    bool start_in_reasoning = false;
    bool parse_think_tags = true;           // Parse </think> in REASONING (and <think> in TEXT if parse_think_open)
    bool parse_think_open = true;           // Allow <think> inside TEXT to enter REASONING
    bool parse_tool_calls = true;           // Parse <tool_call>...</tool_call> in TEXT
    bool strip_post_think_newlines = false; // Strip leading \r/\n immediately after </think>
    bool validate_utf8 = true;              // Hold back incomplete multi-byte UTF-8 & sanitize invalid bytes
    std::vector<std::string> stop_sequences;
};

// Pure-C++20 incremental streaming state machine shared across the HTTP SSE server and CLI:
// - <think>...</think> reasoning blocks and <tool_call>...</tool_call> blocks across arbitrary chunk boundaries
// - RFC 3629 multi-byte UTF-8 holdback (never emits partial UTF-8 bytes or corrupts JSON/terminal output)
// - Stop-sequence holdback on emitted TEXT (never leaks matched stop text)
// - Explicit mode transitions for token-delimited protocols (e.g., Inkling2 special tokens)
class OutputFsm {
public:
    enum class State {
        TEXT,
        REASONING,
        TOOL_CALL,
    };

    explicit OutputFsm(bool start_in_reasoning = false) {
        OutputFsmConfig cfg{};
        cfg.start_in_reasoning = start_in_reasoning;
        reset(std::move(cfg));
    }

    explicit OutputFsm(OutputFsmConfig cfg) {
        reset(std::move(cfg));
    }

    void reset(OutputFsmConfig cfg) {
        cfg_ = std::move(cfg);
        cfg_.stop_sequences.erase(
            std::remove_if(cfg_.stop_sequences.begin(), cfg_.stop_sequences.end(),
                           [](const std::string& s) { return s.empty(); }),
            cfg_.stop_sequences.end());
        state_ = cfg_.start_in_reasoning ? State::REASONING : State::TEXT;
        buf_.clear();
        utf8_text_buf_.clear();
        utf8_reasoning_buf_.clear();
        utf8_tool_buf_.clear();
        stop_buf_.clear();
        strip_nl_pending_ = false;
        stopped_ = false;
    }

    State state() const noexcept { return state_; }
    bool stopped() const noexcept { return stopped_; }

    bool has_buffered_output() const noexcept {
        return state_ == State::TOOL_CALL ||
               !buf_.empty() ||
               !stop_buf_.empty() ||
               !utf8_text_buf_.empty() ||
               !utf8_reasoning_buf_.empty() ||
               !utf8_tool_buf_.empty();
    }

    // Feeds a new decoded UTF-8 piece and emits all complete events. Any suffix that could be a
    // partial control tag, incomplete UTF-8 sequence, or partial stop sequence is held back.
    void feed(std::string_view chunk, std::vector<OutputEvent>& out) {
        if (stopped_ || chunk.empty()) return;
        buf_.append(chunk.data(), chunk.size());
        drain(/*final_flush=*/false, out);
    }

    // Emits literal text directly through the UTF-8 and stop-sequence pipeline without scanning
    // for <think> or <tool_call> tags (e.g., fallback raw text for an unparseable tool block).
    void feed_literal_text(std::string_view text, std::vector<OutputEvent>& out, bool flush_buffers = false) {
        if (stopped_) return;
        emit_text_pipeline(text, flush_buffers, out);
    }

    // Explicit mode switches for token-delimited protocols (such as Inkling2 special tokens).
    void enter_reasoning(std::vector<OutputEvent>& out) {
        if (stopped_) return;
        if (state_ == State::TEXT) {
            if (!buf_.empty()) {
                std::string tmp;
                tmp.swap(buf_);
                emit_text_pipeline(tmp, /*flush_buffers=*/true, out);
            } else {
                emit_text_pipeline({}, /*flush_buffers=*/true, out);
            }
            if (stopped_) return;
            strip_nl_pending_ = false;
        } else if (state_ == State::TOOL_CALL) {
            finish_tool_call(out);
        }
        state_ = State::REASONING;
    }

    void enter_text(std::vector<OutputEvent>& out) {
        if (stopped_) return;
        if (state_ == State::REASONING) {
            if (!buf_.empty()) {
                std::string tmp;
                tmp.swap(buf_);
                emit_reasoning_pipeline(tmp, /*flush_buffers=*/true, out);
            } else {
                emit_reasoning_pipeline({}, /*flush_buffers=*/true, out);
            }
        } else if (state_ == State::TOOL_CALL) {
            finish_tool_call(out);
        }
        state_ = State::TEXT;
    }

    void enter_tool_call(std::vector<OutputEvent>& out) {
        if (stopped_) return;
        if (state_ == State::REASONING) {
            if (!buf_.empty()) {
                std::string tmp;
                tmp.swap(buf_);
                emit_reasoning_pipeline(tmp, /*flush_buffers=*/true, out);
            } else {
                emit_reasoning_pipeline({}, /*flush_buffers=*/true, out);
            }
        } else if (state_ == State::TEXT) {
            if (!buf_.empty()) {
                std::string tmp;
                tmp.swap(buf_);
                emit_text_pipeline(tmp, /*flush_buffers=*/true, out);
            } else {
                emit_text_pipeline({}, /*flush_buffers=*/true, out);
            }
            if (stopped_) return;
            strip_nl_pending_ = false;
        } else {
            finish_tool_call(out);
        }
        emit(out, OutputEventKind::TOOL_CALL_START, {});
        state_ = State::TOOL_CALL;
    }

    void finish_tool_call(std::vector<OutputEvent>& out) {
        if (stopped_ || state_ != State::TOOL_CALL) return;
        if (!buf_.empty()) {
            std::string tmp;
            tmp.swap(buf_);
            emit_tool_pipeline(tmp, /*flush_buffers=*/true, out);
        } else {
            emit_tool_pipeline({}, /*flush_buffers=*/true, out);
        }
        emit(out, OutputEventKind::TOOL_CALL_END, {});
        state_ = State::TEXT;
    }

    void flush(std::vector<OutputEvent>& out) {
        if (stopped_) return;
        drain(/*final_flush=*/true, out);
        if (stopped_) return;
        emit_reasoning_pipeline({}, /*flush_buffers=*/true, out);
        if (stopped_) return;
        emit_tool_pipeline({}, /*flush_buffers=*/true, out);
        if (stopped_) return;
        emit_text_pipeline({}, /*flush_buffers=*/true, out);
    }

private:
    static constexpr std::string_view kThinkOpen  = "<think>";
    static constexpr std::string_view kThinkClose = "</think>";
    static constexpr std::string_view kToolOpen   = "<tool_call>";
    static constexpr std::string_view kToolClose  = "</tool_call>";

    static void emit(std::vector<OutputEvent>& out, OutputEventKind kind, std::string_view sv) {
        if (sv.empty() && (kind == OutputEventKind::TEXT_DELTA ||
                           kind == OutputEventKind::REASONING_DELTA ||
                           kind == OutputEventKind::TOOL_CALL_DELTA)) {
            return;
        }
        if (!out.empty() && out.back().kind == kind &&
            (kind == OutputEventKind::TEXT_DELTA ||
             kind == OutputEventKind::REASONING_DELTA ||
             kind == OutputEventKind::TOOL_CALL_DELTA)) {
            out.back().text.append(sv.data(), sv.size());
            return;
        }
        out.push_back(OutputEvent{kind, std::string(sv)});
    }

    void emit_reasoning_pipeline(std::string_view sv, bool flush_buffers, std::vector<OutputEvent>& out) {
        if (stopped_) return;
        if (!cfg_.validate_utf8) {
            emit(out, OutputEventKind::REASONING_DELTA, sv);
            return;
        }
        if (!sv.empty()) utf8_reasoning_buf_.append(sv.data(), sv.size());
        if (utf8_reasoning_buf_.empty()) return;
        std::string ready;
        ready.reserve(utf8_reasoning_buf_.size());
        drain_valid_utf8(utf8_reasoning_buf_, ready, flush_buffers);
        emit(out, OutputEventKind::REASONING_DELTA, ready);
    }

    void emit_tool_pipeline(std::string_view sv, bool flush_buffers, std::vector<OutputEvent>& out) {
        if (stopped_) return;
        if (!cfg_.validate_utf8) {
            emit(out, OutputEventKind::TOOL_CALL_DELTA, sv);
            return;
        }
        if (!sv.empty()) utf8_tool_buf_.append(sv.data(), sv.size());
        if (utf8_tool_buf_.empty()) return;
        std::string ready;
        ready.reserve(utf8_tool_buf_.size());
        drain_valid_utf8(utf8_tool_buf_, ready, flush_buffers);
        emit(out, OutputEventKind::TOOL_CALL_DELTA, ready);
    }

    void emit_text_pipeline(std::string_view sv, bool flush_buffers, std::vector<OutputEvent>& out) {
        if (stopped_) return;
        if (!sv.empty() && strip_nl_pending_) {
            size_t p = 0u;
            while (p < sv.size() && (sv[p] == '\n' || sv[p] == '\r')) ++p;
            if (p < sv.size()) {
                sv.remove_prefix(p);
                strip_nl_pending_ = false;
            } else {
                sv = {};
            }
        }

        std::string ready;
        if (cfg_.validate_utf8) {
            if (!sv.empty()) utf8_text_buf_.append(sv.data(), sv.size());
            if (!utf8_text_buf_.empty()) {
                ready.reserve(utf8_text_buf_.size());
                drain_valid_utf8(utf8_text_buf_, ready, flush_buffers);
            }
        } else {
            ready.assign(sv.data(), sv.size());
        }

        if (cfg_.stop_sequences.empty()) {
            emit(out, OutputEventKind::TEXT_DELTA, ready);
            return;
        }

        if (!ready.empty()) stop_buf_.append(ready);
        if (stop_buf_.empty()) return;

        size_t earliest = std::string::npos;
        const std::string* matched = nullptr;
        for (const auto& seq : cfg_.stop_sequences) {
            const size_t p = stop_buf_.find(seq);
            if (p != std::string::npos &&
                (p < earliest || (p == earliest && matched != nullptr && seq.size() < matched->size()))) {
                earliest = p;
                matched = &seq;
            }
        }
        if (earliest != std::string::npos) {
            if (earliest > 0u) {
                emit(out, OutputEventKind::TEXT_DELTA, std::string_view(stop_buf_.data(), earliest));
            }
            stop_buf_.clear();
            buf_.clear();
            utf8_text_buf_.clear();
            utf8_tool_buf_.clear();
            stopped_ = true;
            emit(out, OutputEventKind::STOP_HIT, matched ? std::string_view(*matched) : std::string_view{});
            return;
        }
        if (flush_buffers) {
            emit(out, OutputEventKind::TEXT_DELTA, stop_buf_);
            stop_buf_.clear();
            return;
        }
        size_t hold = 0u;
        for (const auto& seq : cfg_.stop_sequences) {
            hold = std::max(hold, partial_tag_overlap(stop_buf_, seq));
        }
        if (stop_buf_.size() > hold) {
            const size_t emit_len = stop_buf_.size() - hold;
            emit(out, OutputEventKind::TEXT_DELTA, std::string_view(stop_buf_.data(), emit_len));
            stop_buf_.erase(0u, emit_len);
        }
    }

    void drain(bool final_flush, std::vector<OutputEvent>& out) {
        while (!buf_.empty() && !stopped_) {
            std::string_view sv(buf_);
            if (state_ == State::TEXT) {
                const bool look_think = cfg_.parse_think_tags && cfg_.parse_think_open;
                const bool look_tool  = cfg_.parse_tool_calls;
                if (!look_think && !look_tool) {
                    std::string tmp;
                    tmp.swap(buf_);
                    emit_text_pipeline(tmp, final_flush, out);
                    break;
                }
                const size_t p_th = look_think ? sv.find(kThinkOpen) : std::string_view::npos;
                const size_t p_tc = look_tool  ? sv.find(kToolOpen)  : std::string_view::npos;
                if (p_th != std::string_view::npos && (p_tc == std::string_view::npos || p_th < p_tc)) {
                    emit_text_pipeline(sv.substr(0u, p_th), /*flush_buffers=*/true, out);
                    if (stopped_) break;
                    buf_.erase(0u, p_th + kThinkOpen.size());
                    strip_nl_pending_ = false;
                    state_ = State::REASONING;
                    continue;
                }
                if (p_tc != std::string_view::npos) {
                    emit_text_pipeline(sv.substr(0u, p_tc), /*flush_buffers=*/true, out);
                    if (stopped_) break;
                    buf_.erase(0u, p_tc + kToolOpen.size());
                    strip_nl_pending_ = false;
                    emit(out, OutputEventKind::TOOL_CALL_START, {});
                    state_ = State::TOOL_CALL;
                    continue;
                }
                size_t hold = 0u;
                if (!final_flush) {
                    if (look_think) hold = std::max(hold, partial_tag_overlap(sv, kThinkOpen));
                    if (look_tool)  hold = std::max(hold, partial_tag_overlap(sv, kToolOpen));
                }
                const size_t safe = sv.size() - hold;
                if (safe > 0u) {
                    emit_text_pipeline(sv.substr(0u, safe), final_flush, out);
                    if (stopped_) break;
                    buf_.erase(0u, safe);
                }
                break;
            } else if (state_ == State::REASONING) {
                if (!cfg_.parse_think_tags) {
                    std::string tmp;
                    tmp.swap(buf_);
                    emit_reasoning_pipeline(tmp, final_flush, out);
                    break;
                }
                const size_t p_cl = sv.find(kThinkClose);
                if (p_cl != std::string_view::npos) {
                    emit_reasoning_pipeline(sv.substr(0u, p_cl), /*flush_buffers=*/true, out);
                    buf_.erase(0u, p_cl + kThinkClose.size());
                    state_ = State::TEXT;
                    if (cfg_.strip_post_think_newlines) strip_nl_pending_ = true;
                    continue;
                }
                const size_t hold = final_flush ? 0u : partial_tag_overlap(sv, kThinkClose);
                const size_t safe = sv.size() - hold;
                if (safe > 0u) {
                    emit_reasoning_pipeline(sv.substr(0u, safe), final_flush, out);
                    buf_.erase(0u, safe);
                }
                break;
            } else { // State::TOOL_CALL
                if (!cfg_.parse_tool_calls) {
                    std::string tmp;
                    tmp.swap(buf_);
                    emit_tool_pipeline(tmp, final_flush, out);
                    break;
                }
                const size_t p_cl = sv.find(kToolClose);
                if (p_cl != std::string_view::npos) {
                    emit_tool_pipeline(sv.substr(0u, p_cl), /*flush_buffers=*/true, out);
                    buf_.erase(0u, p_cl + kToolClose.size());
                    emit(out, OutputEventKind::TOOL_CALL_END, {});
                    state_ = State::TEXT;
                    continue;
                }
                const size_t hold = final_flush ? 0u : partial_tag_overlap(sv, kToolClose);
                const size_t safe = sv.size() - hold;
                if (safe > 0u) {
                    emit_tool_pipeline(sv.substr(0u, safe), final_flush, out);
                    buf_.erase(0u, safe);
                }
                break;
            }
        }
    }

    OutputFsmConfig cfg_{};
    State           state_ = State::TEXT;
    std::string     buf_;
    std::string     utf8_text_buf_;
    std::string     utf8_reasoning_buf_;
    std::string     utf8_tool_buf_;
    std::string     stop_buf_;
    bool            strip_nl_pending_ = false;
    bool            stopped_ = false;
};

} // namespace mi::text
