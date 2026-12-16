// Pure C++20 chat-template formatting and incremental prefix-cached tokenization
// (Qwen3.5/3.8, Qwen4, Inkling2, LFM3, reasoning effort, tool formatting, and cache_control breakpoints).

#include "../core/tokenizer.hpp"
#include "../core/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mi {

namespace {

inline uint64_t hash_u64_mix(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ull;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebull;
    k ^= k >> 31;
    return k;
}

inline bool is_system_role(const std::string& role) {
    return role == "system" || role == "developer";
}

struct Hash128 {
    uint64_t h1 = 0xcbf29ce484222325ull;
    uint64_t h2 = 0x84222325cbf29ce4ull;
    size_t bytes = 0;

    void mix_u64(uint64_t v) {
        h1 = hash_u64_mix(h1 ^ (v + 0x9e3779b97f4a7c15ull));
        h2 = hash_u64_mix(h2 ^ ((v * 0xbf58476d1ce4e5b9ull) + 0x517cc1b727220a95ull));
    }

    void mix_bytes(std::string_view sv) {
        mix_u64(static_cast<uint64_t>(sv.size()));
        bytes += sv.size();
        const unsigned char* p = reinterpret_cast<const unsigned char*>(sv.data());
        const size_t n = sv.size();
        size_t i = 0;
        while (i + 8 <= n) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8);
            h1 ^= w;
            h1 *= 0x100000001b3ull;
            h1 ^= h1 >> 29;
            h2 ^= w + 0x9e3779b97f4a7c15ull;
            h2 *= 0x94d049bb133111ebull;
            h2 ^= h2 >> 31;
            i += 8;
        }
        if (i < n) {
            uint64_t tail = 0;
            std::memcpy(&tail, p + i, n - i);
            mix_u64(tail ^ (static_cast<uint64_t>(n - i) << 56));
        }
    }
};

// Hashes message content with explicit length and kind tags (never colliding text vs image parts).
// The cache_breakpoint flags are left out on purpose, so moving an Anthropic cache_control marker
// does not invalidate cached token slices.
inline void hash_chat_message(Hash128& h, const ChatMessage& m) {
    h.mix_bytes(m.role);
    h.mix_bytes(m.content);
    h.mix_bytes(m.reasoning_content);
    h.mix_bytes(m.name);
    h.mix_bytes(m.tool_call_id);
    h.mix_u64(static_cast<uint64_t>(m.tool_calls.size()));
    for (const auto& tc : m.tool_calls) {
        h.mix_bytes(tc.id);
        h.mix_bytes(tc.name);
        h.mix_bytes(tc.arguments_json);
    }
    h.mix_u64(static_cast<uint64_t>(m.parts.size()));
    for (const auto& p : m.parts) {
        const uint64_t flags = (p.is_image ? 1ull : 0ull) |
                               (static_cast<uint64_t>(static_cast<uint32_t>(p.image_tokens)) << 32);
        h.mix_u64(flags);
        h.mix_bytes(p.text);
    }
}

} // namespace

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::string trim_leading_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    return s.substr(a);
}

static std::string trim_trailing_ws(const std::string& s) {
    size_t b = s.size();
    while (b > 0 && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(0, b);
}

static std::string trim_leading_newlines(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == '\n' || s[a] == '\r')) ++a;
    return s.substr(a);
}

static std::string resolve_inkling_effort(const std::string& reasoning_effort) {
    static const std::unordered_map<std::string, std::string> eff_map = {
        {"none", "0"}, {"off", "0"}, {"minimal", "0.1"}, {"low", "0.2"},
        {"medium", "0.7"}, {"high", "0.9"}, {"xhigh", "0.99"}, {"max", "0.99"}
    };
    std::string key = trim_ws(reasoning_effort);
    if (key.empty()) return "0";
    auto eit = eff_map.find(key);
    if (eit != eff_map.end()) return eit->second;
    // Canonicalize numeric effort strings (e.g. "0.0", "-0.0", "0.00" -> "0"), to match chat_template.jinja.
    char* endp = nullptr;
    double num = Json::parse_c_double(key.c_str(), &endp);
    if (endp != key.c_str() && *endp == '\0' && std::isfinite(num)) {
        if (num == 0.0) return "0";
        std::string out;
        Json::format_double_into(out, num, /*python_repr=*/false);
        return out;
    }
    return key;
}

// Re-serializes a tool definition JSON with Python-style spacing (", ", ": ") and Python-repr floats
// when the model's chat template renders tools with Jinja `| tojson` (Defect #40).
static std::string format_spaced_python_tool_json(const std::string& raw) {
    try {
        const Json parsed = parse_json(raw);
        return parsed.dump(/*sort_keys=*/false, /*spaced=*/true, /*python_floats=*/true);
    } catch (...) {
        return raw;
    }
}

// The Inkling2 chat_template.jinja sorts only the top-level `args` keys (dictsort case_sensitive=true)
// and writes nested values with compact (",", ":") separators in insertion order.
static std::string format_inkling_tool_args_json(const std::string& arguments_json) {
    if (arguments_json.empty()) return "{}";
    try {
        Json parsed = parse_json(arguments_json);
        if (!parsed.is_object()) return "{}";
        const auto& obj = parsed.as_object();
        std::vector<const std::pair<std::string, Json>*> entries;
        entries.reserve(obj.size());
        for (const auto& kv : obj) entries.push_back(&kv);
        std::sort(entries.begin(), entries.end(),
                  [](const auto* a, const auto* b) { return a->first < b->first; });
        std::string out;
        out.reserve(arguments_json.size() + 8);
        out.push_back('{');
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i) out.push_back(',');
            Json::escape_string_into(out, entries[i]->first);
            out.push_back(':');
            entries[i]->second.dump_into(out, /*sort_keys=*/false, /*spaced=*/false, /*python_floats=*/true);
        }
        out.push_back('}');
        return out;
    } catch (...) {
        return "{}";
    }
}

struct IndexedParts {
    std::vector<ContentPart> parts;
    std::vector<size_t> orig_indices; // index into m.parts (empty when m.parts was empty)
};

static IndexedParts trimmed_message_parts_indexed(const ChatMessage& m) {
    IndexedParts res;
    if (m.parts.empty()) {
        std::string t = trim_ws(m.content);
        if (!t.empty()) {
            res.parts.push_back(ContentPart{false, std::move(t), 0, false});
        }
        return res;
    }
    std::vector<ContentPart> out = m.parts;
    // Trim leading whitespace up to the first image or non-empty text part.
    for (auto& p : out) {
        if (p.is_image) break;
        p.text = trim_leading_ws(p.text);
        if (!p.text.empty()) break;
    }
    // Trim trailing whitespace back to the last image or non-empty text part.
    for (auto it = out.rbegin(); it != out.rend(); ++it) {
        if (it->is_image) break;
        it->text = trim_trailing_ws(it->text);
        if (!it->text.empty()) break;
    }
    res.parts.reserve(out.size());
    res.orig_indices.reserve(out.size());
    for (size_t idx = 0; idx < out.size(); ++idx) {
        if (out[idx].is_image || !out[idx].text.empty()) {
            res.parts.push_back(std::move(out[idx]));
            res.orig_indices.push_back(idx);
        }
    }
    return res;
}

static std::vector<ContentPart> trimmed_message_parts(const ChatMessage& m) {
    return trimmed_message_parts_indexed(m).parts;
}

static std::string flatten_message_parts_str(const ChatMessage& m) {
    if (m.parts.empty()) return trim_ws(m.content);
    auto parts = trimmed_message_parts(m);
    std::string s;
    for (const auto& p : parts) {
        if (p.is_image) {
            s += "<|vision_start|>";
            for (int k = 0; k < p.image_tokens; ++k) s += "<|image_pad|>";
            s += "<|vision_end|>";
        } else {
            s += p.text;
        }
    }
    return s;
}

// When reasoning_content is empty and the content starts with <think>...</think>, moves that block to
// out_rc, so the template does not emit <think> twice. Text that only mentions "</think>" or has a
// <think> tag later on is left alone. Emptied leading parts stay in out_ip (with empty text) so
// part_tok_ends records orig_pi positions identically regardless of cache_breakpoint.
static void split_assistant_thinking(
    const ChatMessage& m,
    std::string& out_rc,
    IndexedParts& out_ip
) {
    out_rc = trim_ws(m.reasoning_content);
    out_ip = trimmed_message_parts_indexed(m);
    if (!out_rc.empty() || out_ip.parts.empty()) return;
    if (out_ip.parts[0].is_image) return;
    const std::string& t0 = out_ip.parts[0].text;
    if (t0.size() < 15u || t0.compare(0, 7, "<think>") != 0) return;
    size_t close_pos = t0.find("</think>", 7u);
    if (close_pos == std::string::npos) return;

    out_rc = trim_ws(t0.substr(7u, close_pos - 7u));
    std::string after = trim_leading_newlines(t0.substr(close_pos + 8u));
    if (after.empty()) {
        out_ip.parts[0].text.clear();
        for (size_t pi = 1u; pi < out_ip.parts.size(); ++pi) {
            if (out_ip.parts[pi].is_image) break;
            out_ip.parts[pi].text = trim_leading_newlines(out_ip.parts[pi].text);
            if (!out_ip.parts[pi].text.empty()) break;
        }
    } else {
        out_ip.parts[0].text = std::move(after);
    }
}

static size_t compute_qwen_last_query_index(const std::vector<ChatMessage>& messages) {
    if (messages.empty()) return 0;
    size_t last_query_index = messages.size() - 1;
    for (size_t rev = messages.size(); rev > 0; --rev) {
        const size_t idx = rev - 1;
        if (messages[idx].role == "user") {
            std::string uc = flatten_message_parts_str(messages[idx]);
            const bool is_tr = (uc.size() >= 31 &&
                                uc.compare(0, 15, "<tool_response>") == 0 &&
                                uc.compare(uc.size() - 16, 16, "</tool_response>") == 0);
            if (!is_tr) {
                last_query_index = idx;
                break;
            }
        }
    }
    return last_query_index;
}

// Qwen4 chat format (chat_template.jinja of Qwen4-35B-A3B): a first system block "Reasoning effort is set to <e>." with
// the tools, then every message in order (system and developer messages as blocks of their own; user, system and tool
// text untrimmed; assistant reasoning and content trimmed, as "<think>reasoning</think>content" plus the tool calls),
// a run of tool results reordered to the order of the assistant's calls when every tool_call_id resolves, and the
// generation prompt "<|im_start|>assistant\n<think>", closed at once when the effort is off. The effort maps the
// engine's levels onto the template's xhigh|high|low|off: none -> off, minimal and low -> low, medium and high -> high,
// xhigh and max -> xhigh. Message text is encoded as ordinary text, so it cannot produce control tokens.
static std::vector<int> encode_qwen4_chat(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                          bool add_generation_prompt, const std::string& reasoning_effort,
                                          const std::vector<std::string>& tools_json,
                                          size_t* out_system_prefix_len,
                                          std::vector<size_t>* out_cache_breakpoints,
                                          const std::vector<size_t>& tool_breakpoint_indices,
                                          std::vector<Tokenizer::PrefixCacheEntry>* cache_entries = nullptr,
                                          uint64_t* cache_tick = nullptr,
                                          size_t max_entries = 0) {
    std::string effort = "high";
    if (reasoning_effort == "none" || reasoning_effort == "off") effort = "off";
    else if (reasoning_effort == "low" || reasoning_effort == "minimal") effort = "low";
    else if (reasoning_effort == "xhigh" || reasoning_effort == "max") effort = "xhigh";

    std::vector<int> out;
    std::string text;
    auto flush = [&]() {
        if (text.empty()) return;
        const std::vector<int> ids = tok.encode(text, /*parse_special=*/false);
        out.insert(out.end(), ids.begin(), ids.end());
        text.clear();
    };
    auto special = [&](const char* tag) {
        flush();
        const std::vector<int> ids = tok.encode(tag, /*parse_special=*/true);
        out.insert(out.end(), ids.begin(), ids.end());
    };
    auto push_bp = [&](size_t pos) {
        if (out_cache_breakpoints && pos > 0 &&
            (out_cache_breakpoints->empty() || out_cache_breakpoints->back() != pos)) {
            out_cache_breakpoints->push_back(pos);
        }
    };
    // Defect #58: Qwen4's authoritative encoder tokenizes each segment separately, so message text
    // never shares a BPE run with an adjacent role header or trailing newline.
    auto content = [&](const ChatMessage& m, bool trim) {
        flush();
        if (m.parts.empty()) {
            text += trim ? trim_ws(m.content) : m.content;
            flush();
            return;
        }
        const std::vector<ContentPart> parts = trim ? trimmed_message_parts(m) : m.parts;
        for (const ContentPart& p : parts) {
            if (p.is_image) {
                special("<|vision_start|>");
                for (int k = 0; k < std::max(1, p.image_tokens); ++k) special("<|image_pad|>");
                special("<|vision_end|>");
            } else {
                text += p.text;
                flush();
            }
        }
    };

    // Tool results: a run of tool messages is put in the order of the latest assistant message's call ids when each of
    // them names one of those ids and has text content only; otherwise it keeps its order.
    std::vector<const ChatMessage*> order;
    order.reserve(messages.size());
    std::vector<std::string> call_ids;
    std::vector<std::pair<size_t, const ChatMessage*>> pending;
    bool unresolved = false;
    auto drain = [&]() {
        if (!unresolved)
            std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& pm : pending) order.push_back(pm.second);
        pending.clear();
        unresolved = false;
    };
    for (const ChatMessage& m : messages) {
        if (m.role != "tool") {
            drain();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const ToolCall& tc : m.tool_calls)
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
            }
            order.push_back(&m);
            continue;
        }
        for (const ContentPart& p : m.parts) unresolved = unresolved || p.is_image;
        size_t pos = SIZE_MAX;
        for (size_t j = 0; j < call_ids.size() && !m.tool_call_id.empty(); ++j)
            if (call_ids[j] == m.tool_call_id) { pos = j; break; }
        if (pos == SIZE_MAX) unresolved = true;
        pending.emplace_back(pos, &m);
    }
    drain();

    // Lossless prefix token cache for Qwen4 multi-turn conversations (reuses unchanged header + leading messages).
    constexpr size_t kQ4MaxCachedTokens = 262144u;
    const bool use_q4_cache = (cache_entries != nullptr && cache_tick != nullptr &&
                               (max_entries > 0u || !cache_entries->empty()));
    Hash128 hdr_hash;
    std::vector<Tokenizer::PrefixCacheEntry::MsgBoundary> cur_bounds;
    int best_idx = -1;
    size_t best_k = 0u;
    size_t reused_msgs = 0u;
    size_t sys_prefix_len = 0u;
    size_t header_tok_len = 0u;
    bool in_leading_sys = true;

    if (use_q4_cache) {
        hdr_hash.mix_bytes("qwen4_v3");
        hdr_hash.mix_bytes(effort);
        hdr_hash.mix_u64(static_cast<uint64_t>(tools_json.size()));
        for (const std::string& t : tools_json) hdr_hash.mix_bytes(t);

        cur_bounds.resize(order.size());
        Hash128 cum = hdr_hash;
        for (size_t idx = 0; idx < order.size(); ++idx) {
            hash_chat_message(cum, *order[idx]);
            cur_bounds[idx].cum_h1 = cum.h1;
            cur_bounds[idx].cum_h2 = cum.h2;
            cur_bounds[idx].cum_bytes = cum.bytes;
        }

        // Find best matching cached prefix entry.
        uint64_t best_tick = 0u;
        for (size_t ei = 0; ei < cache_entries->size(); ++ei) {
            const auto& e = (*cache_entries)[ei];
            if (e.header_h1 != hdr_hash.h1 || e.header_h2 != hdr_hash.h2 || e.header_bytes != hdr_hash.bytes) continue;
            size_t k = 0u;
            const size_t lim = std::min(e.boundaries.size(), cur_bounds.size());
            while (k < lim &&
                   e.boundaries[k].cum_h1 == cur_bounds[k].cum_h1 &&
                   e.boundaries[k].cum_h2 == cur_bounds[k].cum_h2 &&
                   e.boundaries[k].cum_bytes == cur_bounds[k].cum_bytes) {
                ++k;
            }
            if (best_idx < 0 || k > best_k || (k == best_k && e.lru_tick > best_tick)) {
                best_idx = static_cast<int>(ei);
                best_k = k;
                best_tick = e.lru_tick;
            }
        }
        if (best_idx >= 0) {
            const auto& best_entry = (*cache_entries)[static_cast<size_t>(best_idx)];
            const size_t copy_len = (best_k > 0u) ? best_entry.boundaries[best_k - 1u].tok_end
                                                  : best_entry.header_tok_len;
            if (best_entry.header_tok_len <= best_entry.tokens.size() &&
                copy_len <= best_entry.tokens.size()) {
                out.assign(best_entry.tokens.begin(), best_entry.tokens.begin() + static_cast<std::ptrdiff_t>(copy_len));
                reused_msgs = best_k;
                header_tok_len = best_entry.header_tok_len;
                sys_prefix_len = !tools_json.empty() ? best_entry.header_tok_len : 0u;
                if (!tools_json.empty() && !tool_breakpoint_indices.empty()) push_bp(best_entry.header_tok_len);
                for (size_t idx = 0; idx < best_k; ++idx) {
                    cur_bounds[idx].tok_end = best_entry.boundaries[idx].tok_end;
                    const ChatMessage& m = *order[idx];
                    bool has_img = false;
                    for (const ContentPart& p : m.parts) if (p.is_image) { has_img = true; break; }
                    if (in_leading_sys && !has_img && is_system_role(m.role)) {
                        sys_prefix_len = cur_bounds[idx].tok_end;
                    } else {
                        in_leading_sys = false;
                    }
                    const bool end_bp = m.cache_breakpoint || (!m.parts.empty() && m.parts.back().cache_breakpoint);
                    if (end_bp) push_bp(cur_bounds[idx].tok_end);
                }
            } else {
                best_idx = -1;
                best_k = 0u;
            }
        }
    }

    if (out.empty()) {
        special("<|im_start|>");
        text += "system\nReasoning effort is set to " + effort + ".";
        if (!tools_json.empty()) {
            text += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
                    "function signatures within <tools></tools> XML tags:\n<tools>\n";
            flush();
            for (const std::string& t : tools_json) {
                text += format_spaced_python_tool_json(t);
                flush();
                text += "\n";
                flush();
            }
            text += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
            special("<tool_call>");
            text += "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
            special("</tool_call>");
        }
        special("<|im_end|>");
        text += "\n";
        flush();
        header_tok_len = out.size();
        sys_prefix_len = !tools_json.empty() ? out.size() : 0u;
        if (!tools_json.empty() && !tool_breakpoint_indices.empty()) push_bp(out.size());
    }

    for (size_t idx = reused_msgs; idx < order.size(); ++idx) {
        const ChatMessage& m = *order[idx];
        if (m.role == "system" || m.role == "developer" || m.role == "user") {
            special("<|im_start|>");
            text += (m.role == "user" ? "user\n" : "system\n");
            content(m, /*trim=*/false);
            special("<|im_end|>");
            text += "\n";
            flush();
            bool has_img = false;
            for (const ContentPart& p : m.parts) {
                if (p.is_image) { has_img = true; break; }
            }
            if (in_leading_sys && !has_img && (m.role == "system" || m.role == "developer")) {
                sys_prefix_len = out.size();
            } else {
                in_leading_sys = false;
            }
        } else if (m.role == "assistant") {
            in_leading_sys = false;
            special("<|im_start|>");
            text += "assistant\n";
            special("<think>");
            text += trim_ws(m.reasoning_content);
            special("</think>");
            content(m, /*trim=*/true);
            for (const ToolCall& tc : m.tool_calls) {
                special("<tool_call>");
                text += "\n<function=" + tc.name + ">\n";
                if (!tc.arguments_json.empty()) {
                    try {
                        const Json args = parse_json(tc.arguments_json);
                        if (args.is_object()) {
                            for (const auto& [k, v] : args.as_object()) {
                                text += "<parameter=" + k + ">\n";
                                flush();
                                text += v.is_string()
                                    ? v.as_string()
                                    : v.dump(/*sort_keys=*/false, /*spaced=*/true, /*python_floats=*/true);
                                flush();
                                text += "\n</parameter>\n";
                                flush();
                            }
                        }
                    } catch (...) {}
                }
                text += "</function>\n";
                special("</tool_call>");
            }
            special("<|im_end|>");
            text += "\n";
            flush();
        } else if (m.role == "tool") {
            in_leading_sys = false;
            special("<|im_start|>");
            text += "tool\n";
            content(m, /*trim=*/false);
            text += "\n";
            special("<|im_end|>");
            text += "\n";
            flush();
        }
        if (use_q4_cache) cur_bounds[idx].tok_end = out.size();
        const bool end_bp = m.cache_breakpoint || (!m.parts.empty() && m.parts.back().cache_breakpoint);
        if (end_bp) push_bp(out.size());
    }

    if (use_q4_cache && max_entries > 0u && out.size() <= kQ4MaxCachedTokens) {
        const uint64_t tick = ++(*cache_tick);
        auto populate_entry = [&](Tokenizer::PrefixCacheEntry& dst) {
            dst.header_h1 = hdr_hash.h1;
            dst.header_h2 = hdr_hash.h2;
            dst.header_bytes = hdr_hash.bytes;
            dst.header_tok_len = header_tok_len;
            dst.sys_prefix_len = sys_prefix_len;
            dst.tokens = out;
            dst.boundaries = std::move(cur_bounds);
            dst.lru_tick = tick;
        };
        auto insert_or_evict = [&]() {
            Tokenizer::PrefixCacheEntry entry;
            populate_entry(entry);
            if (cache_entries->size() >= max_entries) {
                auto victim = std::min_element(cache_entries->begin(), cache_entries->end(),
                    [](const Tokenizer::PrefixCacheEntry& a, const Tokenizer::PrefixCacheEntry& b) {
                        return a.lru_tick < b.lru_tick;
                    });
                *victim = std::move(entry);
            } else {
                cache_entries->push_back(std::move(entry));
            }
        };
        if (best_idx >= 0) {
            auto& existing = (*cache_entries)[static_cast<size_t>(best_idx)];
            existing.lru_tick = tick;
            if (order.size() > best_k) {
                if (best_k == existing.boundaries.size()) {
                    existing.header_tok_len = header_tok_len;
                    existing.sys_prefix_len = sys_prefix_len;
                    existing.tokens = out;
                    existing.boundaries = std::move(cur_bounds);
                } else {
                    insert_or_evict();
                }
            }
        } else {
            insert_or_evict();
        }
    }

    if (out_system_prefix_len) *out_system_prefix_len = sys_prefix_len;
    if (add_generation_prompt) {
        special("<|im_start|>");
        text += "assistant\n";
        special("<think>");
        if (effort == "off") special("</think>");
    }
    flush();
    return out;
}

static std::string render_lfm3_value(const Json& v) {
    if (v.is_string()) return v.as_string();
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_null()) return "null";
    std::string out;
    if (v.is_object() || v.is_array()) {
        v.dump_into(out, /*sort_keys=*/false, /*spaced=*/true, /*python_floats=*/true);
    } else {
        v.dump_into(out, /*sort_keys=*/false, /*spaced=*/false, /*python_floats=*/true);
    }
    return out;
}

// Formats one tool definition per LFM3 chat_template.jinja `tool_to_json(tool)`:
// unwraps `tool.function` if present, drops `defer_loading`, skips tools with `defer_loading: true`,
// and emits JSON with `", "` / `": "` separators in key insertion order.
static std::string format_lfm3_tool_json(const std::string& raw, bool& out_skip) {
    out_skip = false;
    try {
        const Json parsed = parse_json(raw);
        if (!parsed.is_object()) return raw;
        if (parsed.contains("defer_loading") && parsed["defer_loading"].is_bool() && parsed["defer_loading"].as_bool()) {
            out_skip = true;
            return {};
        }
        const Json& fn = (parsed.contains("function") && parsed["function"].is_object()) ? parsed["function"] : parsed;
        if (fn.contains("defer_loading") && fn["defer_loading"].is_bool() && fn["defer_loading"].as_bool()) {
            out_skip = true;
            return {};
        }
        std::string out;
        out.reserve(raw.size() + 16);
        out.push_back('{');
        bool first = true;
        for (const auto& [k, v] : fn.as_object()) {
            if (k == "defer_loading") continue;
            if (!first) out += ", ";
            first = false;
            Json::escape_string_into(out, k);
            out += ": ";
            v.dump_into(out, /*sort_keys=*/false, /*spaced=*/true, /*python_floats=*/true);
        }
        out.push_back('}');
        return out;
    } catch (...) {
        return raw;
    }
}

// LFM3 chat format (chat_template.jinja of Liquid LFM3-1.7B):
//   - Starts with BOS token `<|startoftext|>`.
//   - Optional leading system + `<tools>...</tools>` block inside `<|im_start|>system\n...<|im_end|>\n`.
//   - Assistant messages strip reasoning before the last user turn (`preserve_thinking=false` default) and always
//     prefix with `<think>...</think>` immediately followed by content and XML `<tool_call>` blocks using LFM3's
//     dedicated added tokens (`<tool_call>`, `<function=`, `<parameter=`, `</parameter>`, `</function>`, `</tool_call>`).
//   - Adjacent `tool` messages sharing the same non-empty `tool_call_id` merge into one `<tool_response>` block.
//   - Generation prompt: `<|im_start|>assistant\n<think>` (thinking on) or `<|im_start|>assistant\n<think></think>` (off).
static std::vector<int> encode_lfm3_chat(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                         bool add_generation_prompt, const std::string& reasoning_effort,
                                         const std::vector<std::string>& tools_json,
                                         size_t* out_system_prefix_len,
                                         std::vector<size_t>* out_cache_breakpoints,
                                         const std::vector<size_t>& tool_breakpoint_indices,
                                         std::vector<Tokenizer::PrefixCacheEntry>* cache_entries = nullptr,
                                         uint64_t* cache_tick = nullptr,
                                         size_t max_entries = 0) {
    const bool enable_thinking = !(reasoning_effort == "none" || reasoning_effort == "off");

    std::vector<int> out;
    std::string text;
    auto flush = [&]() {
        if (text.empty()) return;
        const std::vector<int> ids = tok.encode(text, /*parse_special=*/false);
        out.insert(out.end(), ids.begin(), ids.end());
        text.clear();
    };
    auto special = [&](const char* tag) {
        flush();
        const std::vector<int> ids = tok.encode(tag, /*parse_special=*/true);
        out.insert(out.end(), ids.begin(), ids.end());
    };
    auto push_bp = [&](size_t pos) {
        if (out_cache_breakpoints && pos > 0 &&
            (out_cache_breakpoints->empty() || out_cache_breakpoints->back() != pos)) {
            out_cache_breakpoints->push_back(pos);
        }
    };
    auto flatten_lfm3_content = [&](const ChatMessage& m, bool trim) -> std::string {
        if (m.parts.empty()) return trim ? trim_ws(m.content) : m.content;
        const std::vector<ContentPart> parts = trim ? trimmed_message_parts(m) : m.parts;
        std::string s;
        for (const ContentPart& p : parts) {
            if (!p.is_image) s += p.text;
        }
        return s;
    };
    auto emit_content = [&](const ChatMessage& m, bool trim) {
        if (m.parts.empty()) {
            text += trim ? trim_ws(m.content) : m.content;
            return;
        }
        const std::vector<ContentPart> parts = trim ? trimmed_message_parts(m) : m.parts;
        for (const ContentPart& p : parts) {
            if (p.is_image) {
                special("<|vision_start|>");
                special("<|image|>");
                special("<|vision_end|>");
            } else {
                text += p.text;
            }
        }
    };

    size_t lead_sys_end = 0;
    while (lead_sys_end < messages.size() && is_system_role(messages[lead_sys_end].role)) {
        ++lead_sys_end;
    }
    const size_t n_body = messages.size() - lead_sys_end;

    ptrdiff_t last_user_k = -1;
    for (size_t k = 0; k < n_body; ++k) {
        if (messages[lead_sys_end + k].role == "user") {
            last_user_k = static_cast<ptrdiff_t>(k);
        }
    }

    std::vector<uint8_t> merge_with_next(n_body, 0u);
    for (size_t k = 0; k + 1 < n_body; ++k) {
        const ChatMessage& cur = messages[lead_sys_end + k];
        const ChatMessage& nxt = messages[lead_sys_end + k + 1];
        if (cur.role == "tool" && nxt.role == "tool" &&
            !cur.tool_call_id.empty() && cur.tool_call_id == nxt.tool_call_id) {
            merge_with_next[k] = 1u;
        }
    }

    bool lead_sys_has_bp = !tool_breakpoint_indices.empty();
    for (size_t i = 0; i < lead_sys_end && !lead_sys_has_bp; ++i) {
        const ChatMessage& m = messages[i];
        if (m.cache_breakpoint || (!m.parts.empty() && m.parts.back().cache_breakpoint)) {
            lead_sys_has_bp = true;
        }
    }

    // Lossless prefix token cache for LFM3 multi-turn conversations.
    constexpr size_t kLfm3MaxCachedTokens = 262144u;
    const bool use_lfm3_cache = (cache_entries != nullptr && cache_tick != nullptr &&
                                 (max_entries > 0u || !cache_entries->empty()));
    Hash128 hdr_hash;
    std::vector<Tokenizer::PrefixCacheEntry::MsgBoundary> cur_bounds;
    int best_idx = -1;
    size_t best_k = 0u;
    size_t reused_msgs = 0u;
    size_t sys_prefix_len = 0u;
    size_t header_tok_len = 0u;

    if (use_lfm3_cache) {
        hdr_hash.mix_bytes("lfm3_v1");
        hdr_hash.mix_u64(static_cast<uint64_t>(tools_json.size()));
        for (const std::string& t : tools_json) hdr_hash.mix_bytes(t);
        hdr_hash.mix_u64(static_cast<uint64_t>(lead_sys_end));
        for (size_t i = 0; i < lead_sys_end; ++i) hash_chat_message(hdr_hash, messages[i]);

        cur_bounds.resize(n_body);
        Hash128 cum = hdr_hash;
        for (size_t k = 0; k < n_body; ++k) {
            const ChatMessage& m = messages[lead_sys_end + k];
            hash_chat_message(cum, m);
            if (m.role == "assistant") {
                const bool keep_thinking = (static_cast<ptrdiff_t>(k) > last_user_k);
                cum.mix_u64(keep_thinking ? 1ull : 0ull);
            } else if (m.role == "tool") {
                cum.mix_u64(merge_with_next[k] ? 2ull : 0ull);
            }
            cur_bounds[k].cum_h1 = cum.h1;
            cur_bounds[k].cum_h2 = cum.h2;
            cur_bounds[k].cum_bytes = cum.bytes;
        }

        uint64_t best_tick = 0u;
        for (size_t ei = 0; ei < cache_entries->size(); ++ei) {
            const auto& e = (*cache_entries)[ei];
            if (e.header_h1 != hdr_hash.h1 || e.header_h2 != hdr_hash.h2 || e.header_bytes != hdr_hash.bytes) continue;
            size_t k = 0u;
            const size_t lim = std::min(e.boundaries.size(), cur_bounds.size());
            while (k < lim &&
                   e.boundaries[k].cum_h1 == cur_bounds[k].cum_h1 &&
                   e.boundaries[k].cum_h2 == cur_bounds[k].cum_h2 &&
                   e.boundaries[k].cum_bytes == cur_bounds[k].cum_bytes) {
                ++k;
            }
            // Never resume mid-way through a merged same-tool_call_id tool run.
            while (k > 0u && merge_with_next[k - 1u]) --k;
            if (best_idx < 0 || k > best_k || (k == best_k && e.lru_tick > best_tick)) {
                best_idx = static_cast<int>(ei);
                best_k = k;
                best_tick = e.lru_tick;
            }
        }
        if (best_idx >= 0) {
            const auto& best_entry = (*cache_entries)[static_cast<size_t>(best_idx)];
            const size_t copy_len = (best_k > 0u) ? best_entry.boundaries[best_k - 1u].tok_end
                                                  : best_entry.header_tok_len;
            if (best_entry.header_tok_len <= best_entry.tokens.size() &&
                copy_len <= best_entry.tokens.size()) {
                out.assign(best_entry.tokens.begin(), best_entry.tokens.begin() + static_cast<std::ptrdiff_t>(copy_len));
                reused_msgs = best_k;
                header_tok_len = best_entry.header_tok_len;
                sys_prefix_len = best_entry.sys_prefix_len;
                if (sys_prefix_len > 0u && lead_sys_has_bp) push_bp(sys_prefix_len);
                for (size_t k = 0; k < best_k; ++k) {
                    cur_bounds[k].tok_end = best_entry.boundaries[k].tok_end;
                    const ChatMessage& m = messages[lead_sys_end + k];
                    const bool end_bp = m.cache_breakpoint || (!m.parts.empty() && m.parts.back().cache_breakpoint);
                    if (end_bp) push_bp(cur_bounds[k].tok_end);
                }
            } else {
                best_idx = -1;
                best_k = 0u;
            }
        }
    }

    if (out.empty()) {
        special("<|startoftext|>");

        std::string sys_text;
        for (size_t i = 0; i < lead_sys_end; ++i) {
            std::string seg = flatten_lfm3_content(messages[i], /*trim=*/true);
            if (seg.empty()) continue;
            if (!sys_text.empty()) sys_text += "\n\n";
            sys_text += seg;
        }

        std::vector<std::string> tool_lines;
        tool_lines.reserve(tools_json.size());
        for (const std::string& tj : tools_json) {
            bool skip = false;
            std::string line = format_lfm3_tool_json(tj, skip);
            if (!skip && !line.empty()) tool_lines.push_back(std::move(line));
        }

        if (!sys_text.empty() || !tool_lines.empty()) {
            special("<|im_start|>");
            text += "system\n";
            if (!sys_text.empty()) text += sys_text;
            if (!tool_lines.empty()) {
                if (!sys_text.empty()) text += "\n\n";
                special("<tools>");
                text += "\n";
                for (size_t ti = 0; ti < tool_lines.size(); ++ti) {
                    if (ti > 0) text += "\n";
                    text += tool_lines[ti];
                }
                text += "\n";
                special("</tools>");
            }
            special("<|im_end|>");
            text += "\n";
            flush();
            sys_prefix_len = out.size();
            if (lead_sys_has_bp) push_bp(out.size());
        } else {
            flush();
            sys_prefix_len = 0u;
        }
        header_tok_len = out.size();
    }

    std::vector<std::string> carry_tool_items;
    for (size_t k = reused_msgs; k < n_body; ++k) {
        const ChatMessage& m = messages[lead_sys_end + k];
        if (m.role == "tool") {
            std::string tc = flatten_lfm3_content(m, /*trim=*/false);
            if (merge_with_next[k]) {
                if (!tc.empty()) carry_tool_items.push_back(std::move(tc));
            } else {
                special("<|im_start|>");
                text += "tool\n";
                if (!carry_tool_items.empty()) {
                    if (!tc.empty()) carry_tool_items.push_back(std::move(tc));
                    special("<tool_response>");
                    text += "\n";
                    for (size_t ci = 0; ci < carry_tool_items.size(); ++ci) {
                        if (ci > 0) text += "\n";
                        text += carry_tool_items[ci];
                    }
                    text += "\n";
                    special("</tool_response>");
                    carry_tool_items.clear();
                } else {
                    // Defect #41: untrusted tool output is always wrapped literally inside
                    // <tool_response>...</tool_response> and never scanned for control tags.
                    special("<tool_response>");
                    text += "\n";
                    text += tc;
                    text += "\n";
                    special("</tool_response>");
                }
                special("<|im_end|>");
                text += "\n";
                flush();
            }
        } else if (m.role == "assistant") {
            const bool keep_thinking = (static_cast<ptrdiff_t>(k) > last_user_k);
            special("<|im_start|>");
            text += "assistant\n";
            std::string raw_c = flatten_lfm3_content(m, /*trim=*/false);
            if (keep_thinking) {
                if (!m.reasoning_content.empty()) {
                    special("<think>");
                    text += m.reasoning_content;
                    special("</think>");
                    text += raw_c;
                } else if (raw_c.compare(0, 7, "<think>") == 0) {
                    const size_t cp = raw_c.find("</think>", 7u);
                    if (cp != std::string::npos) {
                        special("<think>");
                        text += raw_c.substr(7u, cp - 7u);
                        special("</think>");
                        text += raw_c.substr(cp + 8u);
                    } else {
                        special("<think>");
                        special("</think>");
                        text += raw_c;
                    }
                } else {
                    special("<think>");
                    special("</think>");
                    text += raw_c;
                }
            } else {
                if (raw_c.compare(0, 7, "<think>") == 0) {
                    const size_t cp = raw_c.find("</think>", 7u);
                    if (cp != std::string::npos) {
                        raw_c = trim_ws(raw_c.substr(cp + 8u));
                    }
                }
                special("<think>");
                special("</think>");
                text += raw_c;
            }
            for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                if (ti > 0) text += "\n\n";
                const ToolCall& tc = m.tool_calls[ti];
                special("<tool_call>");
                text += "\n";
                special("<function=");
                text += tc.name;
                text += ">\n";
                if (!tc.arguments_json.empty()) {
                    try {
                        const Json args = parse_json(tc.arguments_json);
                        if (args.is_object()) {
                            for (const auto& [ak, av] : args.as_object()) {
                                special("<parameter=");
                                text += ak;
                                text += ">\n";
                                text += render_lfm3_value(av);
                                text += "\n";
                                special("</parameter>");
                                text += "\n";
                            }
                        }
                    } catch (...) {}
                }
                special("</function>");
                text += "\n";
                special("</tool_call>");
            }
            special("<|im_end|>");
            text += "\n";
            flush();
        } else {
            special("<|im_start|>");
            text += is_system_role(m.role) ? "system" : m.role;
            text += "\n";
            emit_content(m, /*trim=*/true);
            special("<|im_end|>");
            text += "\n";
            flush();
        }
        if (use_lfm3_cache) cur_bounds[k].tok_end = out.size();
        const bool end_bp = m.cache_breakpoint || (!m.parts.empty() && m.parts.back().cache_breakpoint);
        if (end_bp) push_bp(out.size());
    }

    if (use_lfm3_cache && max_entries > 0u && out.size() <= kLfm3MaxCachedTokens) {
        const uint64_t tick = ++(*cache_tick);
        auto populate_entry = [&](Tokenizer::PrefixCacheEntry& dst) {
            dst.header_h1 = hdr_hash.h1;
            dst.header_h2 = hdr_hash.h2;
            dst.header_bytes = hdr_hash.bytes;
            dst.header_tok_len = header_tok_len;
            dst.sys_prefix_len = sys_prefix_len;
            dst.tokens = out;
            dst.boundaries = std::move(cur_bounds);
            dst.lru_tick = tick;
        };
        auto insert_or_evict = [&]() {
            Tokenizer::PrefixCacheEntry entry;
            populate_entry(entry);
            if (cache_entries->size() >= max_entries) {
                auto victim = std::min_element(cache_entries->begin(), cache_entries->end(),
                    [](const Tokenizer::PrefixCacheEntry& a, const Tokenizer::PrefixCacheEntry& b) {
                        return a.lru_tick < b.lru_tick;
                    });
                *victim = std::move(entry);
            } else {
                cache_entries->push_back(std::move(entry));
            }
        };
        if (best_idx >= 0) {
            auto& existing = (*cache_entries)[static_cast<size_t>(best_idx)];
            existing.lru_tick = tick;
            if (n_body > best_k) {
                if (best_k == existing.boundaries.size()) {
                    existing.header_tok_len = header_tok_len;
                    existing.sys_prefix_len = sys_prefix_len;
                    existing.tokens = out;
                    existing.boundaries = std::move(cur_bounds);
                } else {
                    insert_or_evict();
                }
            }
        } else {
            insert_or_evict();
        }
    }

    if (out_system_prefix_len) *out_system_prefix_len = sys_prefix_len;
    if (add_generation_prompt) {
        special("<|im_start|>");
        text += "assistant\n";
        special("<think>");
        if (!enable_thinking) special("</think>");
    }
    flush();
    return out;
}

std::vector<int> Tokenizer::encode_chat_template(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    const std::string& reasoning_effort,
    const std::vector<std::string>& tools_json,
    size_t* out_system_prefix_len,
    bool system_before_tools,
    std::vector<size_t>* out_cache_breakpoints,
    const std::vector<size_t>& tool_breakpoint_indices
) const {
    std::vector<PrefixCacheEntry> no_cache;
    uint64_t no_tick = 0;
    return encode_chat_template_cached(
        messages, add_generation_prompt, reasoning_effort, tools_json,
        out_system_prefix_len, system_before_tools, out_cache_breakpoints,
        tool_breakpoint_indices, no_cache, no_tick, /*max_entries=*/0);
}

static std::vector<int> encode_standard_chat(
    const Tokenizer& tok,
    const std::string& arch,
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    size_t* out_system_prefix_len)
{
    std::vector<int> out;
    auto emit_ctrl = [&](const std::string& s) {
        auto v = tok.encode(s, true);
        out.insert(out.end(), v.begin(), v.end());
    };
    auto emit_text = [&](const std::string& s) {
        auto v = tok.encode(s, false);
        out.insert(out.end(), v.begin(), v.end());
    };
    auto flatten_msg = [](const ChatMessage& m) -> std::string {
        if (!m.parts.empty()) {
            std::string s;
            for (const auto& p : m.parts) {
                if (!p.is_image) s += p.text;
            }
            return s;
        }
        return m.content;
    };

    if (arch == "llama") {
        emit_ctrl("<|begin_of_text|>");
        bool in_leading_sys = true;
        for (const auto& m : messages) {
            const std::string role = is_system_role(m.role) ? "system" : m.role;
            emit_ctrl("<|start_header_id|>");
            emit_text(role);
            emit_ctrl("<|end_header_id|>\n\n");
            emit_text(flatten_msg(m));
            emit_ctrl("<|eot_id|>");
            if (in_leading_sys && is_system_role(m.role)) {
                if (out_system_prefix_len) *out_system_prefix_len = out.size();
            } else {
                in_leading_sys = false;
            }
        }
        if (add_generation_prompt) {
            emit_ctrl("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        return out;
    }

    if (arch == "gemma" || arch == "gemma2" || arch == "gemma3") {
        emit_ctrl("<bos>");
        std::string pending_sys;
        for (const auto& m : messages) {
            if (is_system_role(m.role)) {
                if (!pending_sys.empty()) pending_sys += "\n\n";
                pending_sys += flatten_msg(m);
                continue;
            }
            const std::string role = (m.role == "assistant") ? "model" : "user";
            if (role == "model" && !pending_sys.empty()) {
                emit_ctrl("<start_of_turn>");
                emit_text("user\n");
                emit_text(pending_sys);
                emit_ctrl("<end_of_turn>\n");
                pending_sys.clear();
            }
            emit_ctrl("<start_of_turn>");
            emit_text(role + "\n");
            if (role == "user" && !pending_sys.empty()) {
                emit_text(pending_sys + "\n\n");
                pending_sys.clear();
            }
            emit_text(flatten_msg(m));
            emit_ctrl("<end_of_turn>\n");
        }
        if (!pending_sys.empty()) {
            emit_ctrl("<start_of_turn>");
            emit_text("user\n");
            emit_text(pending_sys);
            emit_ctrl("<end_of_turn>\n");
        }
        if (add_generation_prompt) {
            emit_ctrl("<start_of_turn>model\n");
        }
        return out;
    }

    // Mistral / Mixtral [INST] ... [/INST]
    emit_ctrl("<s>");
    std::string pending_sys;
    for (const auto& m : messages) {
        if (is_system_role(m.role)) {
            if (!pending_sys.empty()) pending_sys += "\n\n";
            pending_sys += flatten_msg(m);
            continue;
        }
        if (m.role == "assistant") {
            if (!pending_sys.empty()) {
                emit_ctrl("[INST]");
                emit_text(" " + pending_sys);
                emit_ctrl(" [/INST]");
                pending_sys.clear();
            }
            emit_text(flatten_msg(m));
            emit_ctrl("</s>");
        } else {
            emit_ctrl("[INST]");
            std::string body = " ";
            if (!pending_sys.empty()) {
                body += pending_sys + "\n\n";
                pending_sys.clear();
            }
            body += flatten_msg(m);
            emit_text(body);
            emit_ctrl(" [/INST]");
        }
    }
    if (!pending_sys.empty()) {
        emit_ctrl("[INST]");
        emit_text(" " + pending_sys);
        emit_ctrl(" [/INST]");
    }
    return out;
}

std::vector<int> Tokenizer::encode_chat_template_cached(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    const std::string& reasoning_effort,
    const std::vector<std::string>& tools_json,
    size_t* out_system_prefix_len,
    bool system_before_tools,
    std::vector<size_t>* out_cache_breakpoints,
    const std::vector<size_t>& tool_breakpoint_indices,
    std::vector<PrefixCacheEntry>& cache_entries,
    uint64_t& cache_tick,
    size_t max_entries
) const {
    if (out_system_prefix_len) *out_system_prefix_len = 0;
    if (out_cache_breakpoints) out_cache_breakpoints->clear();
    if (arch_ == "qwen4") {
        return encode_qwen4_chat(*this, messages, add_generation_prompt, reasoning_effort, tools_json,
                                 out_system_prefix_len, out_cache_breakpoints, tool_breakpoint_indices,
                                 &cache_entries, &cache_tick, max_entries);
    }
    if (arch_ == "lfm3") {
        return encode_lfm3_chat(*this, messages, add_generation_prompt, reasoning_effort, tools_json,
                                out_system_prefix_len, out_cache_breakpoints, tool_breakpoint_indices,
                                &cache_entries, &cache_tick, max_entries);
    }
    if (arch_ == "llama" || arch_ == "gemma" || arch_ == "gemma2" || arch_ == "gemma3" ||
        arch_ == "mistral" || arch_ == "mixtral") {
        return encode_standard_chat(*this, arch_, messages, add_generation_prompt, out_system_prefix_len);
    }

    constexpr size_t kMaxCachedTokens = 262144u;
    const bool track_bps = (out_cache_breakpoints != nullptr);
    const bool track_spans = (track_bps || max_entries > 0);
    const bool use_cache = (max_entries > 0 || !cache_entries.empty());
    const bool is_inkling = (arch_ == "inkling2");
    const bool is_qwen2 = (arch_ == "qwen2" || arch_ == "qwen2_moe");
    const bool qwen_supports_thinking = !is_qwen2;

    size_t lead_sys_end = 0;
    while (lead_sys_end < messages.size() && is_system_role(messages[lead_sys_end].role)) {
        ++lead_sys_end;
    }
    const size_t n_body = messages.size() - lead_sys_end;
    const size_t last_query_index = (!is_inkling && qwen_supports_thinking && !qwen_preserve_thinking_)
        ? compute_qwen_last_query_index(messages) : 0;

    auto resolve_inkling_role_suffix = [&](size_t idx) -> std::string {
        const auto& m = messages[idx];
        if (m.role == "tool") {
            if (!m.name.empty()) return m.name;
            if (!m.tool_call_id.empty()) {
                for (const auto& prev : messages) {
                    if (prev.role == "assistant") {
                        for (const auto& tc : prev.tool_calls) {
                            if (tc.id == m.tool_call_id && !tc.name.empty()) {
                                return tc.name;
                            }
                        }
                    }
                }
            }
            return {};
        }
        if (m.role == "assistant" && !m.name.empty()) return m.name;
        return {};
    };

    Hash128 hdr_hash;
    std::vector<uint64_t> msg_h1, msg_h2;
    std::vector<size_t> msg_bytes;
    int best_idx = -1;
    size_t best_matched = 0;

    if (use_cache) {
        hdr_hash.mix_bytes(arch_);
        hdr_hash.mix_bytes(reasoning_effort);
        hdr_hash.mix_u64((system_before_tools ? 1ull : 0ull) |
                         (qwen_has_reasoning_effort_ ? 4ull : 0ull) |
                         (qwen_preserve_thinking_ ? 8ull : 0ull));
        hdr_hash.mix_u64(static_cast<uint64_t>(tools_json.size()));
        for (const auto& tj : tools_json) hdr_hash.mix_bytes(tj);
        hdr_hash.mix_u64(static_cast<uint64_t>(lead_sys_end));
        for (size_t i = 0; i < lead_sys_end; ++i) {
            hash_chat_message(hdr_hash, messages[i]);
        }

        msg_h1.resize(n_body);
        msg_h2.resize(n_body);
        msg_bytes.resize(n_body);
        Hash128 cum = hdr_hash;
        for (size_t k = 0; k < n_body; ++k) {
            const size_t i = lead_sys_end + k;
            hash_chat_message(cum, messages[i]);
            if (is_inkling) {
                cum.mix_bytes(resolve_inkling_role_suffix(i));
            } else {
                // Hash tool adjacency for tool messages only, so the assistant message before them still matches.
                if (messages[i].role == "tool") {
                    const bool prev_is_tool = (i > lead_sys_end && messages[i - 1].role == "tool");
                    const bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
                    cum.mix_u64((prev_is_tool ? 1ull : 0ull) | (next_is_tool ? 2ull : 0ull));
                } else if (messages[i].role == "assistant") {
                    const bool emit_think = qwen_supports_thinking && (qwen_preserve_thinking_ || (i > last_query_index));
                    cum.mix_u64(emit_think ? 4ull : 0ull);
                }
            }
            msg_h1[k] = cum.h1;
            msg_h2[k] = cum.h2;
            msg_bytes[k] = cum.bytes;
        }

        size_t best_tok_end = 0;
        uint64_t best_tick = 0;
        for (size_t ei = 0; ei < cache_entries.size(); ++ei) {
            const auto& e = cache_entries[ei];
            if (e.header_h1 != hdr_hash.h1 || e.header_h2 != hdr_hash.h2 || e.header_bytes != hdr_hash.bytes) {
                continue;
            }
            size_t m = 0;
            const size_t lim = std::min(n_body, e.boundaries.size());
            while (m < lim &&
                   e.boundaries[m].cum_h1 == msg_h1[m] &&
                   e.boundaries[m].cum_h2 == msg_h2[m] &&
                   e.boundaries[m].cum_bytes == msg_bytes[m]) {
                ++m;
            }
            const size_t tok_end = (m > 0) ? e.boundaries[m - 1].tok_end : e.header_tok_len;
            if (best_idx < 0 ||
                tok_end > best_tok_end ||
                (tok_end == best_tok_end && m > best_matched) ||
                (tok_end == best_tok_end && m == best_matched && e.lru_tick > best_tick)) {
                best_idx = static_cast<int>(ei);
                best_matched = m;
                best_tok_end = tok_end;
                best_tick = e.lru_tick;
            }
        }
    }

    struct HeaderSpanMeta {
        bool sys_has_img = false;
        size_t sys_before_tools_bp = 0;
        size_t tools_block_end_bp = 0;
        std::vector<size_t> sys_seg_tok_ends;
        std::vector<std::vector<size_t>> sys_part_tok_ends;
        std::vector<size_t> tool_tok_ends;
    };

    std::vector<int> out;
    std::vector<size_t> bps;
    std::vector<PrefixCacheEntry::MsgBoundary> boundaries;
    HeaderSpanMeta hdr_meta;
    size_t header_tok_len = 0;
    size_t sys_prefix_len = 0;
    size_t start_body = 0;

    auto push_bp = [&](size_t tok_pos) {
        if (tok_pos > 0 && (bps.empty() || bps.back() != tok_pos)) {
            bps.push_back(tok_pos);
        }
    };

    auto emit_header_bps = [&]() {
        if (!track_bps || hdr_meta.sys_has_img) return;
        std::vector<size_t> hbps;
        for (size_t i = 0; i < lead_sys_end; ++i) {
            const auto& m = messages[i];
            if (m.parts.size() >= 2 &&
                i < hdr_meta.sys_part_tok_ends.size() &&
                hdr_meta.sys_part_tok_ends[i].size() == m.parts.size()) {
                for (size_t pi = 0; pi + 1 < m.parts.size(); ++pi) {
                    if (m.parts[pi].cache_breakpoint && hdr_meta.sys_part_tok_ends[i][pi] > 0) {
                        hbps.push_back(hdr_meta.sys_part_tok_ends[i][pi]);
                    }
                }
            }
            const bool end_bp = m.cache_breakpoint || (!m.parts.empty() && m.parts.back().cache_breakpoint);
            if (end_bp && i < hdr_meta.sys_seg_tok_ends.size() && hdr_meta.sys_seg_tok_ends[i] > 0) {
                hbps.push_back(hdr_meta.sys_seg_tok_ends[i]);
            }
        }
        if (is_inkling) {
            if (!tool_breakpoint_indices.empty() && hdr_meta.tools_block_end_bp > 0) {
                hbps.push_back(hdr_meta.tools_block_end_bp);
            }
        } else {
            if (system_before_tools && !tools_json.empty() && hdr_meta.sys_before_tools_bp > 0) {
                hbps.push_back(hdr_meta.sys_before_tools_bp);
            }
            for (size_t bi : tool_breakpoint_indices) {
                if (bi + 1 < tools_json.size()) {
                    if (bi < hdr_meta.tool_tok_ends.size() && hdr_meta.tool_tok_ends[bi] > 0) {
                        hbps.push_back(hdr_meta.tool_tok_ends[bi]);
                    }
                } else if (bi + 1 == tools_json.size() && hdr_meta.tools_block_end_bp > 0) {
                    hbps.push_back(hdr_meta.tools_block_end_bp);
                }
            }
        }
        std::sort(hbps.begin(), hbps.end());
        for (size_t p : hbps) push_bp(p);
    };

    auto emit_msg_bps = [&](const ChatMessage& m, const PrefixCacheEntry::MsgBoundary& b) {
        if (!track_bps || !b.emitted) return;
        if (!m.parts.empty() && b.part_tok_ends.size() == m.parts.size()) {
            for (size_t pi = 0; pi + 1 < m.parts.size(); ++pi) {
                if (m.parts[pi].cache_breakpoint && b.part_tok_ends[pi] > 0) {
                    push_bp(b.part_tok_ends[pi]);
                }
            }
            if (m.role == "assistant" && !m.tool_calls.empty() &&
                m.parts.back().cache_breakpoint && b.part_tok_ends.back() > 0) {
                push_bp(b.part_tok_ends.back());
            }
        }
        const bool end_bp = m.cache_breakpoint || (!m.parts.empty() && m.parts.back().cache_breakpoint);
        if (end_bp) {
            push_bp(b.tok_end);
        }
    };

    if (best_idx >= 0) {
        const auto& hit = cache_entries[static_cast<size_t>(best_idx)];
        sys_prefix_len = hit.sys_prefix_len;
        header_tok_len = hit.header_tok_len;
        hdr_meta.sys_has_img = hit.sys_has_img;
        hdr_meta.sys_before_tools_bp = hit.sys_before_tools_bp;
        hdr_meta.tools_block_end_bp = hit.tools_block_end_bp;
        hdr_meta.sys_seg_tok_ends = hit.sys_seg_tok_ends;
        hdr_meta.sys_part_tok_ends = hit.sys_part_tok_ends;
        hdr_meta.tool_tok_ends = hit.tool_tok_ends;

        emit_header_bps();

        if (best_matched > 0) {
            const auto& b = hit.boundaries[best_matched - 1];
            out.reserve(b.tok_end + 64u);
            out.assign(hit.tokens.begin(), hit.tokens.begin() + static_cast<std::ptrdiff_t>(b.tok_end));
            if (track_bps) {
                for (size_t k = 0; k < best_matched; ++k) {
                    emit_msg_bps(messages[lead_sys_end + k], hit.boundaries[k]);
                }
            }
            if (max_entries > 0) {
                boundaries.reserve(n_body);
                boundaries.assign(hit.boundaries.begin(), hit.boundaries.begin() + static_cast<std::ptrdiff_t>(best_matched));
            }
        } else {
            out.reserve(hit.header_tok_len + 64u);
            out.assign(hit.tokens.begin(), hit.tokens.begin() + static_cast<std::ptrdiff_t>(hit.header_tok_len));
            if (max_entries > 0) boundaries.reserve(n_body);
        }
        start_body = best_matched;
    } else if (max_entries > 0) {
        boundaries.reserve(n_body);
    }

    // Tokenization helpers with mark tracking. A mark records a byte offset inside `ord_buf` and becomes
    // a token offset when the buffer is next flushed. A mark never forces a flush, so the token IDs are
    // the same whether or not breakpoints are tracked.
    enum class MarkKind : uint8_t {
        SYS_SEG_END,
        SYS_PART_END,
        SYS_BEFORE_TOOLS,
        TOOL_END,
        TOOLS_BLOCK_END,
        MSG_PART_END,
    };
    struct PendingMark {
        size_t byte_off = 0;
        MarkKind kind = MarkKind::MSG_PART_END;
        size_t idx1 = 0;
        size_t idx2 = 0;
    };

    BpeScratch& scratch = acquire_tls_scratch();
    std::string ord_buf;
    std::vector<PendingMark> pending_marks;
    std::vector<size_t> mark_bytes_scratch;
    std::vector<size_t> mark_toks_scratch;
    std::vector<size_t> cur_part_tok_ends;

    auto apply_mark_tok = [&](const PendingMark& pm, size_t tok_pos) {
        switch (pm.kind) {
            case MarkKind::SYS_SEG_END:
                if (pm.idx1 < hdr_meta.sys_seg_tok_ends.size()) hdr_meta.sys_seg_tok_ends[pm.idx1] = tok_pos;
                break;
            case MarkKind::SYS_PART_END:
                if (pm.idx1 < hdr_meta.sys_part_tok_ends.size() && pm.idx2 < hdr_meta.sys_part_tok_ends[pm.idx1].size()) {
                    hdr_meta.sys_part_tok_ends[pm.idx1][pm.idx2] = tok_pos;
                }
                break;
            case MarkKind::SYS_BEFORE_TOOLS:
                hdr_meta.sys_before_tools_bp = tok_pos;
                break;
            case MarkKind::TOOL_END:
                if (pm.idx1 < hdr_meta.tool_tok_ends.size()) hdr_meta.tool_tok_ends[pm.idx1] = tok_pos;
                break;
            case MarkKind::TOOLS_BLOCK_END:
                hdr_meta.tools_block_end_bp = tok_pos;
                break;
            case MarkKind::MSG_PART_END:
                if (pm.idx1 < cur_part_tok_ends.size()) cur_part_tok_ends[pm.idx1] = tok_pos;
                break;
        }
    };

    auto add_mark = [&](MarkKind kind, size_t idx1 = 0, size_t idx2 = 0) {
        if (!track_spans) return;
        PendingMark pm{ord_buf.size(), kind, idx1, idx2};
        if (ord_buf.empty()) {
            apply_mark_tok(pm, out.size());
        } else {
            pending_marks.push_back(pm);
        }
    };

    auto flush_ord = [&]() {
        if (!ord_buf.empty()) {
            if (pending_marks.empty()) {
                encode_ordinary_with_scratch(ord_buf, out, scratch);
            } else {
                mark_bytes_scratch.resize(pending_marks.size());
                for (size_t i = 0; i < pending_marks.size(); ++i) {
                    mark_bytes_scratch[i] = pending_marks[i].byte_off;
                }
                encode_ordinary_with_scratch(ord_buf, out, scratch, &mark_bytes_scratch, &mark_toks_scratch);
                for (size_t i = 0; i < pending_marks.size(); ++i) {
                    apply_mark_tok(pending_marks[i], mark_toks_scratch[i]);
                }
                pending_marks.clear();
            }
            ord_buf.clear();
        } else if (!pending_marks.empty()) {
            for (const auto& pm : pending_marks) apply_mark_tok(pm, out.size());
            pending_marks.clear();
        }
    };

    auto push_ord = [&](std::string_view sv) {
        if (!sv.empty()) ord_buf.append(sv.data(), sv.size());
    };
    auto push_added = [&](const std::string& tag) {
        flush_ord();
        auto it = added_to_id_.find(tag);
        if (it != added_to_id_.end()) {
            out.push_back(it->second);
        } else {
            auto ids = encode(tag, true);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    };
    auto push_image = [&](int n_tokens) {
        flush_ord();
        push_added("<|vision_start|>");
        auto pit = added_to_id_.find("<|image_pad|>");
        if (pit != added_to_id_.end()) {
            out.insert(out.end(), static_cast<size_t>(std::max(0, n_tokens)), pit->second);
        } else {
            for (int k = 0; k < n_tokens; ++k) push_added("<|image_pad|>");
        }
        push_added("<|vision_end|>");
    };
    auto push_inkling_image = [&](int n_tokens) {
        flush_ord();
        push_added("<|content_image|>");
        const int count = std::max(1, n_tokens);
        auto pit = added_to_id_.find("<|unused_200054|>");
        if (pit != added_to_id_.end()) {
            out.insert(out.end(), static_cast<size_t>(count), pit->second);
        } else {
            for (int k = 0; k < count; ++k) push_added("<|unused_200054|>");
        }
        push_added("<|end_message|>");
    };
    auto push_indexed_parts = [&](const IndexedParts& ip, bool track_msg_parts, bool is_sys_part, size_t sys_msg_idx) {
        const bool want_marks = track_spans && !ip.orig_indices.empty() &&
                                (is_sys_part ? (messages[sys_msg_idx].parts.size() >= 2) : track_msg_parts);
        for (size_t pi = 0; pi < ip.parts.size(); ++pi) {
            const auto& p = ip.parts[pi];
            if (p.is_image) push_image(p.image_tokens);
            else push_ord(p.text);
            if (want_marks) {
                const size_t orig_pi = ip.orig_indices[pi];
                if (is_sys_part) add_mark(MarkKind::SYS_PART_END, sys_msg_idx, orig_pi);
                else add_mark(MarkKind::MSG_PART_END, orig_pi);
            }
        }
    };
    auto forward_fill_part_ends = [](std::vector<size_t>& ends) {
        for (size_t pi = 1; pi < ends.size(); ++pi) {
            if (ends[pi] == 0) ends[pi] = ends[pi - 1];
        }
    };

    auto save_cache_entry = [&]() {
        if (max_entries == 0 || out.size() > kMaxCachedTokens) return;
        const uint64_t tick = ++cache_tick;
        auto populate_entry = [&](PrefixCacheEntry& entry) {
            entry.header_h1 = hdr_hash.h1;
            entry.header_h2 = hdr_hash.h2;
            entry.header_bytes = hdr_hash.bytes;
            entry.header_tok_len = header_tok_len;
            entry.sys_prefix_len = sys_prefix_len;
            entry.sys_has_img = hdr_meta.sys_has_img;
            entry.sys_before_tools_bp = hdr_meta.sys_before_tools_bp;
            entry.tools_block_end_bp = hdr_meta.tools_block_end_bp;
            entry.sys_seg_tok_ends = hdr_meta.sys_seg_tok_ends;
            entry.sys_part_tok_ends = hdr_meta.sys_part_tok_ends;
            entry.tool_tok_ends = hdr_meta.tool_tok_ends;
            entry.boundaries = std::move(boundaries);
            entry.tokens = out;
            entry.lru_tick = tick;
        };
        if (best_idx >= 0) {
            auto& existing = cache_entries[static_cast<size_t>(best_idx)];
            existing.lru_tick = tick;
            if (n_body > best_matched) {
                if (best_matched == existing.boundaries.size()) {
                    existing.tokens = out;
                    existing.boundaries = std::move(boundaries);
                } else {
                    PrefixCacheEntry entry;
                    populate_entry(entry);
                    if (cache_entries.size() >= max_entries) {
                        auto victim = std::min_element(cache_entries.begin(), cache_entries.end(),
                                                       [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                                                           return a.lru_tick < b.lru_tick;
                                                       });
                        *victim = std::move(entry);
                    } else {
                        cache_entries.push_back(std::move(entry));
                    }
                }
            }
        } else {
            PrefixCacheEntry entry;
            populate_entry(entry);
            if (cache_entries.size() >= max_entries) {
                auto victim = std::min_element(cache_entries.begin(), cache_entries.end(),
                                               [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                                                   return a.lru_tick < b.lru_tick;
                                               });
                *victim = std::move(entry);
            } else {
                cache_entries.push_back(std::move(entry));
            }
        }
    };

    if (is_inkling) {
        std::string eff_val = resolve_inkling_effort(reasoning_effort);

        auto emit_inkling_msg = [&](size_t idx, bool is_leading_sys) {
            const auto& m = messages[idx];
            const char* role_tok = "<|message_user|>";
            if (is_system_role(m.role)) role_tok = "<|message_system|>";
            else if (m.role == "assistant") role_tok = "<|message_model|>";
            else if (m.role == "tool") role_tok = "<|message_tool|>";

            std::string role_suffix = resolve_inkling_role_suffix(idx);
            if (!is_leading_sys) {
                cur_part_tok_ends.clear();
                if (track_spans && m.parts.size() >= 2) cur_part_tok_ends.assign(m.parts.size(), 0);
            } else if (track_spans && m.parts.size() >= 2 && idx < hdr_meta.sys_part_tok_ends.size()) {
                hdr_meta.sys_part_tok_ends[idx].assign(m.parts.size(), 0);
            }

            if (m.role == "assistant" && !m.reasoning_content.empty()) {
                push_added(role_tok);
                push_ord(role_suffix);
                push_added("<|content_thinking|>");
                push_ord(m.reasoning_content);
                push_added("<|end_message|>");
            }

            if (!m.parts.empty()) {
                // Each part is emitted as its own message, untrimmed, as the Inkling2 chat_template.jinja does.
                for (size_t pi = 0; pi < m.parts.size(); ++pi) {
                    const auto& p = m.parts[pi];
                    push_added(role_tok);
                    push_ord(role_suffix);
                    if (p.is_image) {
                        if (is_leading_sys) hdr_meta.sys_has_img = true;
                        push_inkling_image(p.image_tokens);
                    } else {
                        push_added("<|content_text|>");
                        push_ord(p.text);
                        push_added("<|end_message|>");
                    }
                    if (track_spans && m.parts.size() >= 2) {
                        if (is_leading_sys && idx < hdr_meta.sys_part_tok_ends.size()) {
                            hdr_meta.sys_part_tok_ends[idx][pi] = out.size();
                        } else if (!is_leading_sys) {
                            cur_part_tok_ends[pi] = out.size();
                        }
                    }
                }
            } else if (!m.content.empty() || !(m.role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty()))) {
                push_added(role_tok);
                push_ord(role_suffix);
                push_added("<|content_text|>");
                push_ord(m.content);
                push_added("<|end_message|>");
            }

            if (m.role == "assistant" && !m.tool_calls.empty()) {
                for (const auto& tc : m.tool_calls) {
                    std::string args_str = format_inkling_tool_args_json(tc.arguments_json);
                    // The Inkling2 chat_template.jinja writes {"name":...,"args":...} in this key order.
                    std::string invoke_json = "{\"name\":" + Json::escape_string(tc.name) +
                                              ",\"args\":" + args_str + "}";
                    push_added("<|message_model|>");
                    push_ord(tc.name);
                    push_added("<|content_invoke_tool_json|>");
                    push_ord(invoke_json);
                    push_added("<|end_message|>");
                }
            }
            if (m.role == "assistant") {
                push_added("<|content_model_end_sampling|>");
            }
            flush_ord();
            if (is_leading_sys && track_spans && idx < hdr_meta.sys_seg_tok_ends.size()) {
                hdr_meta.sys_seg_tok_ends[idx] = out.size();
            }
        };

        if (best_idx < 0) {
            bool has_leading_sys = (!tools_json.empty() || lead_sys_end > 0);
            if (track_spans) {
                hdr_meta.sys_seg_tok_ends.assign(lead_sys_end, 0);
                hdr_meta.sys_part_tok_ends.resize(lead_sys_end);
            }

            if (!tools_json.empty()) {
                Json::Array specs;
                for (const auto& tj : tools_json) {
                    try {
                        Json t = parse_json(tj);
                        const Json& fn = t.contains("function") ? t["function"] : t;
                        Json::Object spec;
                        spec["description"] = fn.contains("description") && fn["description"].is_string()
                            ? fn["description"].as_string() : "";
                        spec["name"] = fn.contains("name") ? fn["name"].as_string() : "";
                        spec["parameters"] = fn.contains("parameters") ? fn["parameters"] : Json(Json::Object{});
                        spec["type"] = t.contains("type") && t["type"].is_string() ? t["type"].as_string() : "function";
                        specs.push_back(Json(std::move(spec)));
                    } catch (...) {}
                }
                push_added("<|message_system|>");
                push_ord("tool_declare");
                push_added("<|content_xml|>");
                push_ord(Json(std::move(specs)).dump(/*sort_keys=*/true, /*spaced=*/false, /*python_floats=*/true));
                push_added("<|end_message|>");
                if (track_spans) hdr_meta.tools_block_end_bp = out.size();
            }

            for (size_t idx = 0; idx < lead_sys_end; ++idx) {
                emit_inkling_msg(idx, /*is_leading_sys=*/true);
            }

            // The thinking effort block follows the leading system messages, even when no message comes after it.
            push_added("<|message_system|>");
            push_added("<|content_text|>");
            push_ord("Thinking effort level: ");
            push_ord(eff_val);
            push_added("<|end_message|>");
            flush_ord();

            if (has_leading_sys && !hdr_meta.sys_has_img) {
                sys_prefix_len = out.size();
            }
            header_tok_len = out.size();
            emit_header_bps();
        }

        for (size_t k = start_body; k < n_body; ++k) {
            const size_t i = lead_sys_end + k;
            const size_t tok_before = out.size();
            emit_inkling_msg(i, /*is_leading_sys=*/false);
            PrefixCacheEntry::MsgBoundary b;
            b.cum_h1 = use_cache ? msg_h1[k] : 0;
            b.cum_h2 = use_cache ? msg_h2[k] : 0;
            b.cum_bytes = use_cache ? msg_bytes[k] : 0;
            b.tok_end = out.size();
            b.emitted = (out.size() > tok_before);
            b.part_tok_ends = std::move(cur_part_tok_ends);
            emit_msg_bps(messages[i], b);
            if (max_entries > 0) boundaries.push_back(std::move(b));
        }

        save_cache_entry();

        if (add_generation_prompt) {
            push_added("<|message_model|>");
            push_added(eff_val == "0" ? "<|content_text|>" : "<|content_thinking|>");
        }
        flush_ord();
        if (out_system_prefix_len) *out_system_prefix_len = sys_prefix_len;
        if (out_cache_breakpoints) *out_cache_breakpoints = std::move(bps);
        return out;
    }

    // Qwen 2 / 3 / 3.5 / 3.8 ChatML
    bool enable_thinking = qwen_supports_thinking && !(reasoning_effort == "none" || reasoning_effort == "off");

    if (best_idx < 0) {
        std::string reasoning_instr;
        if (enable_thinking && qwen_has_reasoning_effort_) {
            if (reasoning_effort == "xhigh" || reasoning_effort == "high" || reasoning_effort == "max" || reasoning_effort.empty()) {
                reasoning_instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
            } else if (reasoning_effort == "low" || reasoning_effort == "minimal") {
                reasoning_instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
            }
        }

        struct SysSegment {
            IndexedParts ip;
            size_t orig_msg_idx = 0;
        };
        std::vector<SysSegment> sys_segments;
        if (track_spans) {
            hdr_meta.sys_seg_tok_ends.assign(lead_sys_end, 0);
            hdr_meta.sys_part_tok_ends.resize(lead_sys_end);
            hdr_meta.tool_tok_ends.assign(tools_json.size(), 0);
        }
        for (size_t i = 0; i < lead_sys_end; ++i) {
            auto ip = trimmed_message_parts_indexed(messages[i]);
            if (track_spans && messages[i].parts.size() >= 2) {
                hdr_meta.sys_part_tok_ends[i].assign(messages[i].parts.size(), 0);
            }
            if (!ip.parts.empty()) {
                for (const auto& p : ip.parts) {
                    if (p.is_image) hdr_meta.sys_has_img = true;
                }
                sys_segments.push_back(SysSegment{std::move(ip), i});
            }
        }
        bool has_sys0 = (lead_sys_end > 0);
        bool emitted_lead_sys = false;
        size_t last_sys_msg_idx = SIZE_MAX;
        bool last_sys_end_is_header_end = false;
        bool last_tool_end_is_header_end = false;

        auto emit_sys_lead = [&](bool followed_by_tools) {
            for (size_t si = 0; si < sys_segments.size(); ++si) {
                const size_t msg_idx = sys_segments[si].orig_msg_idx;
                push_indexed_parts(sys_segments[si].ip, /*track_msg_parts=*/false, /*is_sys_part=*/true, msg_idx);
                const bool is_last_seg = (si + 1 == sys_segments.size());
                if (!is_last_seg) {
                    push_ord("\n\n");
                    add_mark(MarkKind::SYS_SEG_END, msg_idx);
                } else if (followed_by_tools) {
                    push_ord("\n\n");
                    // Mark the position right before "# Tools". The mark does not flush ord_buf.
                    add_mark(MarkKind::SYS_BEFORE_TOOLS);
                    add_mark(MarkKind::SYS_SEG_END, msg_idx);
                } else {
                    last_sys_msg_idx = msg_idx;
                    last_sys_end_is_header_end = true;
                }
            }
        };

        if (!tools_json.empty()) {
            emitted_lead_sys = true;
            push_added("<|im_start|>");
            push_ord("system\n");
            if (!reasoning_instr.empty()) {
                push_ord(reasoning_instr);
                push_ord("\n\n");
            }
            if (system_before_tools && !sys_segments.empty()) {
                emit_sys_lead(/*followed_by_tools=*/true);
            }
            push_ord("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
            for (size_t ti = 0; ti < tools_json.size(); ++ti) {
                push_ord(format_spaced_python_tool_json(tools_json[ti]));
                push_ord("\n");
                add_mark(MarkKind::TOOL_END, ti);
            }
            push_ord("</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
            push_added("<tool_call>");
            push_ord("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                     "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                     "</parameter>\n</function>\n");
            push_added("</tool_call>");
            push_ord("\n\n<IMPORTANT>\nReminder:\n"
                     "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ");
            push_added("<tool_call>");
            push_added("</tool_call>");
            push_ord(" XML tags\n"
                     "- Required parameters MUST be specified\n"
                     "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                     "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                     "</IMPORTANT>");
            if (!system_before_tools && !sys_segments.empty()) {
                add_mark(MarkKind::TOOLS_BLOCK_END);
                push_ord("\n\n");
                emit_sys_lead(/*followed_by_tools=*/false);
            } else {
                last_tool_end_is_header_end = true;
            }
            push_added("<|im_end|>");
            push_ord("\n");
        } else if (has_sys0) {
            if (!sys_segments.empty()) {
                emitted_lead_sys = true;
                push_added("<|im_start|>");
                push_ord("system\n");
                if (!reasoning_instr.empty()) {
                    push_ord(reasoning_instr);
                    push_ord("\n\n");
                }
                emit_sys_lead(/*followed_by_tools=*/false);
                push_added("<|im_end|>");
                push_ord("\n");
            } else if (!reasoning_instr.empty()) {
                emitted_lead_sys = true;
                push_added("<|im_start|>");
                push_ord("system\n");
                push_ord(reasoning_instr);
                push_added("<|im_end|>");
                push_ord("\n");
            } else if (!qwen_has_reasoning_effort_) {
                emitted_lead_sys = true;
                push_added("<|im_start|>");
                push_ord("system\n");
                push_added("<|im_end|>");
                push_ord("\n");
            }
        } else if (!reasoning_instr.empty()) {
            emitted_lead_sys = true;
            push_added("<|im_start|>");
            push_ord("system\n");
            push_ord(reasoning_instr);
            push_added("<|im_end|>");
            push_ord("\n");
        }

        flush_ord();
        if (emitted_lead_sys && !hdr_meta.sys_has_img) {
            sys_prefix_len = out.size();
        }
        header_tok_len = out.size();
        if (track_spans) {
            if (last_sys_end_is_header_end && last_sys_msg_idx < hdr_meta.sys_seg_tok_ends.size()) {
                hdr_meta.sys_seg_tok_ends[last_sys_msg_idx] = header_tok_len;
            }
            if (last_tool_end_is_header_end) {
                hdr_meta.tools_block_end_bp = header_tok_len;
            }
            for (auto& pe : hdr_meta.sys_part_tok_ends) forward_fill_part_ends(pe);
            // An empty leading system message takes the end offset of the message before it.
            for (size_t i = 1; i < hdr_meta.sys_seg_tok_ends.size(); ++i) {
                if (hdr_meta.sys_seg_tok_ends[i] == 0) hdr_meta.sys_seg_tok_ends[i] = hdr_meta.sys_seg_tok_ends[i - 1];
            }
        }
        emit_header_bps();
    }

    for (size_t k = start_body; k < n_body; ++k) {
        const size_t i = lead_sys_end + k;
        const auto& m = messages[i];
        const size_t tok_before = out.size();
        cur_part_tok_ends.clear();
        const bool track_msg_parts = track_spans &&
            (m.parts.size() >= 2 || (m.role == "assistant" && !m.tool_calls.empty() && !m.parts.empty()));
        if (track_msg_parts) cur_part_tok_ends.assign(m.parts.size(), 0);

        if (is_system_role(m.role)) {
            auto ip = trimmed_message_parts_indexed(m);
            if (!ip.parts.empty()) {
                push_added("<|im_start|>");
                push_ord("system\n");
                push_indexed_parts(ip, track_msg_parts, false, 0);
                push_added("<|im_end|>");
                push_ord("\n");
            }
        } else if (m.role == "user") {
            auto ip = trimmed_message_parts_indexed(m);
            push_added("<|im_start|>");
            push_ord("user\n");
            push_indexed_parts(ip, track_msg_parts, false, 0);
            push_added("<|im_end|>");
            push_ord("\n");
        } else if (m.role == "assistant") {
            std::string rc;
            IndexedParts ip;
            if (qwen_supports_thinking) {
                split_assistant_thinking(m, rc, ip);
            } else {
                ip = trimmed_message_parts_indexed(m);
            }
            const bool emit_think = qwen_supports_thinking && (qwen_preserve_thinking_ || (i > last_query_index));
            push_added("<|im_start|>");
            push_ord("assistant\n");
            if (emit_think) {
                push_added("<think>");
                if (rc.empty()) {
                    push_ord("\n\n");
                } else {
                    push_ord("\n");
                    push_ord(rc);
                    push_ord("\n");
                }
                push_added("</think>");
                push_ord("\n\n");
            }
            push_indexed_parts(ip, track_msg_parts, false, 0);
            if (!m.tool_calls.empty()) {
                bool has_visible_content = false;
                for (const auto& p : ip.parts) {
                    if (p.is_image || !p.text.empty()) {
                        has_visible_content = true;
                        break;
                    }
                }
                for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                    const auto& tc = m.tool_calls[j];
                    if (j == 0) {
                        if (has_visible_content) push_ord("\n\n");
                    } else {
                        push_ord("\n");
                    }
                    push_added("<tool_call>");
                    push_ord("\n<function=");
                    push_ord(tc.name);
                    push_ord(">\n");
                    if (!tc.arguments_json.empty()) {
                        try {
                            Json args = parse_json(tc.arguments_json);
                            if (args.is_object()) {
                                for (const auto& [ak, av] : args.as_object()) {
                                    push_ord("<parameter=");
                                    push_ord(ak);
                                    push_ord(">\n");
                                    push_ord(av.is_string()
                                        ? av.as_string()
                                        : av.dump(/*sort_keys=*/false, /*spaced=*/true, /*python_floats=*/true));
                                    push_ord("\n</parameter>\n");
                                }
                            }
                        } catch (...) {}
                    }
                    push_ord("</function>\n");
                    push_added("</tool_call>");
                }
            }
            push_added("<|im_end|>");
            push_ord("\n");
        } else if (m.role == "tool") {
            auto ip = trimmed_message_parts_indexed(m);
            bool prev_is_tool = (i > lead_sys_end && messages[i - 1].role == "tool");
            bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
            if (!prev_is_tool) {
                push_added("<|im_start|>");
                push_ord("user");
            }
            push_ord("\n");
            push_added("<tool_response>");
            push_ord("\n");
            push_indexed_parts(ip, track_msg_parts, false, 0);
            push_ord("\n");
            push_added("</tool_response>");
            if (!next_is_tool) {
                push_added("<|im_end|>");
                push_ord("\n");
            }
        }
        flush_ord();
        forward_fill_part_ends(cur_part_tok_ends);
        PrefixCacheEntry::MsgBoundary b;
        b.cum_h1 = use_cache ? msg_h1[k] : 0;
        b.cum_h2 = use_cache ? msg_h2[k] : 0;
        b.cum_bytes = use_cache ? msg_bytes[k] : 0;
        b.tok_end = out.size();
        b.emitted = (out.size() > tok_before);
        b.part_tok_ends = std::move(cur_part_tok_ends);
        emit_msg_bps(m, b);
        if (max_entries > 0) boundaries.push_back(std::move(b));
    }

    save_cache_entry();

    if (add_generation_prompt) {
        push_added("<|im_start|>");
        push_ord("assistant\n");
        if (qwen_supports_thinking) {
            push_added("<think>");
            if (!enable_thinking) {
                push_ord("\n\n");
                push_added("</think>");
                push_ord("\n\n");
            } else {
                push_ord("\n");
            }
        }
    }

    flush_ord();
    if (out_system_prefix_len) *out_system_prefix_len = sys_prefix_len;
    if (out_cache_breakpoints) *out_cache_breakpoints = std::move(bps);
    return out;
}

} // namespace mi
