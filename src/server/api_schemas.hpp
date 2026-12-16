// OpenAI Chat Completions & Anthropic Messages API payload parsers, UTF-8 sanitizer, and Qwen tool-call parser.
#pragma once

#include "http_codec.hpp"
#include "server_state.hpp"
#include "json.hpp"
#include "output_fsm.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mi::server_detail {

inline bool is_eos(int tok, const std::vector<int>& eos_ids) {
    for (int e : eos_ids) if (tok == e) return true;
    return false;
}

// Tool parameter types: tool_name -> (param_name -> "string" | "nullable_string" | "any" | a JSON Schema type name)
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

inline std::string classify_schema_param_type(const Json& pv) {
    if (!pv.is_object()) return "any";
    if (pv.contains("type")) {
        const Json& jt = pv["type"];
        if (jt.is_string()) return jt.as_string();
        if (jt.is_array()) {
            bool has_str = false, has_null = false, has_other = false;
            for (const auto& el : jt.as_array()) {
                if (!el.is_string()) { has_other = true; continue; }
                const auto& ts = el.as_string();
                if (ts == "string") has_str = true;
                else if (ts == "null") has_null = true;
                else has_other = true;
            }
            if (!has_other) {
                if (has_str && has_null) return "nullable_string";
                if (has_str) return "string";
                if (has_null) return "null";
            }
            return "any";
        }
    }
    auto inspect_union = [&](const char* key, bool& found) -> std::string {
        if (!pv.contains(key) || !pv[key].is_array()) return "";
        found = true;
        bool has_str = false, has_null = false, has_other = false;
        for (const auto& sub : pv[key].as_array()) {
            std::string st = classify_schema_param_type(sub);
            if (st == "string") has_str = true;
            else if (st == "nullable_string") { has_str = true; has_null = true; }
            else if (st == "null") has_null = true;
            else has_other = true;
        }
        if (!has_other) {
            if (has_str && has_null) return "nullable_string";
            if (has_str) return "string";
            if (has_null) return "null";
        }
        return "any";
    };
    bool found_union = false;
    std::string u = inspect_union("anyOf", found_union);
    if (found_union) return u;
    u = inspect_union("oneOf", found_union);
    if (found_union) return u;
    if (pv.contains("allOf") || pv.contains("$ref")) return "any";
    if (pv.contains("enum") && pv["enum"].is_array()) {
        bool has_str = false, has_null = false, has_other = false;
        for (const auto& ev : pv["enum"].as_array()) {
            if (ev.is_string()) has_str = true;
            else if (ev.is_null()) has_null = true;
            else has_other = true;
        }
        if (!has_other) {
            if (has_str && has_null) return "nullable_string";
            if (has_str) return "string";
            if (has_null) return "null";
        }
        return "any";
    }
    if (pv.contains("const")) {
        if (pv["const"].is_string()) return "string";
        if (pv["const"].is_null()) return "null";
        return "any";
    }
    // A property with no type, anyOf, oneOf, $ref, enum or const: its value is parsed as JSON when it is valid JSON.
    return "any";
}

inline ToolSchemaMap extract_tool_schemas(const Json& req) {
    ToolSchemaMap out;
    if (!req.contains("tools") || !req["tools"].is_array()) return out;
    for (const auto& t : req["tools"].as_array()) {
        if (!t.is_object()) continue;
        const Json& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
        if (!fn.contains("name") || !fn["name"].is_string()) continue;
        std::string name = fn["name"].as_string();
        const Json& params = fn.contains("parameters") ? fn["parameters"]
                           : (fn.contains("input_schema") ? fn["input_schema"] : fn);
        if (params.is_object() && params.contains("properties") && params["properties"].is_object()) {
            for (const auto& [pk, pv] : params["properties"].as_object()) {
                out[name][pk] = classify_schema_param_type(pv);
            }
        }
    }
    return out;
}

// Finds the </parameter> that closes a value in [from, limit). The value may itself contain "</parameter>".
inline size_t find_parameter_close(const std::string& body, size_t from, size_t limit) {
    size_t first_hit = std::string::npos;
    size_t search = from;
    while (search < limit) {
        size_t pos = body.find("</parameter>", search);
        if (pos == std::string::npos || pos + 12 > limit) return first_hit;
        if (first_hit == std::string::npos) first_hit = pos;
        size_t after = pos + 12;
        while (after < limit && (body[after] == ' ' || body[after] == '\t' || body[after] == '\n' || body[after] == '\r')) {
            ++after;
        }
        if (after >= limit ||
            (after + 11 <= limit && body.compare(after, 11, "<parameter=") == 0) ||
            (after + 11 <= body.size() && body.compare(after, 11, "</function>") == 0)) {
            return pos;
        }
        search = pos + 12;
    }
    return first_hit;
}

// Parses a Qwen XML tool call block:
//   <function=NAME>\n<parameter=K1>\nV1\n</parameter>\n...</function>
// Also accepts the JSON form {"name": "...", "arguments": {...}}.
// Returns false for a truncated or unclosed <function> or <parameter> tag, so a partial call is not emitted.
inline bool parse_qwen_tool_call(const std::string& body, const ToolSchemaMap& schemas,
                          std::string& out_name, std::string& out_args_json) {
    size_t start = 0;
    while (start < body.size() && std::isspace(static_cast<unsigned char>(body[start]))) {
        ++start;
    }
    if (start >= body.size()) return false;

    // JSON form: {"name": "...", "arguments": {...}}; "args" is accepted in place of "arguments".
    // Attempt JSON parsing FIRST when body starts with '{' so `<function=` embedded inside a JSON
    // string argument can never hijack parsing into the XML branch.
    if (body[start] == '{') {
        try {
            Json j = parse_json(std::string_view(body).substr(start));
            if (j.is_object() && j.contains("name") && j["name"].is_string() && !j["name"].as_string().empty()) {
                out_name = j["name"].as_string();
                const Json* arg_field = nullptr;
                if (j.contains("arguments")) arg_field = &j["arguments"];
                else if (j.contains("args")) arg_field = &j["args"];
                if (!arg_field || arg_field->is_null()) {
                    out_args_json = "{}";
                    return true;
                }
                if (arg_field->is_object()) {
                    out_args_json = arg_field->dump();
                    return true;
                }
                if (arg_field->is_string()) {
                    const std::string& s = arg_field->as_string();
                    if (s.empty()) {
                        out_args_json = "{}";
                        return true;
                    }
                    Json parsed_args = parse_json(s);
                    if (!parsed_args.is_object()) return false;
                    out_args_json = parsed_args.dump();
                    return true;
                }
                return false;
            }
        } catch (...) {}
        return false;
    }

    // XML form: only enter when the trimmed body actually begins with "<function=".
    if (body.compare(start, 10, "<function=") == 0) {
        const size_t fn_pos = start;
        size_t fn_end = body.find('>', fn_pos + 10);
        if (fn_end == std::string::npos) return false;
        size_t fn_close = body.rfind("</function>");
        if (fn_close == std::string::npos || fn_close <= fn_end) return false;

        out_name = body.substr(fn_pos + 10, fn_end - (fn_pos + 10));
        while (!out_name.empty() && std::isspace(static_cast<unsigned char>(out_name.back()))) out_name.pop_back();
        while (!out_name.empty() && std::isspace(static_cast<unsigned char>(out_name.front()))) out_name.erase(out_name.begin());
        if (out_name.empty()) return false;

        Json::Object args_obj;
        auto sit = schemas.find(out_name);
        size_t p = fn_end + 1;
        while (p < fn_close) {
            size_t ps = body.find("<parameter=", p);
            if (ps == std::string::npos || ps >= fn_close) break;
            size_t pe = body.find('>', ps + 11);
            if (pe == std::string::npos || pe >= fn_close) return false;
            std::string pname = body.substr(ps + 11, pe - (ps + 11));
            while (!pname.empty() && std::isspace(static_cast<unsigned char>(pname.back()))) pname.pop_back();
            while (!pname.empty() && std::isspace(static_cast<unsigned char>(pname.front()))) pname.erase(pname.begin());
            if (pname.empty()) return false;

            size_t vend = find_parameter_close(body, pe + 1, fn_close);
            if (vend == std::string::npos || vend >= fn_close) return false;
            std::string raw_val = body.substr(pe + 1, vend - (pe + 1));
            if (!raw_val.empty() && raw_val.front() == '\r') raw_val.erase(raw_val.begin());
            if (!raw_val.empty() && raw_val.front() == '\n') raw_val.erase(raw_val.begin());
            if (!raw_val.empty() && raw_val.back() == '\n') raw_val.pop_back();
            if (!raw_val.empty() && raw_val.back() == '\r') raw_val.pop_back();

            std::string expected_type = "string";
            if (sit != schemas.end()) {
                auto pit = sit->second.find(pname);
                if (pit != sit->second.end()) expected_type = pit->second;
            }

            if (expected_type == "nullable_string") {
                if (raw_val == "null") args_obj[pname] = nullptr;
                else args_obj[pname] = raw_val;
            } else if (expected_type != "string") {
                try {
                    args_obj[pname] = parse_json(raw_val);
                } catch (...) {
                    args_obj[pname] = raw_val;
                }
            } else {
                args_obj[pname] = raw_val;
            }
            p = vend + 12;
        }
        out_args_json = Json(std::move(args_obj)).dump();
        return true;
    }

    return false;
}

using mi::text::sanitize_utf8;

inline std::string normalize_effort_string(std::string s) {
    s = to_lower_ascii(trim_ows(s));
    if (s.empty() || s == "off") return "none";
    return s;
}

inline bool parse_effort_string(const std::string& raw, std::string& out, std::string& err_msg) {
    std::string s = to_lower_ascii(trim_ows(raw));
    if (s.empty() || s == "off" || s == "none") {
        out = "none";
        return true;
    }
    if (s == "minimal" || s == "low" || s == "medium" || s == "high" || s == "xhigh" || s == "max") {
        out = std::move(s);
        return true;
    }
    // Inkling2 accepts a continuous effort fraction in [0, 1].
    bool valid_dec = true;
    bool has_digit = false;
    bool has_dot = false;
    for (unsigned char c : s) {
        if (c >= '0' && c <= '9') {
            has_digit = true;
        } else if (c == '.' && !has_dot) {
            has_dot = true;
        } else {
            valid_dec = false;
            break;
        }
    }
    if (valid_dec && has_digit) {
        errno = 0;
        char* ep = nullptr;
        double v = std::strtod(s.c_str(), &ep);
        if (errno == 0 && ep == s.c_str() + s.size() && std::isfinite(v) && v >= 0.0 && v <= 1.0) {
            out = (v == 0.0) ? "none" : std::move(s);
            return true;
        }
    }
    err_msg = "Invalid reasoning effort '" + raw +
              "'; expected one of none, off, minimal, low, medium, high, xhigh, max, or a number in [0, 1]";
    return false;
}

inline std::vector<int> encode_chat_cached(
    ServerState& st,
    const std::vector<ChatMessage>& msgs,
    bool add_gen_prompt,
    const std::string& effort,
    const std::vector<std::string>& tools_json,
    size_t* out_sys_prefix_len,
    bool system_before_tools,
    std::vector<size_t>* out_cache_breakpoints,
    const std::vector<size_t>& tool_breakpoint_indices
) {
    std::lock_guard<std::mutex> lk(st.tok_cache_mtx);
    return st.tok.encode_chat_template_cached(
        msgs, add_gen_prompt, effort, tools_json,
        out_sys_prefix_len, system_before_tools,
        out_cache_breakpoints, tool_breakpoint_indices,
        st.tok_cache, st.tok_cache_tick);
}

struct PendingImageRef {
    size_t msg_idx = 0;
    size_t part_idx = 0;
    std::string url;
};

enum class ApiMode { OPENAI_CHAT, OPENAI_COMPLETION, ANTHROPIC_MESSAGES, OPENAI_RESPONSES };

inline bool is_image_content_block(const Json& part) {
    if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) return false;
    const std::string& ptype = part["type"].as_string();
    return ptype == "image_url" || ptype == "input_image" || ptype == "image";
}

inline bool is_nonempty_image_value(const std::string& s) {
    for (unsigned char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return true;
    }
    return false;
}

inline std::string extract_image_url_from_block(const Json& part) {
    if (!part.is_object()) return "";
    std::string ptype = (part.contains("type") && part["type"].is_string())
        ? part["type"].as_string() : "";
    if ((ptype == "image_url" || ptype == "input_image") &&
        part.contains("image_url") && !part["image_url"].is_null()) {
        if (part["image_url"].is_string()) {
            const std::string& u = part["image_url"].as_string();
            return is_nonempty_image_value(u) ? u : "";
        }
        if (part["image_url"].is_object() &&
            part["image_url"].contains("url") &&
            part["image_url"]["url"].is_string()) {
            const std::string& u = part["image_url"]["url"].as_string();
            return is_nonempty_image_value(u) ? u : "";
        }
        return "";
    } else if (ptype == "input_image" && part.contains("url") && part["url"].is_string()) {
        const std::string& u = part["url"].as_string();
        return is_nonempty_image_value(u) ? u : "";
    } else if (ptype == "image") {
        if (part.contains("source")) {
            if (!part["source"].is_object()) return "";
            const auto& src = part["source"];
            if (src.contains("type") && src["type"].is_string() &&
                src["type"].as_string() == "base64") {
                if (!src.contains("data") || !src["data"].is_string() ||
                    !is_nonempty_image_value(src["data"].as_string())) {
                    return "";
                }
                std::string mt = (src.contains("media_type") && src["media_type"].is_string() &&
                                  is_nonempty_image_value(src["media_type"].as_string()))
                    ? src["media_type"].as_string() : "image/png";
                return "data:" + mt + ";base64," + src["data"].as_string();
            }
            if ((!src.contains("type") || (src["type"].is_string() && src["type"].as_string() == "url")) &&
                src.contains("url") && src["url"].is_string() &&
                is_nonempty_image_value(src["url"].as_string())) {
                return src["url"].as_string();
            }
            return "";
        } else if (part.contains("data") && part["data"].is_string()) {
            const std::string& d = part["data"].as_string();
            if (!is_nonempty_image_value(d)) return "";
            std::string mt = (part.contains("mimeType") && part["mimeType"].is_string() &&
                              is_nonempty_image_value(part["mimeType"].as_string()))
                ? part["mimeType"].as_string() : "image/png";
            return "data:" + mt + ";base64," + d;
        } else if (part.contains("image_url") && part["image_url"].is_string()) {
            const std::string& u = part["image_url"].as_string();
            return is_nonempty_image_value(u) ? u : "";
        }
    }
    return "";
}

// Extracts an image URL from a content block. Returns false (with a 400 validation error) when
// `part` declares an image block type (`image_url`, `input_image`, `image`) with missing, empty,
// or non-string URL/data instead of silently dropping the block.
inline bool try_extract_image_block(const Json& part, std::string& out_url, std::string& err_msg) {
    out_url = extract_image_url_from_block(part);
    if (!out_url.empty()) return true;
    if (is_image_content_block(part)) {
        err_msg = "Invalid image content block of type '" + part["type"].as_string() +
                  "': missing, empty, or non-string image URL or data";
        return false;
    }
    return true;
}

inline bool has_cache_control_field(const Json& obj) {
    return obj.is_object() && obj.contains("cache_control") && !obj["cache_control"].is_null();
}

// One tool of a request: its name, its serialized definition and whether it carries cache_control.
struct ParsedTool {
    std::string name;
    std::string json_str;
    bool cc = false;
};

// Appends the tools to tools_json and records the index of each tool that carries cache_control. When
// forced_tool_name is non-empty, requires a matching declared tool and keeps only that tool.
inline bool append_selected_tools(std::vector<ParsedTool>& parsed_tools, const std::string& forced_tool_name,
                           std::vector<std::string>& tools_json, std::vector<size_t>& tool_breakpoint_indices,
                           std::string& err_msg) {
    bool filter_forced = false;
    if (!forced_tool_name.empty()) {
        for (const auto& pt : parsed_tools) {
            if (pt.name == forced_tool_name) { filter_forced = true; break; }
        }
        if (!filter_forced) {
            err_msg = "tool_choice references undeclared tool '" + forced_tool_name + "'";
            return false;
        }
    }
    for (auto& pt : parsed_tools) {
        if (filter_forced && pt.name != forced_tool_name) continue;
        tools_json.push_back(std::move(pt.json_str));
        if (pt.cc) tool_breakpoint_indices.push_back(tools_json.size() - 1);
    }
    return true;
}

// Strip Claude Code's per-session attribution header line (`x-anthropic-billing-header:...`)
// before tokenization so per-session nonces do not bust the KV prefix cache (NORTH_STAR.md 4.9).
inline std::string strip_claude_attribution_block(const std::string& text) {
    size_t pos = 0;
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) {
        ++pos;
    }
    constexpr std::string_view kPrefix = "x-anthropic-billing-header:";
    if (pos + kPrefix.size() <= text.size() &&
        std::string_view(text).substr(pos, kPrefix.size()) == kPrefix) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) return {};
        size_t rest = nl + 1;
        while (rest < text.size() && (text[rest] == '\r' || text[rest] == '\n')) ++rest;
        return text.substr(rest);
    }
    return text;
}

// Validate unsupported constrained-output fields and return the upstream-named field + 400 message (Defect #29 / CONSTRAIN).
inline bool validate_constrained_output(
    const Json& req,
    bool is_anthropic,
    bool is_responses,
    std::string& rejected_field_out,
    std::string& err_msg_out
) {
    rejected_field_out.clear();
    if (is_anthropic) {
        if (req.contains("output_config") && req["output_config"].is_object() &&
            req["output_config"].contains("format") && !req["output_config"]["format"].is_null()) {
            rejected_field_out = "output_config.format";
            err_msg_out = "output_config.format: structured outputs are not supported by this server";
            return false;
        }
        if (req.contains("output_format") && !req["output_format"].is_null()) {
            rejected_field_out = "output_config.format";
            err_msg_out = "output_config.format: structured outputs are not supported by this server";
            return false;
        }
    } else if (is_responses) {
        if (req.contains("text") && req["text"].is_object() &&
            req["text"].contains("format") && !req["text"]["format"].is_null()) {
            const Json& fmt = req["text"]["format"];
            std::string ftype = (fmt.is_object() && fmt.contains("type") && fmt["type"].is_string())
                ? to_lower_ascii(trim_ows(fmt["type"].as_string())) : "";
            if (ftype != "text") {
                rejected_field_out = "text.format";
                err_msg_out = "Unsupported parameter: 'text.format' structured outputs are not supported by this server";
                return false;
            }
        }
    } else {
        if (req.contains("response_format") && !req["response_format"].is_null()) {
            const Json& rf = req["response_format"];
            std::string rtype = (rf.is_object() && rf.contains("type") && rf["type"].is_string())
                ? to_lower_ascii(trim_ows(rf["type"].as_string())) : "";
            if (rtype != "text") {
                rejected_field_out = "response_format";
                err_msg_out = "Unsupported parameter: 'response_format' structured outputs are not supported by this server";
                return false;
            }
        }
    }
    return true;
}

// Build assistant scaffold prefix for a forced named tool choice so drafters and batching need no sampler hook (Defect #29).
inline std::string build_forced_tool_prefix(const std::string& arch, const std::string& tool_name) {
    if (tool_name.empty()) return {};
    if (arch == "inkling2") {
        return tool_name + "<|content_invoke_tool_json|>{\"name\":" + Json::escape_string(tool_name) + ",\"args\":";
    }
    if (arch == "qwen38" || arch == "qwen4" || arch == "lfm3") {
        return "<tool_call>\n<function=" + tool_name + ">\n";
    }
    std::string esc;
    Json::escape_string_into(esc, tool_name);
    return "<tool_call>\n{\"name\": " + esc + ", \"arguments\": ";
}

// Strip non-prompt metadata fields (`cache_control`, `strict`, `defer_loading`) from a tool JSON object.
inline Json strip_tool_meta_fields(const Json& t) {
    if (!t.is_object()) return t;
    Json::Object cleaned;
    for (const auto& [k, v] : t.as_object()) {
        if (k == "cache_control" || k == "strict" || k == "defer_loading") continue;
        if (k == "function" && v.is_object()) {
            Json::Object fn;
            for (const auto& [fk, fv] : v.as_object()) {
                if (fk == "strict" || fk == "defer_loading") continue;
                fn[fk] = fv;
            }
            cleaned[k] = Json(std::move(fn));
        } else {
            cleaned[k] = v;
        }
    }
    return Json(std::move(cleaned));
}

// Parses an Anthropic /v1/messages request body (also count_tokens and prewarm) into ChatMessages and tools.
inline bool parse_anthropic_messages_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& suppress_tools,
    std::string& err_msg,
    bool allow_empty_messages = false,
    std::string* forced_tool_name_out = nullptr,
    bool strip_attribution = true
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = "none";
    suppress_tools = false;

    // Thinking / effort config
    bool thinking_explicitly_disabled = false;
    bool thinking_enabled_or_adaptive = false;
    if (req.contains("thinking") && req["thinking"].is_object()) {
        const auto& th = req["thinking"];
        std::string ttype = (th.contains("type") && th["type"].is_string())
            ? to_lower_ascii(trim_ows(th["type"].as_string())) : "";
        if (ttype == "disabled") {
            effort = "none";
            thinking_explicitly_disabled = true;
        } else if (ttype == "enabled") {
            effort = "medium";
            thinking_enabled_or_adaptive = true;
            if (th.contains("budget_tokens") && th["budget_tokens"].is_number()) {
                int64_t bt = th["budget_tokens"].as_int(4096);
                if (bt < 2048) effort = "low";
                else if (bt > 8192) effort = "high";
            }
        } else if (ttype == "adaptive") {
            effort = "medium";
            thinking_enabled_or_adaptive = true;
        }
    }
    if (!thinking_explicitly_disabled) {
        if (thinking_enabled_or_adaptive &&
            req.contains("output_config") && req["output_config"].is_object() &&
            req["output_config"].contains("effort") && req["output_config"]["effort"].is_string()) {
            std::string oc_eff;
            if (!parse_effort_string(req["output_config"]["effort"].as_string(), oc_eff, err_msg)) {
                return false;
            }
            if (oc_eff != "none") effort = std::move(oc_eff);
        } else if (req.contains("effort") && req["effort"].is_string()) {
            if (!parse_effort_string(req["effort"].as_string(), effort, err_msg)) {
                return false;
            }
        } else if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            if (!parse_effort_string(req["reasoning_effort"].as_string(), effort, err_msg)) {
                return false;
            }
        }
    }
    effort = normalize_effort_string(effort);

    // System prompt (string or array of content blocks with optional cache_control)
    if (req.contains("system") && !req["system"].is_null()) {
        const auto& sys = req["system"];
        if (sys.is_string()) {
            std::string stxt = strip_attribution ? strip_claude_attribution_block(sys.as_string()) : sys.as_string();
            if (!stxt.empty()) {
                ChatMessage sm;
                sm.role = "system";
                sm.content = std::move(stxt);
                msgs.push_back(std::move(sm));
            }
        } else if (sys.is_array()) {
            for (const auto& blk : sys.as_array()) {
                if (blk.is_string()) {
                    std::string stxt = strip_attribution ? strip_claude_attribution_block(blk.as_string()) : blk.as_string();
                    if (!stxt.empty()) {
                        ChatMessage sm;
                        sm.role = "system";
                        sm.content = std::move(stxt);
                        msgs.push_back(std::move(sm));
                    }
                } else if (blk.is_object()) {
                    std::string btype = (blk.contains("type") && blk["type"].is_string())
                        ? blk["type"].as_string() : "text";
                    if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        std::string stxt = strip_attribution ? strip_claude_attribution_block(blk["text"].as_string()) : blk["text"].as_string();
                        if (!stxt.empty()) {
                            ChatMessage sm;
                            sm.role = "system";
                            sm.content = std::move(stxt);
                            sm.cache_breakpoint = has_cache_control_field(blk);
                            msgs.push_back(std::move(sm));
                        }
                    }
                }
            }
        } else {
            err_msg = "system must be a string or array of content blocks";
            return false;
        }
    }

    // tool_choice object: supports "auto", "none", or {"type":"tool","name":"<declared>"}.
    // Rejects unsupported modes ("any", unknown type, missing/undeclared name) honestly with 400 Bad Request.
    std::string forced_tool_name;
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        if (!req["tool_choice"].is_object()) {
            err_msg = "tool_choice must be an object";
            return false;
        }
        const auto& tc = req["tool_choice"];
        std::string ttype = (tc.contains("type") && tc["type"].is_string())
            ? to_lower_ascii(trim_ows(tc["type"].as_string())) : "";
        if (ttype == "auto") {
            // default behavior
        } else if (ttype == "none") {
            suppress_tools = true;
        } else if (ttype == "tool") {
            if (!tc.contains("name") || !tc["name"].is_string() || tc["name"].as_string().empty()) {
                err_msg = "tool_choice with type 'tool' requires a non-empty string 'name'";
                return false;
            }
            forced_tool_name = tc["name"].as_string();
        } else if (ttype == "any") {
            err_msg = "Unsupported tool_choice.type 'any': forced arbitrary tool calling is not supported; "
                      "use 'auto', 'none', or a specific 'tool'";
            return false;
        } else {
            err_msg = "Unsupported tool_choice.type '" + ttype + "'";
            return false;
        }
    }

    if (forced_tool_name_out) *forced_tool_name_out = forced_tool_name;

    // Tools. input_schema keeps its key order from the request; cache_control, strict, and defer_loading are omitted.
    if (!suppress_tools && req.contains("tools") && req["tools"].is_array()) {
        std::vector<ParsedTool> parsed_tools;
        for (const auto& t : req["tools"].as_array()) {
            if (!t.is_object()) continue;
            bool t_cc = has_cache_control_field(t);
            if (t.contains("function") && t["function"].is_object()) {
                std::string tname = (t["function"].contains("name") && t["function"]["name"].is_string())
                    ? t["function"]["name"].as_string() : "";
                parsed_tools.push_back(ParsedTool{std::move(tname), strip_tool_meta_fields(t).dump(), t_cc});
            } else if (t.contains("name") && t["name"].is_string()) {
                std::string tname = t["name"].as_string();
                Json::Object fn;
                fn["name"] = tname;
                if (t.contains("description") && t["description"].is_string()) {
                    fn["description"] = t["description"].as_string();
                }
                if (t.contains("input_schema")) {
                    fn["parameters"] = t["input_schema"];
                } else if (t.contains("parameters")) {
                    fn["parameters"] = t["parameters"];
                } else {
                    fn["parameters"] = Json::Object{};
                }
                Json::Object wrapped;
                wrapped["type"] = "function";
                wrapped["function"] = std::move(fn);
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(wrapped)).dump(), t_cc});
            }
        }
        if (!append_selected_tools(parsed_tools, forced_tool_name, tools_json, tool_breakpoint_indices, err_msg)) {
            return false;
        }
    } else if (!forced_tool_name.empty()) {
        err_msg = "tool_choice references tool '" + forced_tool_name + "' but no tools were provided";
        return false;
    }

    // Messages
    if (!req.contains("messages") || req["messages"].is_null()) {
        if (allow_empty_messages && (!msgs.empty() || !tools_json.empty())) {
            return true;
        }
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (!req["messages"].is_array()) {
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (req["messages"].as_array().empty()) {
        if (allow_empty_messages && (!msgs.empty() || !tools_json.empty())) {
            return true;
        }
        err_msg = "messages must be a non-empty array";
        return false;
    }

    for (const auto& jm : req["messages"].as_array()) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            err_msg = "each message must be an object with string role";
            return false;
        }
        std::string role = jm["role"].as_string();
        if (role == "developer") role = "system";
        if (role != "user" && role != "assistant" && role != "system") {
            err_msg = "Unsupported message role: " + role;
            return false;
        }
        const bool msg_cc = has_cache_control_field(jm);

        if (!jm.contains("content") || jm["content"].is_null()) {
            ChatMessage cm;
            cm.role = role;
            cm.cache_breakpoint = msg_cc;
            msgs.push_back(std::move(cm));
            continue;
        }
        if (jm["content"].is_string()) {
            ChatMessage cm;
            cm.role = role;
            cm.content = jm["content"].as_string();
            cm.cache_breakpoint = msg_cc;
            msgs.push_back(std::move(cm));
            continue;
        }
        if (!jm["content"].is_array()) {
            err_msg = "message content must be a string or array of content blocks";
            return false;
        }

        if (role == "assistant") {
            ChatMessage cm;
            cm.role = "assistant";
            cm.cache_breakpoint = msg_cc;
            for (const auto& blk : jm["content"].as_array()) {
                if (blk.is_string()) {
                    cm.parts.push_back(ContentPart{false, blk.as_string(), 0, false});
                    continue;
                }
                if (!blk.is_object()) continue;
                const bool b_cc = has_cache_control_field(blk);
                if (b_cc) cm.cache_breakpoint = true;
                std::string btype = (blk.contains("type") && blk["type"].is_string())
                    ? blk["type"].as_string() : "";
                if (btype == "thinking") {
                    std::string th_txt;
                    if (blk.contains("thinking") && blk["thinking"].is_string()) {
                        th_txt = blk["thinking"].as_string();
                    } else if (blk.contains("text") && blk["text"].is_string()) {
                        th_txt = blk["text"].as_string();
                    }
                    if (!th_txt.empty()) {
                        if (!cm.reasoning_content.empty()) cm.reasoning_content += "\n\n";
                        cm.reasoning_content += th_txt;
                    }
                } else if (btype == "redacted_thinking") {
                    continue;
                } else if (btype == "tool_use") {
                    ToolCall tc;
                    if (blk.contains("id") && blk["id"].is_string()) tc.id = blk["id"].as_string();
                    if (blk.contains("name") && blk["name"].is_string()) tc.name = blk["name"].as_string();
                    if (blk.contains("input")) {
                        tc.arguments_json = blk["input"].is_string()
                            ? blk["input"].as_string() : blk["input"].dump();
                    } else {
                        tc.arguments_json = "{}";
                    }
                    cm.tool_calls.push_back(std::move(tc));
                } else if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                    cm.parts.push_back(ContentPart{false, blk["text"].as_string(), 0, b_cc});
                } else {
                    std::string img_url;
                    if (!try_extract_image_block(blk, img_url, err_msg)) return false;
                    if (!img_url.empty()) {
                        size_t pidx = cm.parts.size();
                        cm.parts.push_back(ContentPart{true, {}, 0, b_cc});
                        pending_images.push_back(PendingImageRef{msgs.size(), pidx, std::move(img_url)});
                    }
                }
            }
            msgs.push_back(std::move(cm));
        } else {
            // User or mid-conversation system message. tool_result blocks become tool messages, in block order.
            ChatMessage user_cm;
            user_cm.role = role;
            std::vector<std::pair<size_t, std::string>> user_imgs;
            bool emitted_any = false;

            auto flush_user_cm = [&]() {
                if (user_cm.parts.empty()) return;
                const size_t u_idx = msgs.size();
                msgs.push_back(std::move(user_cm));
                for (auto& [pidx, url] : user_imgs) {
                    pending_images.push_back(PendingImageRef{u_idx, pidx, std::move(url)});
                }
                user_cm = ChatMessage{};
                user_cm.role = role;
                user_imgs.clear();
                emitted_any = true;
            };

            for (const auto& blk : jm["content"].as_array()) {
                if (blk.is_string()) {
                    user_cm.parts.push_back(ContentPart{false, blk.as_string(), 0, false});
                    continue;
                }
                if (!blk.is_object()) continue;
                const bool b_cc = has_cache_control_field(blk);
                std::string btype = (blk.contains("type") && blk["type"].is_string())
                    ? blk["type"].as_string() : "";
                if (btype == "tool_result") {
                    flush_user_cm();
                    emitted_any = true;
                    ChatMessage tm;
                    tm.role = "tool";
                    tm.cache_breakpoint = b_cc;
                    if (blk.contains("tool_use_id") && blk["tool_use_id"].is_string()) {
                        tm.tool_call_id = blk["tool_use_id"].as_string();
                    }
                    const bool is_err = blk.contains("is_error") && blk["is_error"].is_bool() && blk["is_error"].as_bool(false);
                    const size_t tm_idx = msgs.size();
                    if (blk.contains("content")) {
                        const auto& rc = blk["content"];
                        if (rc.is_string()) {
                            tm.content = rc.as_string();
                        } else if (rc.is_array()) {
                            if (is_err) {
                                tm.parts.push_back(ContentPart{false, "[Tool Error]\n", 0, false});
                            }
                            for (const auto& sub : rc.as_array()) {
                                if (sub.is_string()) {
                                    tm.parts.push_back(ContentPart{false, sub.as_string(), 0, false});
                                } else if (sub.is_object()) {
                                    const bool sub_cc = has_cache_control_field(sub);
                                    if (sub_cc) tm.cache_breakpoint = true;
                                    std::string img_url;
                                    if (!try_extract_image_block(sub, img_url, err_msg)) return false;
                                    if (!img_url.empty()) {
                                        size_t pidx = tm.parts.size();
                                        tm.parts.push_back(ContentPart{true, {}, 0, sub_cc});
                                        pending_images.push_back(PendingImageRef{tm_idx, pidx, std::move(img_url)});
                                    } else if (sub.contains("text") && sub["text"].is_string()) {
                                        if (!tm.parts.empty() && !tm.parts.back().is_image &&
                                            tm.parts.back().text != "[Tool Error]\n") {
                                            tm.parts.push_back(ContentPart{false, "\n", 0, false});
                                        }
                                        tm.parts.push_back(ContentPart{false, sub["text"].as_string(), 0, sub_cc});
                                    }
                                }
                            }
                        } else if (!rc.is_null()) {
                            tm.content = rc.dump();
                        }
                    }
                    if (is_err && tm.parts.empty()) {
                        tm.content = tm.content.empty() ? "[Tool Error]" : ("[Tool Error]\n" + tm.content);
                    }
                    msgs.push_back(std::move(tm));
                } else {
                    if (b_cc) user_cm.cache_breakpoint = true;
                    std::string img_url;
                    if (!try_extract_image_block(blk, img_url, err_msg)) return false;
                    if (!img_url.empty()) {
                        size_t pidx = user_cm.parts.size();
                        user_cm.parts.push_back(ContentPart{true, {}, 0, b_cc});
                        user_imgs.emplace_back(pidx, std::move(img_url));
                    } else if (blk.contains("text") && blk["text"].is_string()) {
                        if (!user_cm.parts.empty() && !user_cm.parts.back().is_image) {
                            user_cm.parts.push_back(ContentPart{false, "\n", 0, false});
                        }
                        user_cm.parts.push_back(ContentPart{false, blk["text"].as_string(), 0, b_cc});
                    }
                }
            }
            if (!user_cm.parts.empty() || !emitted_any) {
                if (msg_cc) user_cm.cache_breakpoint = true;
                const size_t u_idx = msgs.size();
                msgs.push_back(std::move(user_cm));
                for (auto& [pidx, url] : user_imgs) {
                    pending_images.push_back(PendingImageRef{u_idx, pidx, std::move(url)});
                }
            } else if (msg_cc && !msgs.empty()) {
                msgs.back().cache_breakpoint = true;
            }
        }
    }
    if (pending_images.size() > MAX_IMAGES_PER_REQUEST) {
        err_msg = "Too many images in one request (" + std::to_string(pending_images.size()) + "; the limit is " +
                  std::to_string(MAX_IMAGES_PER_REQUEST) + ")";
        return false;
    }
    return true;
}

// Parses an OpenAI /v1/chat/completions request body (also /v1/prewarm) into ChatMessages and tools.
inline bool parse_openai_chat_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& system_before_tools,
    bool& suppress_tools,
    std::string& err_msg,
    bool allow_empty_messages = false,
    const std::string& default_effort = "none",
    std::string* forced_tool_name_out = nullptr
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = normalize_effort_string(default_effort);
    system_before_tools = false;
    suppress_tools = false;
    if (req.contains("system_before_tools") && req["system_before_tools"].is_bool()) {
        system_before_tools = req["system_before_tools"].as_bool();
    }

    // Reasoning effort from reasoning_effort, reasoning.effort, enable_thinking and chat_template_kwargs.
    // Precedence is consistent top-level and inside chat_template_kwargs: effort string first, then
    // enable_thinking (false disables, true promotes "none" to "medium").
    if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
        if (!parse_effort_string(req["reasoning_effort"].as_string(), effort, err_msg)) {
            return false;
        }
    } else if (req.contains("reasoning") && req["reasoning"].is_object() &&
               req["reasoning"].contains("effort") && req["reasoning"]["effort"].is_string()) {
        if (!parse_effort_string(req["reasoning"]["effort"].as_string(), effort, err_msg)) {
            return false;
        }
    }
    if (req.contains("enable_thinking") && req["enable_thinking"].is_bool()) {
        bool et = req["enable_thinking"].as_bool();
        if (!et) effort = "none";
        else if (effort == "none") effort = "medium";
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
        const auto& ctk = req["chat_template_kwargs"];
        if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
            if (!parse_effort_string(ctk["reasoning_effort"].as_string(), effort, err_msg)) {
                return false;
            }
        }
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_bool()) {
            if (!ctk["enable_thinking"].as_bool()) effort = "none";
            else if (effort == "none") effort = "medium";
        }
    }
    effort = normalize_effort_string(effort);

    // tool_choice: supports "none", "auto", or {"type":"function","function":{"name":"<declared>"}}.
    // Rejects unsupported modes ("required", "any", unknown type/value, undeclared tool name) honestly with 400.
    std::string forced_tool_name;
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const Json& tc = req["tool_choice"];
        if (tc.is_string()) {
            const std::string tcs = to_lower_ascii(trim_ows(tc.as_string()));
            if (tcs == "none") {
                suppress_tools = true;
            } else if (tcs == "auto") {
                // default behavior
            } else if (tcs == "required") {
                err_msg = "Unsupported tool_choice 'required': forced tool calling is not supported; "
                          "use 'auto', 'none', or a specific function";
                return false;
            } else {
                err_msg = "Unsupported tool_choice '" + tc.as_string() + "'";
                return false;
            }
        } else if (tc.is_object()) {
            std::string ttype = (tc.contains("type") && tc["type"].is_string())
                ? to_lower_ascii(trim_ows(tc["type"].as_string())) : "";
            if (ttype == "none") {
                suppress_tools = true;
            } else if (ttype == "auto") {
                // default behavior
            } else if (ttype == "function") {
                if (!tc.contains("function") || !tc["function"].is_object() ||
                    !tc["function"].contains("name") || !tc["function"]["name"].is_string() ||
                    tc["function"]["name"].as_string().empty()) {
                    err_msg = "tool_choice with type 'function' requires function.name";
                    return false;
                }
                forced_tool_name = tc["function"]["name"].as_string();
            } else if (ttype == "tool") {
                if (!tc.contains("name") || !tc["name"].is_string() || tc["name"].as_string().empty()) {
                    err_msg = "tool_choice with type 'tool' requires a non-empty string 'name'";
                    return false;
                }
                forced_tool_name = tc["name"].as_string();
            } else if (ttype == "required" || ttype == "any") {
                err_msg = "Unsupported tool_choice.type '" + ttype +
                          "': forced arbitrary tool calling is not supported; use 'auto', 'none', or a specific function";
                return false;
            } else {
                err_msg = "Unsupported tool_choice.type '" + ttype + "'";
                return false;
            }
        } else {
            err_msg = "tool_choice must be a string or object";
            return false;
        }
    }

    if (forced_tool_name_out) *forced_tool_name_out = forced_tool_name;

    // cache_control, strict, and defer_loading are left out of the serialized tool.
    if (!suppress_tools && req.contains("tools") && req["tools"].is_array()) {
        std::vector<ParsedTool> parsed_tools;
        for (const auto& t : req["tools"].as_array()) {
            if (!t.is_object()) continue;
            std::string tname;
            if (t.contains("function") && t["function"].is_object() &&
                t["function"].contains("name") && t["function"]["name"].is_string()) {
                tname = t["function"]["name"].as_string();
            } else if (t.contains("name") && t["name"].is_string()) {
                tname = t["name"].as_string();
            }
            bool t_cc = has_cache_control_field(t);
            parsed_tools.push_back(ParsedTool{std::move(tname), strip_tool_meta_fields(t).dump(), t_cc});
        }
        if (!append_selected_tools(parsed_tools, forced_tool_name, tools_json, tool_breakpoint_indices, err_msg)) {
            return false;
        }
    } else if (!forced_tool_name.empty()) {
        err_msg = "tool_choice references function '" + forced_tool_name + "' but no tools were provided";
        return false;
    }

    if (!req.contains("messages") || req["messages"].is_null()) {
        if (allow_empty_messages && !tools_json.empty()) return true;
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (!req["messages"].is_array()) {
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (req["messages"].as_array().empty()) {
        if (allow_empty_messages && !tools_json.empty()) return true;
        err_msg = "messages must be a non-empty array";
        return false;
    }
    for (const auto& jm : req["messages"].as_array()) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            err_msg = "each message must be an object with string role";
            return false;
        }
        ChatMessage cm;
        cm.role = jm["role"].as_string();
        if (cm.role == "developer") cm.role = "system";
        if (cm.role != "system" && cm.role != "user" && cm.role != "assistant" && cm.role != "tool") {
            err_msg = "Unsupported message role: " + cm.role;
            return false;
        }
        if (has_cache_control_field(jm)) {
            cm.cache_breakpoint = true;
        }
        if (jm.contains("name") && jm["name"].is_string()) cm.name = jm["name"].as_string();
        if (jm.contains("tool_call_id") && jm["tool_call_id"].is_string()) cm.tool_call_id = jm["tool_call_id"].as_string();
        if (jm.contains("reasoning_content") && jm["reasoning_content"].is_string()) {
            cm.reasoning_content = jm["reasoning_content"].as_string();
        } else if (jm.contains("reasoning") && jm["reasoning"].is_string()) {
            cm.reasoning_content = jm["reasoning"].as_string();
        }
        if (jm.contains("content") && jm["content"].is_string()) {
            cm.content = jm["content"].as_string();
        } else if (jm.contains("content") && jm["content"].is_array()) {
            for (const auto& part : jm["content"].as_array()) {
                if (part.is_string()) {
                    cm.parts.push_back(ContentPart{false, part.as_string(), 0, false});
                } else if (part.is_object()) {
                    const bool p_cc = has_cache_control_field(part);
                    if (p_cc) {
                        cm.cache_breakpoint = true;
                    }
                    std::string img_url;
                    if (!try_extract_image_block(part, img_url, err_msg)) return false;
                    if (!img_url.empty()) {
                        size_t pidx = cm.parts.size();
                        cm.parts.push_back(ContentPart{true, {}, 0, p_cc});
                        pending_images.push_back(PendingImageRef{msgs.size(), pidx, std::move(img_url)});
                    } else if (part.contains("text") && part["text"].is_string()) {
                        cm.parts.push_back(ContentPart{false, part["text"].as_string(), 0, p_cc});
                    }
                }
            }
        }
        if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
            for (const auto& jtc : jm["tool_calls"].as_array()) {
                if (!jtc.is_object()) continue;
                ToolCall tc;
                if (jtc.contains("id") && jtc["id"].is_string()) tc.id = jtc["id"].as_string();
                const Json& fn = (jtc.contains("function") && jtc["function"].is_object()) ? jtc["function"] : jtc;
                if (fn.contains("name") && fn["name"].is_string()) tc.name = fn["name"].as_string();
                if (fn.contains("arguments")) {
                    tc.arguments_json = fn["arguments"].is_string()
                        ? fn["arguments"].as_string()
                        : fn["arguments"].dump();
                }
                cm.tool_calls.push_back(std::move(tc));
            }
        }
        msgs.push_back(std::move(cm));
    }
    if (pending_images.size() > MAX_IMAGES_PER_REQUEST) {
        err_msg = "Too many images in one request (" + std::to_string(pending_images.size()) + "; the limit is " +
                  std::to_string(MAX_IMAGES_PER_REQUEST) + ")";
        return false;
    }
    return true;
}

// Stateless OpenAI POST /v1/responses adapter (NORTH_STAR.md 4.9):
// rejects previous_response_id with a named 400, accepts and drops encrypted reasoning items,
// and translates instructions + input items into ChatMessages and tool definitions.
inline bool parse_openai_responses_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& suppress_tools,
    std::string& err_msg,
    const std::string& default_effort = "none",
    std::string* forced_tool_name_out = nullptr
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = normalize_effort_string(default_effort);
    suppress_tools = false;
    if (forced_tool_name_out) forced_tool_name_out->clear();

    if (req.contains("previous_response_id") && !req["previous_response_id"].is_null()) {
        err_msg = "Unsupported parameter: 'previous_response_id' is not supported because /v1/responses is stateless";
        return false;
    }
    if (req.contains("reasoning") && req["reasoning"].is_object() &&
        req["reasoning"].contains("effort") && req["reasoning"]["effort"].is_string()) {
        if (!parse_effort_string(req["reasoning"]["effort"].as_string(), effort, err_msg)) return false;
    }
    effort = normalize_effort_string(effort);

    if (req.contains("instructions") && req["instructions"].is_string() && !req["instructions"].as_string().empty()) {
        ChatMessage sm;
        sm.role = "system";
        sm.content = req["instructions"].as_string();
        msgs.push_back(std::move(sm));
    }

    std::string forced_tool_name;
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const Json& tc = req["tool_choice"];
        if (tc.is_string()) {
            const std::string s = to_lower_ascii(trim_ows(tc.as_string()));
            if (s == "none") suppress_tools = true;
            else if (s == "auto") {}
            else {
                err_msg = "Unsupported tool_choice '" + tc.as_string() + "'";
                return false;
            }
        } else if (tc.is_object()) {
            const std::string ttype = (tc.contains("type") && tc["type"].is_string())
                ? to_lower_ascii(trim_ows(tc["type"].as_string())) : "";
            if (ttype == "function" && tc.contains("name") && tc["name"].is_string() && !tc["name"].as_string().empty()) {
                forced_tool_name = tc["name"].as_string();
            } else if (ttype == "auto") {}
            else if (ttype == "none") suppress_tools = true;
            else {
                err_msg = "Unsupported tool_choice.type '" + ttype + "'";
                return false;
            }
        } else {
            err_msg = "tool_choice must be a string or object";
            return false;
        }
    }
    if (forced_tool_name_out) *forced_tool_name_out = forced_tool_name;

    if (!suppress_tools && req.contains("tools") && req["tools"].is_array()) {
        std::vector<ParsedTool> parsed_tools;
        for (const auto& t : req["tools"].as_array()) {
            if (!t.is_object()) continue;
            std::string tname = (t.contains("name") && t["name"].is_string()) ? t["name"].as_string() : "";
            if (t.contains("function") && t["function"].is_object()) {
                if (tname.empty() && t["function"].contains("name") && t["function"]["name"].is_string()) {
                    tname = t["function"]["name"].as_string();
                }
                parsed_tools.push_back(ParsedTool{std::move(tname), strip_tool_meta_fields(t).dump(), false});
            } else if (!tname.empty()) {
                Json::Object fn;
                fn["name"] = tname;
                if (t.contains("description") && t["description"].is_string()) fn["description"] = t["description"].as_string();
                if (t.contains("parameters")) fn["parameters"] = t["parameters"];
                else fn["parameters"] = Json::Object{};
                Json::Object wrapped;
                wrapped["type"] = "function";
                wrapped["function"] = std::move(fn);
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(wrapped)).dump(), false});
            }
        }
        if (!append_selected_tools(parsed_tools, forced_tool_name, tools_json, tool_breakpoint_indices, err_msg)) {
            return false;
        }
    } else if (!forced_tool_name.empty()) {
        err_msg = "tool_choice references function '" + forced_tool_name + "' but no tools were provided";
        return false;
    }

    if (!req.contains("input") || req["input"].is_null()) {
        err_msg = "input is required";
        return false;
    }
    const Json& inp = req["input"];
    if (inp.is_string()) {
        ChatMessage um;
        um.role = "user";
        um.content = inp.as_string();
        msgs.push_back(std::move(um));
        return true;
    }
    if (!inp.is_array() || inp.as_array().empty()) {
        err_msg = "input must be a string or non-empty array of items";
        return false;
    }
    for (const auto& item : inp.as_array()) {
        if (!item.is_object()) continue;
        std::string itype = (item.contains("type") && item["type"].is_string()) ? item["type"].as_string() : "message";
        if (itype == "reasoning") {
            // Encrypted or opaque reasoning items from Codex are accepted and dropped cleanly.
            continue;
        }
        if (itype == "function_call") {
            ChatMessage am;
            am.role = "assistant";
            ToolCall tc;
            if (item.contains("call_id") && item["call_id"].is_string()) tc.id = item["call_id"].as_string();
            else if (item.contains("id") && item["id"].is_string()) tc.id = item["id"].as_string();
            if (item.contains("name") && item["name"].is_string()) tc.name = item["name"].as_string();
            if (item.contains("arguments")) {
                tc.arguments_json = item["arguments"].is_string() ? item["arguments"].as_string() : item["arguments"].dump();
            } else {
                tc.arguments_json = "{}";
            }
            am.tool_calls.push_back(std::move(tc));
            msgs.push_back(std::move(am));
            continue;
        }
        if (itype == "function_call_output") {
            ChatMessage tm;
            tm.role = "tool";
            if (item.contains("call_id") && item["call_id"].is_string()) tm.tool_call_id = item["call_id"].as_string();
            if (item.contains("output")) {
                tm.content = item["output"].is_string() ? item["output"].as_string() : item["output"].dump();
            }
            msgs.push_back(std::move(tm));
            continue;
        }
        std::string role = (item.contains("role") && item["role"].is_string()) ? item["role"].as_string() : "user";
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant") {
            err_msg = "Unsupported message role in input: " + role;
            return false;
        }
        ChatMessage cm;
        cm.role = role;
        if (item.contains("content")) {
            const Json& c = item["content"];
            if (c.is_string()) {
                cm.content = c.as_string();
            } else if (c.is_array()) {
                for (const auto& p : c.as_array()) {
                    if (p.is_string()) {
                        cm.parts.push_back(ContentPart{false, p.as_string(), 0, false});
                    } else if (p.is_object()) {
                        std::string ptype = (p.contains("type") && p["type"].is_string()) ? p["type"].as_string() : "";
                        if ((ptype == "input_text" || ptype == "output_text" || ptype == "text") &&
                            p.contains("text") && p["text"].is_string()) {
                            cm.parts.push_back(ContentPart{false, p["text"].as_string(), 0, false});
                        } else {
                            std::string img_url;
                            if (!try_extract_image_block(p, img_url, err_msg)) return false;
                            if (!img_url.empty()) {
                                size_t pidx = cm.parts.size();
                                cm.parts.push_back(ContentPart{true, {}, 0, false});
                                pending_images.push_back(PendingImageRef{msgs.size(), pidx, std::move(img_url)});
                            }
                        }
                    }
                }
            }
        }
        msgs.push_back(std::move(cm));
    }
    if (msgs.empty()) {
        err_msg = "input produced no usable messages";
        return false;
    }
    if (pending_images.size() > MAX_IMAGES_PER_REQUEST) {
        err_msg = "Too many images in one request (" + std::to_string(pending_images.size()) + "; the limit is " +
                  std::to_string(MAX_IMAGES_PER_REQUEST) + ")";
        return false;
    }
    return true;
}

} // namespace mi::server_detail
