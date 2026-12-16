#include "options.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace mi::options {

namespace {

// Single sanctioned std::getenv site in the entire src/ tree (enforced by LINT gate, Defect #45).
const char* raw_env_lookup(const char* name) noexcept {
    if (!name || name[0] == '\0') return nullptr;
    return std::getenv(name);
}

std::string ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

static constexpr OptionSpec kOptionSpecs[] = {
#define MOMETAL_OPT_SPEC(Id, Name, Type, Scope, Flag, Doc) \
    OptionSpec{OptionId::Id, Name, OptionType::Type, OptionScope::Scope, Flag, Doc},
    MOMETAL_PUBLIC_OPTIONS(MOMETAL_OPT_SPEC)
    MOMETAL_DEV_OPTIONS(MOMETAL_OPT_SPEC)
#ifdef MOMETAL_RELEASE_NO_TEST_HOOKS
#define MOMETAL_OPT_SPEC_STRIPPED(Id, Name, Type, Scope, Flag, Doc) \
    OptionSpec{OptionId::Id, nullptr, OptionType::Type, OptionScope::Scope, "", ""},
    MOMETAL_TESTHOOK_OPTIONS(MOMETAL_OPT_SPEC_STRIPPED)
#undef MOMETAL_OPT_SPEC_STRIPPED
#else
    MOMETAL_TESTHOOK_OPTIONS(MOMETAL_OPT_SPEC)
#endif
#undef MOMETAL_OPT_SPEC
};

static_assert(sizeof(kOptionSpecs) / sizeof(kOptionSpecs[0]) == static_cast<size_t>(OptionId::Count),
              "OptionSpec table size mismatch");

const char* lookup_checked(OptionId id) noexcept {
    const auto idx = static_cast<size_t>(id);
    if (idx >= static_cast<size_t>(OptionId::Count)) return nullptr;
    const OptionSpec& spec = kOptionSpecs[idx];
#ifdef MOMETAL_RELEASE_NO_TEST_HOOKS
    if (spec.scope == OptionScope::TestHook) return nullptr;
#endif
    return raw_env_lookup(spec.env_name);
}

} // namespace

const OptionSpec& option_spec(OptionId id) noexcept {
    const auto idx = static_cast<size_t>(id);
    if (idx >= static_cast<size_t>(OptionId::Count)) return kOptionSpecs[0];
    return kOptionSpecs[idx];
}

bool parse_strict_bool(std::string_view val, const char* option_name) {
    const std::string low = ascii_lower(val);
    if (low == "1" || low == "true" || low == "yes" || low == "on") return true;
    if (low == "0" || low == "false" || low == "no" || low == "off") return false;
    throw std::invalid_argument(
        std::string("Invalid boolean value '") + std::string(val) + "' for option " +
        (option_name ? option_name : "<unknown>") + " (expected 1/true/yes/on or 0/false/no/off)");
}

bool is_set(OptionId id) {
    const char* raw = lookup_checked(id);
    return raw != nullptr && raw[0] != '\0';
}

bool get_bool(OptionId id, bool default_val) {
    const char* raw = lookup_checked(id);
    if (raw == nullptr || raw[0] == '\0') return default_val;
    return parse_strict_bool(raw, option_spec(id).env_name);
}

std::optional<int> get_int(OptionId id) {
    const char* raw = lookup_checked(id);
    if (raw == nullptr || raw[0] == '\0') return std::nullopt;
    const std::string_view sv(raw);
    int v = 0;
    auto res = std::from_chars(sv.data(), sv.data() + sv.size(), v, 10);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size()) {
        throw std::invalid_argument(
            std::string("Invalid integer value '") + raw + "' for option " + option_spec(id).env_name);
    }
    return v;
}

std::optional<uint64_t> get_u64(OptionId id) {
    const char* raw = lookup_checked(id);
    if (raw == nullptr || raw[0] == '\0') return std::nullopt;
    const std::string_view sv(raw);
    uint64_t v = 0;
    auto res = std::from_chars(sv.data(), sv.data() + sv.size(), v, 10);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size()) {
        throw std::invalid_argument(
            std::string("Invalid uint64 value '") + raw + "' for option " + option_spec(id).env_name);
    }
    return v;
}

std::optional<double> get_double(OptionId id) {
    const char* raw = lookup_checked(id);
    if (raw == nullptr || raw[0] == '\0') return std::nullopt;
    char* endp = nullptr;
    const double v = Json::parse_c_double(raw, &endp);
    if (endp == raw || (endp && *endp != '\0') || !std::isfinite(v)) {
        throw std::invalid_argument(
            std::string("Invalid float value '") + raw + "' for option " + option_spec(id).env_name);
    }
    return v;
}

std::optional<std::string> get_string(OptionId id) {
    const char* raw = lookup_checked(id);
    if (raw == nullptr || raw[0] == '\0') return std::nullopt;
    return std::string(raw);
}

} // namespace mi::options
