#pragma once

#include "../core/memory_governor.hpp"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/sysctl.h>

#ifndef MOMETAL_PUBLIC_FRAMEWORKS_ONLY
extern "C" int csr_get_active_config(uint32_t* config) __attribute__((weak_import));
#endif

namespace mi {

std::string detect_ane_arch();

inline bool is_h16_or_newer_ane_arch(const std::string& arch) noexcept {
    if (arch.size() < 3u || (arch[0] != 'h' && arch[0] != 'H')) return false;
    int gen = 0;
    size_t i = 1u;
    bool any = false;
    while (i < arch.size() && std::isdigit(static_cast<unsigned char>(arch[i]))) {
        gen = gen * 10 + (arch[i] - '0');
        any = true;
        ++i;
        if (gen > 999) return false;
    }
    return any && gen >= 16;
}

// Single source of truth for ANE MLP 4-bit pack format preference across builder, loader, and CLI:
// - M4+ (h16+): prefer native int4 ("hf4"), then "nf4", then "lut4".
// - M1-M3 (h13-h15) or unknown arch: prefer palettized ("nf4", "lut4") over "hf4" (where hf4 promotes to INT8).
inline std::array<const char*, 3> preferred_ane_format_order(const std::string& arch) noexcept {
    if (is_h16_or_newer_ane_arch(arch)) {
        return {"hf4", "nf4", "lut4"};
    }
    return {"nf4", "lut4", "hf4"};
}

inline std::string default_ane_format_for_arch(const std::string& arch) {
    return std::string(preferred_ane_format_order(arch)[0]);
}

struct AneHostPolicy {
    uint64_t total_ram_bytes = 0;
    uint32_t total_ram_gib   = 0;
    bool     sip_fs_enabled  = true;   // true = SIP blocks private ANE compiler cache access
    bool     simulate_sip    = false;  // set by MOMETAL_SIMULATE_SIP=1
    bool     allow_ane_share = false;  // true only when SIP allows cache access & RAM fits
    bool     prefer_ane_mlp  = false;
    std::string chip_brand;
};

inline bool ane_env_is_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T');
}

inline AneHostPolicy probe_ane_host_policy() noexcept {
    AneHostPolicy pol{};
    const auto budgets = MemoryGovernor::compute_budgets();
    pol.total_ram_bytes = budgets.effective_ram_bytes;
    pol.total_ram_gib   = static_cast<uint32_t>(budgets.effective_ram_bytes / (1024ull * 1024ull * 1024ull));

    char brand[128] = {};
    size_t bsz = sizeof(brand);
    if (::sysctlbyname("machdep.cpu.brand_string", brand, &bsz, nullptr, 0) == 0 && bsz > 0) {
        pol.chip_brand.assign(brand);
    }

    pol.simulate_sip = ane_env_is_one("MOMETAL_SIMULATE_SIP");
#ifdef MOMETAL_PUBLIC_FRAMEWORKS_ONLY
    pol.sip_fs_enabled = true;
    pol.allow_ane_share = false;
    pol.prefer_ane_mlp  = false;
#else
    if (pol.simulate_sip) {
        pol.sip_fs_enabled = true;
    } else if (csr_get_active_config != nullptr) {
        uint32_t cfg = 0u;
        if (csr_get_active_config(&cfg) == 0) {
            // CSR_ALLOW_UNRESTRICTED_FS = 0x2
            pol.sip_fs_enabled = ((cfg & 0x2u) == 0u);
        }
    }

    // Weight sharing reads compiled ANE cache blobs and requires SIP unrestricted FS or explicit path override.
    pol.allow_ane_share = !pol.sip_fs_enabled && (pol.total_ram_gib >= 24u);
    pol.prefer_ane_mlp  = (pol.total_ram_gib >= 24u);
#endif
    return pol;
}

} // namespace mi
