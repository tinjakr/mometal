#pragma once

#include "../core/memory_governor.hpp"

#include <cctype>
#include <cstdint>
#include <string>
#include <sys/sysctl.h>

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

// Calibrated device classes for default-on Neural Engine prefill.
// Any device class without calibration keeps Neural Engine prefill off by default.
inline bool ane_device_is_calibrated(const std::string& chip_brand) noexcept {
    return chip_brand == "Apple M4 Max";
}

// Default Qwen4 ANE linear pack format:
// - M4+ (h16+): FWHT-W8A8 ("w8a8") beats f16 on 2048p speed (2003 vs 1833 tok/s), full-vocab KL (4.31e-3
//   vs 4.87e-3), top-1 (97.67% vs 96.51%), and uses half the RAM/disk (1.3 GiB vs 2.6 GiB).
// - M1-M3 (< h16): "f16" when it fits in 85% RAM with 4 GiB headroom, else half-size "w8a8".
inline std::string default_qwen4_ane_format(const std::string& arch,
                                            uint64_t total_ram_bytes,
                                            uint64_t weights_bytes,
                                            uint64_t f16_pack_bytes) {
    if (is_h16_or_newer_ane_arch(arch)) {
        return "w8a8";
    }
    const uint64_t ram_cap = (total_ram_bytes / 100ull) * 85ull;
    if (total_ram_bytes > 0 && weights_bytes + f16_pack_bytes + (4ull << 30) > ram_cap) {
        return "w8a8";
    }
    return "f16";
}

struct AneHostPolicy {
    uint64_t total_ram_bytes = 0;
    uint32_t total_ram_gib   = 0;
    bool     ane_calibrated  = false;  // true only for calibrated chip_brand classes
    std::string chip_brand;
};

inline AneHostPolicy probe_ane_host_policy() noexcept {
    AneHostPolicy pol{};
    const auto budgets = MemoryGovernor::compute_budgets();
    pol.total_ram_bytes = budgets.effective_ram_bytes;
    pol.total_ram_gib   = static_cast<uint32_t>(budgets.effective_ram_bytes / (1024ull * 1024ull * 1024ull));

    char brand[128] = {};
    size_t bsz = sizeof(brand) - 1u;
    if (::sysctlbyname("machdep.cpu.brand_string", brand, &bsz, nullptr, 0) == 0 && bsz > 0u) {
        brand[bsz < sizeof(brand) ? bsz : sizeof(brand) - 1u] = '\0';
        pol.chip_brand.assign(brand);
    }

    pol.ane_calibrated  = ane_device_is_calibrated(pol.chip_brand);
    return pol;
}

} // namespace mi
