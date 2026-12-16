// Pure C++20 macOS Mach VM & swap telemetry helpers for MemoryGovernor and CTest zero-swap gates.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#include <sys/sysctl.h>
#endif

namespace mi::vm {

struct VmSnapshot {
    uint64_t phys_footprint_bytes = 0;   // task_vm_info.phys_footprint (dirty + compressed)
    uint64_t resident_bytes = 0;         // task_vm_info.resident_size
    uint64_t swap_used_bytes = 0;        // vm.swapusage.xsu_used (system-wide)
    uint64_t available_ram_bytes = 0;    // free + inactive + speculative + purgeable (HOST_VM_INFO64)
    uint64_t total_ram_bytes = 0;        // hw.memsize
    uint64_t iogpu_wired_limit_bytes = 0;// iogpu.wired_limit_mb * 1 MiB (0 if unset)
};

inline uint64_t query_swap_used_bytes() noexcept {
#if defined(__APPLE__)
    struct xsw_usage sw{};
    size_t sz = sizeof(sw);
    if (sysctlbyname("vm.swapusage", &sw, &sz, nullptr, 0) == 0) {
        return static_cast<uint64_t>(sw.xsu_used);
    }
#endif
    return 0;
}

inline VmSnapshot capture_snapshot() noexcept {
    VmSnapshot out{};
#if defined(__APPLE__)
    task_vm_info_data_t tinfo{};
    mach_msg_type_number_t tcount = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&tinfo), &tcount) == KERN_SUCCESS) {
        out.phys_footprint_bytes = static_cast<uint64_t>(tinfo.phys_footprint);
        out.resident_bytes = static_cast<uint64_t>(tinfo.resident_size);
    }

    out.swap_used_bytes = query_swap_used_bytes();

    uint64_t memsize = 0;
    size_t msz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &msz, nullptr, 0) == 0) {
        out.total_ram_bytes = memsize;
    }

    uint64_t wired_mb = 0;
    size_t wsz = sizeof(wired_mb);
    if (sysctlbyname("iogpu.wired_limit_mb", &wired_mb, &wsz, nullptr, 0) == 0) {
        if (wsz == sizeof(uint32_t)) {
            uint32_t w32 = 0;
            std::memcpy(&w32, &wired_mb, sizeof(w32));
            wired_mb = static_cast<uint64_t>(w32);
        }
        if (wired_mb > 0) {
            out.iogpu_wired_limit_bytes = wired_mb * (1024ull * 1024ull);
        }
    }

    vm_size_t page_sz = 16384;
    host_page_size(mach_host_self(), &page_sz);
    vm_statistics64_data_t hinfo{};
    mach_msg_type_number_t hcount = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&hinfo), &hcount) == KERN_SUCCESS) {
        // On XNU, free_count already includes speculative_count, and inactive_count includes dirty
        // anonymous pages that require compression/swap to reclaim. Use free + file-backed external
        // pages (capped by total RAM) as a non-double-counted swap-free headroom estimate.
        const uint64_t avail_pages =
            static_cast<uint64_t>(hinfo.free_count) +
            static_cast<uint64_t>(hinfo.external_page_count);
        uint64_t avail_bytes = avail_pages * static_cast<uint64_t>(page_sz);
        if (out.total_ram_bytes > 0 && avail_bytes > out.total_ram_bytes) {
            avail_bytes = out.total_ram_bytes;
        }
        out.available_ram_bytes = avail_bytes;
    }
#endif
    return out;
}

} // namespace mi::vm
