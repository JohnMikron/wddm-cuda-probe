#pragma once

#include "wddm_probe/types.hpp"

#include <windows.h>

#include <cstdint>
#include <string>
#include <vector>

namespace wddm_probe {

struct PdhGpuProcessSnapshot {
    bool available = false;
    std::uint64_t total_dedicated_bytes = 0;
    std::uint64_t total_shared_bytes = 0;
    std::vector<ProcessVramEntry> processes;
};

// Pure parser for Windows PDH GPU Process Memory instance names:
// e.g. "pid_12004_luid_0x00000000_0x0000e0e0_phys_0"
bool parse_pdh_gpu_instance(const std::wstring& instance_name,
                            std::uint32_t& out_pid,
                            LUID& out_luid) noexcept;

// Queries inbox Windows PDH "\GPU Process Memory(*)\Dedicated Usage" and "Shared Usage"
// filtered strictly by exact 8-byte adapter LUID (works on NVIDIA, AMD, and Intel without admin).
PdhGpuProcessSnapshot query_pdh_gpu_processes(const LUID& adapter_luid, bool redact_procs);

} // namespace wddm_probe
