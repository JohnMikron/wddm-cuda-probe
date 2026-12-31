#include "wddm_probe/probes.hpp"
#include "wddm_probe/pdh_gpu_procs.hpp"

#include <algorithm>
#include <cstddef>
#include <map>

namespace wddm_probe {

void compute_budget_metrics(VramBudgetReport& b) {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    b.dwm_safety_margin_bytes = 256ULL * kMiB;

    // Determine best available system-wide total/used VRAM figure.
    std::uint64_t total_ref = b.dedicated_bytes;
    if (b.cuda_mem_info_ok && b.cuda_total_bytes > 0) {
        total_ref = b.cuda_total_bytes;
    } else if (b.nvml_mem_info_ok && b.nvml_total_bytes > 0) {
        total_ref = b.nvml_total_bytes;
    }

    if (b.cuda_mem_info_ok && b.cuda_total_bytes >= b.cuda_free_bytes) {
        b.system_used_bytes = b.cuda_total_bytes - b.cuda_free_bytes;
    } else if (b.nvml_mem_info_ok) {
        b.system_used_bytes = b.nvml_used_bytes;
    } else if (b.dxgi_memory_info_ok) {
        b.system_used_bytes = b.dxgi_local_usage_bytes;
    }

    if (b.dxgi_memory_info_ok && b.system_used_bytes > b.dxgi_local_usage_bytes) {
        b.system_external_used_bytes = b.system_used_bytes - b.dxgi_local_usage_bytes;
    } else {
        b.system_external_used_bytes = 0;
    }

    if (b.dxgi_memory_info_ok && total_ref > b.dxgi_local_budget_bytes) {
        b.wddm_os_reserved_bytes = total_ref - b.dxgi_local_budget_bytes;
    } else {
        b.wddm_os_reserved_bytes = 0;
    }

    // WDDM's DXGI local.Budget represents the per-process target ceiling assigned by dxgmms2.sys.
    // Remaining process headroom before WDDM starts paging allocations into NON_LOCAL system RAM:
    const std::uint64_t dxgi_remaining =
        (b.dxgi_memory_info_ok && b.dxgi_local_budget_bytes > b.dxgi_local_usage_bytes)
            ? (b.dxgi_local_budget_bytes - b.dxgi_local_usage_bytes)
            : 0;

    std::uint64_t ceiling = 0;
    if (b.cuda_mem_info_ok && b.dxgi_memory_info_ok) {
        ceiling = std::min(b.cuda_free_bytes, dxgi_remaining);
    } else if (b.dxgi_memory_info_ok) {
        ceiling = dxgi_remaining;
    } else if (b.cuda_mem_info_ok) {
        ceiling = b.cuda_free_bytes;
    }

    b.safe_alloc_bytes = (ceiling > b.dwm_safety_margin_bytes)
                             ? (ceiling - b.dwm_safety_margin_bytes)
                             : 0;

    // Max Foreground Ceiling achievable if background apps are closed / evicted by WDDM.
    const std::uint64_t budget_minus_margin =
        (b.dxgi_memory_info_ok && b.dxgi_local_budget_bytes > b.dwm_safety_margin_bytes)
            ? (b.dxgi_local_budget_bytes - b.dwm_safety_margin_bytes)
            : 0;
    b.max_reclaimable_safe_bytes = std::max(b.safe_alloc_bytes, budget_minus_margin);

    const std::uint64_t reported_free = std::max(
        b.cuda_mem_info_ok ? b.cuda_free_bytes : 0ULL,
        b.nvml_mem_info_ok ? b.nvml_free_bytes : 0ULL);
    if ((b.cuda_mem_info_ok || b.nvml_mem_info_ok) && reported_free > b.safe_alloc_bytes) {
        b.over_report_gap_bytes = reported_free - b.safe_alloc_bytes;
    } else {
        b.over_report_gap_bytes = 0;
    }

    // Note: Creating a CUDA context on WDDM routinely maps ~64-128 MiB of NON_LOCAL
    // system RAM for driver pushbuffers/command queues even when VRAM is mostly empty.
    // Flag self spillover only if NON_LOCAL was already significant before context init
    // OR grew beyond normal driver overhead (> 160 MiB above pre-context baseline).
    const std::uint64_t ctx_delta =
        b.dxgi_non_local_usage_bytes > b.dxgi_non_local_pre_ctx_bytes
            ? (b.dxgi_non_local_usage_bytes - b.dxgi_non_local_pre_ctx_bytes)
            : 0ULL;
    const bool pre_ctx_spilled = (b.dxgi_non_local_pre_ctx_bytes >= 16ULL * kMiB);
    const bool excess_non_local = (ctx_delta >= 160ULL * kMiB);

    // External-process active spillover detection via PDH Dedicated + Shared counters.
    b.external_spillover_active = false;
    b.top_spilling_process.clear();
    b.top_spilling_shared_bytes = 0;

    const std::uint64_t total_used =
        b.system_used_bytes > 0 ? b.system_used_bytes : b.pdh_total_dedicated_bytes;
    const std::uint64_t budget_ref =
        b.dxgi_local_budget_bytes > 0 ? b.dxgi_local_budget_bytes : b.dedicated_bytes;

    for (auto& p : b.processes) {
        p.likely_spilling = false;
        if (p.is_system || p.access_denied) {
            continue;
        }
        const std::uint64_t p_ded = p.used_bytes.value_or(0);
        const std::uint64_t p_shr = p.shared_bytes.value_or(0);
        const bool near_budget_spill =
            (budget_ref > 0 && total_used * 100ULL >= budget_ref * 92ULL && p_shr >= 256ULL * kMiB);
        const bool massive_shared_spill =
            (p_shr >= 1024ULL * kMiB && p_ded >= 512ULL * kMiB);
        if (near_budget_spill || massive_shared_spill) {
            p.likely_spilling = true;
            b.external_spillover_active = true;
            if (p_shr > b.top_spilling_shared_bytes) {
                b.top_spilling_shared_bytes = p_shr;
                b.top_spilling_process = p.name;
            }
        }
    }

    if (!b.external_spillover_active &&
        budget_ref > 0 &&
        b.pdh_total_shared_bytes >= 768ULL * kMiB &&
        total_used * 100ULL >= budget_ref * 95ULL) {
        b.external_spillover_active = true;
        b.top_spilling_shared_bytes = b.pdh_total_shared_bytes;
        b.top_spilling_process = "background GPU workloads";
    }

    b.active_spillover =
        (b.dxgi_memory_info_ok && (pre_ctx_spilled || excess_non_local)) ||
        b.external_spillover_active;
}

VramBudgetReport probe_vram_budget(const DxgiAdapterInfo& dxgi,
                                   const CudaApi* cuda,
                                   bool has_cuda_ctx,
                                   const NvmlApi* nvml,
                                   nvmlDevice_t nvml_dev,
                                   bool redact_procs) {
    VramBudgetReport report;
    report.dedicated_bytes = dxgi.dedicated_video_memory;
    report.shared_system_bytes = dxgi.shared_system_memory;

    const DxgiMemorySnapshot snap = query_dxgi_memory(dxgi.adapter3.Get());
    report.dxgi_memory_info_ok = snap.ok;
    report.dxgi_local_budget_bytes = snap.local_budget;
    report.dxgi_local_usage_bytes = snap.local_current_usage;
    report.dxgi_local_avail_res_bytes = snap.local_available_reservation;
    report.dxgi_local_curr_res_bytes = snap.local_current_reservation;
    report.dxgi_non_local_budget_bytes = snap.non_local_budget;
    report.dxgi_non_local_usage_bytes = snap.non_local_current_usage;

    if (cuda && cuda->loaded() && has_cuda_ctx && cuda->cuMemGetInfo_v2) {
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        if (cuda->cuMemGetInfo_v2(&free_b, &total_b) == CUDA_SUCCESS) {
            report.cuda_mem_info_ok = true;
            report.cuda_free_bytes = static_cast<std::uint64_t>(free_b);
            report.cuda_total_bytes = static_cast<std::uint64_t>(total_b);
        }
    }

    std::vector<ProcessVramEntry> nvml_procs;
    if (nvml && nvml->loaded() && nvml_dev) {
        (void)nvml->query_memory(nvml_dev, report);
        nvml_procs = nvml->query_processes(nvml_dev, redact_procs);
    }

    // Query inbox Windows PDH "\GPU Process Memory(*)\Dedicated Usage" & "Shared Usage"
    // for exact per-process VRAM attribution under WDDM (works even when NVML reports N/A
    // and works in DXGI-Only Mode on AMD/Intel GPUs!).
    const PdhGpuProcessSnapshot pdh = query_pdh_gpu_processes(dxgi.luid, redact_procs);
    if (pdh.available && !pdh.processes.empty()) {
        report.pdh_available = true;
        report.pdh_total_dedicated_bytes = pdh.total_dedicated_bytes;
        report.pdh_total_shared_bytes = pdh.total_shared_bytes;

        std::map<std::uint32_t, std::string> nvml_kind_by_pid;
        for (const auto& np : nvml_procs) {
            nvml_kind_by_pid[np.pid] = np.kind;
        }

        report.processes = pdh.processes;
        for (auto& p : report.processes) {
            auto it = nvml_kind_by_pid.find(p.pid);
            if (it != nvml_kind_by_pid.end()) {
                p.kind = it->second;
            }
        }

        // Compute top-3 reclaimable dedicated VRAM from non-system user processes.
        int counted = 0;
        for (const auto& p : report.processes) {
            if (p.is_system || p.access_denied) {
                continue;
            }
            if (p.used_bytes.has_value() && *p.used_bytes > 0) {
                report.reclaimable_top3_bytes += *p.used_bytes;
                if (++counted >= 3) {
                    break;
                }
            }
        }
    } else {
        report.processes = std::move(nvml_procs);
    }

    compute_budget_metrics(report);
    return report;
}

} // namespace wddm_probe
