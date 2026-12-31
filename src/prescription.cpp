#include "wddm_probe/probes.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

namespace wddm_probe {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

std::string fmt_mib(std::uint64_t mib) {
    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%llu MiB (%.2f GiB)",
                  static_cast<unsigned long long>(mib),
                  static_cast<double>(mib) / 1024.0);
    return std::string(buf);
}

} // namespace

PrescriptionReport build_prescription(const WddmEnvironment& env, const AdapterReport& adapter) {
    PrescriptionReport rx;
    const auto& b = adapter.budget;

    rx.safe_max_vram_mib = b.safe_alloc_bytes / kMiB;
    rx.nvidia_smi_illusion_mib = b.over_report_gap_bytes / kMiB;

    const std::uint64_t total_bytes =
        b.cuda_total_bytes > 0 ? b.cuda_total_bytes : b.dedicated_bytes;
    if (total_bytes > 0) {
        rx.safe_utilization_ratio =
            std::clamp(static_cast<double>(b.safe_alloc_bytes) / static_cast<double>(total_bytes), 0.0, 1.0);
    }

    // Estimate 1-token decode throughput ceiling for representative dense quant footprints.
    // Note: bytes_per_token ≈ model weight size (in decimal GB ≈ GiB * 1.07374).
    const double dram_gbps = adapter.bandwidth.dram_read_gbps;
    const double pcie_gbps = adapter.bandwidth.pcie_htod_gbps > 0.0 ? adapter.bandwidth.pcie_htod_gbps : 12.0;

    if (dram_gbps > 0.0) {
        for (std::uint32_t gib : {4u, 8u, 10u}) {
            const double weight_gb = static_cast<double>(gib) * 1.073741824;
            ModelEstimate est;
            est.model_gib = gib;
            est.fits_safe_vram = (static_cast<std::uint64_t>(gib) * 1024ULL <= rx.safe_max_vram_mib);
            est.estimated_tok_s_vram = dram_gbps / weight_gb;
            est.estimated_tok_s_spilled = pcie_gbps / weight_gb;
            rx.estimates.push_back(est);
        }
    }

    // Targeted warnings & actionable prescriptions.
    if (b.external_spillover_active) {
        WarningItem w;
        w.code = "ACTIVE_EXTERNAL_PROCESS_SPILLOVER";
        w.severity = "critical";
        w.message = "External process '" + b.top_spilling_process + "' is spilling " +
                    fmt_mib(b.top_spilling_shared_bytes / kMiB) +
                    " into Shared System RAM over PCIe.";
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Reduce layers (-ngl), switch KV cache to q8_0/q4_0, or close VRAM-heavy apps to eliminate active PCIe spillover.");
    } else if (b.active_spillover) {
        WarningItem w;
        w.code = "ACTIVE_NON_LOCAL_SPILLOVER";
        w.severity = "critical";
        w.message = "Adapter is already using " + fmt_mib(b.dxgi_non_local_usage_bytes / kMiB) +
                    " of NON_LOCAL shared system RAM over PCIe.";
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Close VRAM-heavy background apps (browsers, Electron apps) before launching an LLM.");
    }

    if (adapter.pcie.available && adapter.pcie.width_degraded) {
        WarningItem w;
        w.code = "PCIE_WIDTH_DEGRADED";
        w.severity = "warn";
        w.message = "PCIe link width is x" + std::to_string(adapter.pcie.curr_width) +
                    " (hardware supports x" + std::to_string(adapter.pcie.max_width) + ").";
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Check GPU slot/riser seating and motherboard lane bifurcation: x" +
            std::to_string(adapter.pcie.curr_width) + " severely caps MoE CPU-expert streaming and KV swap.");
    }
    if (adapter.pcie.available && adapter.pcie.gen_degraded) {
        WarningItem w;
        w.code = "PCIE_GEN_DEGRADED";
        w.severity = "warn";
        w.message = "PCIe link stayed at Gen" + std::to_string(adapter.pcie.curr_gen) +
                    " under active P0 load (hardware supports Gen" + std::to_string(adapter.pcie.max_gen) + ").";
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Inspect BIOS PCIe link speed setting or riser cable signal integrity: Gen" +
            std::to_string(adapter.pcie.curr_gen) + " limits host<->GPU transfer bandwidth.");
    }

    if (adapter.overlap.executed && adapter.overlap.classification == OverlapClassification::Serialized) {
        WarningItem w;
        w.code = "HAGS_SERIALIZED_STREAMS";
        w.severity = "warn";
        char buf[128]{};
        std::snprintf(buf, sizeof(buf),
                      "Async HtoD copy and compute streams are serialized (overlap ratio %.2f).",
                      adapter.overlap.overlap_ratio);
        w.message = buf;
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Enable Windows Hardware-Accelerated GPU Scheduling (HAGS) and reboot to restore async MoE DMA overlap.");
    } else if (env.hags_state == HagsState::ExplicitlyDisabled) {
        WarningItem w;
        w.code = "HAGS_DISABLED";
        w.severity = "warn";
        w.message = "HwSchMode is explicitly set to 1 (HAGS disabled).";
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Settings -> System -> Display -> Graphics -> Default graphics settings -> turn ON Hardware-accelerated GPU scheduling.");
    }

    if (adapter.bandwidth.dram_ok && adapter.bandwidth.theoretical_dram_gbps > 0.0 &&
        adapter.bandwidth.dram_pct_of_peak < 65.0) {
        WarningItem w;
        w.code = "LOW_DRAM_EFFICIENCY";
        w.severity = "warn";
        char buf[128]{};
        std::snprintf(buf, sizeof(buf),
                      "Cold-DRAM read hit only %.1f%% of theoretical peak (%.1f / %.1f GB/s).",
                      adapter.bandwidth.dram_pct_of_peak,
                      adapter.bandwidth.dram_read_gbps,
                      adapter.bandwidth.theoretical_dram_gbps);
        w.message = buf;
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Check GPU power state (P8 clock lock), thermal throttling, or competing background GPU load.");
    }

    const std::uint64_t ext_mib = b.system_external_used_bytes / kMiB;
    if (ext_mib >= 1536ULL) {
        WarningItem w;
        w.code = "HIGH_BACKGROUND_VRAM";
        w.severity = "warn";
        w.message = "External apps are already occupying " + fmt_mib(ext_mib) + " of dedicated VRAM.";
        rx.warnings.push_back(std::move(w));
        rx.recommendations.push_back(
            "Disable hardware acceleration in background browsers/chat apps to reclaim VRAM before loading larger quants.");
    }

    if (rx.safe_max_vram_mib > 0) {
        char util_buf[224]{};
        std::snprintf(util_buf, sizeof(util_buf),
                      "Target VRAM cap <= %llu MiB (ratio %.2f) for llama.cpp/ik_llama.cpp (--fit / -ngl), vLLM (--gpu-memory-utilization %.2f), ninfer-all, PolyStrata, or Ollama/LM Studio.",
                      static_cast<unsigned long long>(rx.safe_max_vram_mib),
                      rx.safe_utilization_ratio,
                      rx.safe_utilization_ratio);
        rx.recommendations.push_back(util_buf);
    }

    const std::uint64_t reclaim_mib = b.reclaimable_top3_bytes / kMiB;
    if (reclaim_mib >= 256ULL) {
        char rec_buf[192]{};
        std::snprintf(rec_buf, sizeof(rec_buf),
                      "Closing the top 3 non-system GPU apps would reclaim ~%llu MiB (%.2f GiB) of dedicated VRAM.",
                      static_cast<unsigned long long>(reclaim_mib),
                      static_cast<double>(reclaim_mib) / 1024.0);
        rx.recommendations.push_back(rec_buf);
    }

    if (rx.nvidia_smi_illusion_mib >= 512ULL) {
        char gap_buf[192]{};
        std::snprintf(gap_buf, sizeof(gap_buf),
                      "Avoid the %llu MiB \"nvidia-smi illusion\" red zone: allocations there succeed without OOM but risk PCIe spillover.",
                      static_cast<unsigned long long>(rx.nvidia_smi_illusion_mib));
        rx.recommendations.push_back(gap_buf);
    }

    return rx;
}

} // namespace wddm_probe
