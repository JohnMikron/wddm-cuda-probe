#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace wddm_probe {

struct CliOptions {
    bool json = false;
    bool probe_cliff = false;
    bool redact_procs = false;
    bool include_software = false;
    bool no_color = false;
    bool check_mode = false;
    bool watch_mode = false;
    std::uint32_t watch_interval_ms = 1000u;
    std::optional<std::uint32_t> watch_count;
    std::string gguf_path;
    std::uint32_t gguf_ctx = 8192u;
    std::string gguf_kv = "f16";
    std::uint32_t gguf_parallel = 1u;
    bool show_help = false;
    bool show_version = false;
    std::optional<int> device_index;
};

enum class HagsState {
    ExplicitlyEnabled,
    ExplicitlyDisabled,
    OsDefault
};

struct WddmEnvironment {
    std::string os_name;          // "Windows 11" or "Windows 10"
    std::string display_version;  // e.g. "25H2"
    std::uint32_t major_version = 0;
    std::uint32_t minor_version = 0;
    std::uint32_t build_number = 0;
    std::uint32_t ubr = 0;

    HagsState hags_state = HagsState::OsDefault;
    std::optional<std::uint32_t> hw_sch_mode_raw;
    bool hags_likely_active = false;

    std::optional<std::uint32_t> tdr_level;
    std::uint32_t tdr_delay_sec = 2;
    bool tdr_delay_is_default = true;
    std::uint32_t tdr_ddi_delay_sec = 5;
    bool tdr_ddi_delay_is_default = true;

    bool cuda_dll_loaded = false;
    bool nvml_dll_loaded = false;
    int cuda_driver_version = 0;          // e.g. 13000
    std::string driver_version_string;    // e.g. "610.88"

    std::uint64_t host_ram_total_bytes = 0;
    std::uint64_t host_ram_avail_bytes = 0;
    std::uint64_t host_commit_total_bytes = 0;
    std::uint64_t host_commit_avail_bytes = 0;
};

struct ProcessVramEntry {
    std::uint32_t pid = 0;
    std::string name;             // Executable basename only, or "proc_N" when redacted
    std::string kind;             // "graphics", "compute", "graphics+compute", "wddm"
    std::optional<std::uint64_t> used_bytes;
    std::optional<std::uint64_t> shared_bytes;
    bool is_system = false;
    bool access_denied = false;
    bool likely_spilling = false;
};

struct PcieLinkInfo {
    bool available = false;
    std::uint32_t idle_gen = 0;
    std::uint32_t curr_gen = 0;
    std::uint32_t max_gen = 0;
    std::uint32_t curr_width = 0;
    std::uint32_t max_width = 0;
    bool width_degraded = false;
    bool gen_degraded = false;
    bool degraded = false;
    bool active_p0_sampled = false;
    std::string bus_id;
};

struct Bar1Info {
    bool available = false;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::uint64_t used_bytes = 0;
    bool rebar_enabled = false;
};

struct GpuLiveTelemetry {
    bool available = false;
    std::optional<std::uint32_t> temperature_c;
    std::optional<double> power_watts;
    std::optional<std::uint32_t> pstate;
    std::optional<std::uint32_t> gpu_util_pct;
    std::optional<std::uint32_t> mem_util_pct;
};

struct VramBudgetReport {
    std::uint64_t dedicated_bytes = 0;
    std::uint64_t shared_system_bytes = 0;

    bool dxgi_memory_info_ok = false;
    std::uint64_t dxgi_local_budget_bytes = 0;
    std::uint64_t dxgi_local_usage_bytes = 0;
    std::uint64_t dxgi_local_avail_res_bytes = 0;
    std::uint64_t dxgi_local_curr_res_bytes = 0;

    std::uint64_t dxgi_non_local_budget_bytes = 0;
    std::uint64_t dxgi_non_local_usage_bytes = 0;
    std::uint64_t dxgi_non_local_pre_ctx_bytes = 0;

    bool cuda_mem_info_ok = false;
    std::uint64_t cuda_free_bytes = 0;
    std::uint64_t cuda_total_bytes = 0;

    bool nvml_mem_info_ok = false;
    std::uint64_t nvml_total_bytes = 0;
    std::uint64_t nvml_used_bytes = 0;
    std::uint64_t nvml_free_bytes = 0;
    std::uint64_t nvml_reserved_bytes = 0;

    std::uint64_t wddm_os_reserved_bytes = 0;
    std::uint64_t system_used_bytes = 0;
    std::uint64_t system_external_used_bytes = 0;
    std::uint64_t dwm_safety_margin_bytes = 256ULL * 1024ULL * 1024ULL;
    std::uint64_t safe_alloc_bytes = 0;
    std::uint64_t max_reclaimable_safe_bytes = 0;
    std::uint64_t over_report_gap_bytes = 0;
    bool active_spillover = false;
    bool external_spillover_active = false;
    std::string top_spilling_process;
    std::uint64_t top_spilling_shared_bytes = 0;

    bool pdh_available = false;
    std::uint64_t pdh_total_dedicated_bytes = 0;
    std::uint64_t pdh_total_shared_bytes = 0;
    std::uint64_t reclaimable_top3_bytes = 0;

    std::vector<ProcessVramEntry> processes;
};

enum class OverlapClassification {
    Unavailable,
    Concurrent,
    Partial,
    Serialized
};

struct StreamOverlapReport {
    bool executed = false;
    std::string error;
    std::uint32_t transfer_mib = 16;
    std::uint32_t copy_iters = 0;
    std::uint32_t fma_iters = 0;
    double t_compute_ms = 0.0;
    double t_copy_ms = 0.0;
    double t_both_ms = 0.0;
    double overlap_ratio = 0.0;
    OverlapClassification classification = OverlapClassification::Unavailable;
};

struct BandwidthReport {
    bool executed = false;
    std::string error;
    std::uint64_t l2_cache_bytes = 0;
    std::uint32_t memory_clock_khz = 0;
    std::uint32_t core_clock_khz = 0;
    std::uint32_t bus_width_bits = 0;
    std::uint32_t sm_count = 0;
    std::uint32_t async_engine_count = 0;
    double theoretical_dram_gbps = 0.0;

    bool pcie_ok = false;
    std::uint32_t pcie_buffer_mib = 32;
    double pcie_htod_gbps = 0.0;
    double pcie_dtoh_gbps = 0.0;
    bool pageable_ok = false;
    double pageable_htod_gbps = 0.0;
    bool pcie_bidir_ok = false;
    double pcie_bidir_gbps = 0.0;
    bool host_dram_ok = false;
    double host_dram_read_gbps = 0.0;
    std::uint32_t host_dram_threads = 0;

    bool l2_ok = false;
    std::uint32_t l2_buffer_kib = 0;
    double l2_read_gbps = 0.0;
    double l2_launch_ms = 0.0;

    bool dram_ok = false;
    std::uint32_t dram_buffer_mib = 0;
    double dram_read_gbps = 0.0;
    double dram_pct_of_peak = 0.0;
    double dram_launch_ms = 0.0;
};

struct CliffStep {
    std::uint64_t allocated_mib = 0;
    std::uint64_t non_local_mib = 0;
    double bandwidth_gbps = 0.0;
    double pct_of_baseline = 0.0;
    double pct_of_peak = 0.0;
    bool oom = false;
    bool spilled = false;
};

struct CliffProbeReport {
    bool requested = false;
    bool executed = false;
    bool interrupted = false;
    bool cliff_detected = false;
    std::string error;
    double baseline_bw_gbps = 0.0;
    std::uint64_t baseline_non_local_bytes = 0;
    std::uint64_t cliff_process_alloc_mib = 0;
    std::uint64_t cliff_total_used_mib = 0;
    double pre_cliff_gbps = 0.0;
    double post_cliff_gbps = 0.0;
    double slowdown_factor = 0.0;
    std::string trigger_reason;
    std::vector<CliffStep> steps;
};

struct ModelEstimate {
    std::uint32_t model_gib = 0;
    bool fits_safe_vram = false;
    double estimated_tok_s_vram = 0.0;
    double estimated_tok_s_spilled = 0.0;
};

struct WarningItem {
    std::string code;
    std::string severity; // "warn" or "critical"
    std::string message;
};

struct PrescriptionReport {
    std::uint64_t safe_max_vram_mib = 0;
    double safe_utilization_ratio = 0.0;
    std::uint64_t nvidia_smi_illusion_mib = 0;
    std::vector<ModelEstimate> estimates;
    std::vector<std::string> recommendations;
    std::vector<WarningItem> warnings;
};

struct AdapterReport {
    int dxgi_index = -1;
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint64_t luid_u64 = 0;
    std::string luid_hex;
    bool is_software = false;
    std::uint32_t wddm_version_raw = 0;
    std::string wddm_version_str;
    std::string gpu_role;

    bool cuda_matched = false;
    int cuda_device = -1;
    int compute_major = 0;
    int compute_minor = 0;
    bool integrated = false;
    bool vmm_supported = false;
    bool ptx_loaded = false;
    std::string ptx_error;

    PcieLinkInfo pcie;
    Bar1Info bar1;
    GpuLiveTelemetry telemetry;
    VramBudgetReport budget;
    StreamOverlapReport overlap;
    BandwidthReport bandwidth;
    CliffProbeReport cliff;
    PrescriptionReport prescription;
};

struct ProbeSessionReport {
    std::string schema_version = "1.0";
    std::string tool_version;
    bool dxgi_only_mode = false;
    double elapsed_ms = 0.0;
    WddmEnvironment env;
    std::vector<AdapterReport> adapters;
    std::vector<std::string> global_notes;
};

std::atomic<bool>& get_cancel_flag();

} // namespace wddm_probe
