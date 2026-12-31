#include "wddm_probe/dxgi_probe.hpp"
#include "wddm_probe/json_writer.hpp"
#include "wddm_probe/nvml_dyn.hpp"
#include "wddm_probe/pdh_gpu_procs.hpp"
#include "wddm_probe/probes.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void check_near(double actual, double expected, double tol, const char* msg) {
    if (std::fabs(actual - expected) > tol) {
        std::cerr << "[FAIL] " << msg << " (actual=" << actual << ", expected=" << expected << ")\n";
        ++g_failures;
    }
}

void test_luid_matching() {
    LUID a{};
    a.LowPart = 0x12345678u;
    a.HighPart = 0x00000001;

    char cuda_same[8]{};
    std::memcpy(cuda_same, &a, 8);
    check(wddm_probe::luids_equal(a, cuda_same), "identical 8-byte LUIDs must match");

    char cuda_diff_low[8]{};
    std::memcpy(cuda_diff_low, &a, 8);
    cuda_diff_low[0] ^= 0x01;
    check(!wddm_probe::luids_equal(a, cuda_diff_low), "differing low byte must not match");

    char cuda_diff_high[8]{};
    std::memcpy(cuda_diff_high, &a, 8);
    cuda_diff_high[7] ^= 0x80;
    check(!wddm_probe::luids_equal(a, cuda_diff_high), "differing high byte must not match");

    const std::string hex = wddm_probe::luid_to_hex(a);
    check(hex == "0000000112345678", "luid_to_hex big-endian display order");
}

void test_overlap_and_bandwidth_math() {
    // Perfect overlap: 15 + 15, both = 15 => ratio 1.0
    check_near(wddm_probe::compute_overlap_ratio(15.0, 15.0, 15.0), 1.0, 1e-6, "perfect overlap");
    check(wddm_probe::classify_overlap(0.85) == wddm_probe::OverlapClassification::Concurrent, "concurrent >= 0.70");

    // Partial overlap: 15 + 15, both = 22.5 => saved 7.5 / 15 = 0.50
    check_near(wddm_probe::compute_overlap_ratio(15.0, 15.0, 22.5), 0.5, 1e-6, "partial overlap");
    check(wddm_probe::classify_overlap(0.50) == wddm_probe::OverlapClassification::Partial, "partial 0.30..0.69");

    // Serialized: 15 + 15, both = 30 => ratio 0.0
    check_near(wddm_probe::compute_overlap_ratio(15.0, 15.0, 30.0), 0.0, 1e-6, "serialized overlap");
    check_near(wddm_probe::compute_overlap_ratio(15.0, 15.0, 35.0), 0.0, 1e-6, "overlap clamped >= 0");
    check_near(wddm_probe::compute_overlap_ratio(15.0, 15.0, 10.0), 1.0, 1e-6, "overlap clamped <= 1");
    check(wddm_probe::classify_overlap(0.10) == wddm_probe::OverlapClassification::Serialized, "serialized < 0.30");

    // RTX 3060 12GB theoretical peak: mem_clk = 7,500,000 kHz, bus = 192-bit => 360.0 GB/s
    check_near(wddm_probe::compute_theoretical_dram_gbps(7500000u, 192u), 360.0, 0.01, "RTX 3060 peak DRAM GB/s");
    // 100 MB in 1 ms => 100 GB/s
    check_near(wddm_probe::compute_bandwidth_gbps(100000000ULL, 1.0), 100.0, 1e-6, "bandwidth GB/s");
}

void test_budget_and_prescription() {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    wddm_probe::VramBudgetReport b;
    b.dedicated_bytes = 12288ULL * kMiB;
    b.dxgi_memory_info_ok = true;
    b.dxgi_local_budget_bytes = 11000ULL * kMiB;
    b.dxgi_local_usage_bytes = 100ULL * kMiB;
    b.dxgi_non_local_pre_ctx_bytes = 0ULL;
    b.dxgi_non_local_usage_bytes = 74ULL * kMiB;
    b.cuda_mem_info_ok = true;
    b.cuda_total_bytes = 12288ULL * kMiB;
    b.cuda_free_bytes = 11300ULL * kMiB;

    wddm_probe::compute_budget_metrics(b);
    check(b.wddm_os_reserved_bytes == 1288ULL * kMiB, "wddm_os_reserved calculation");
    check(b.safe_alloc_bytes == (10900ULL - 256ULL) * kMiB, "safe_alloc respects DXGI remaining minus 256 MiB");
    check(b.over_report_gap_bytes == (11300ULL - 10644ULL) * kMiB, "nvidia-smi illusion gap");
    check(!b.active_spillover, "74 MiB CUDA ctx NON_LOCAL baseline must not false-positive as spillover");

    b.dxgi_non_local_pre_ctx_bytes = 32ULL * kMiB;
    wddm_probe::compute_budget_metrics(b);
    check(b.active_spillover, "pre-context NON_LOCAL >= 16 MiB triggers active spillover");

    wddm_probe::WddmEnvironment env;
    env.hags_state = wddm_probe::HagsState::ExplicitlyDisabled;
    wddm_probe::AdapterReport ar;
    ar.budget = b;
    ar.pcie.available = true;
    ar.pcie.curr_width = 4;
    ar.pcie.max_width = 16;
    ar.pcie.width_degraded = true;
    ar.pcie.degraded = true;
    ar.overlap.executed = true;
    ar.overlap.overlap_ratio = 0.12;
    ar.overlap.classification = wddm_probe::OverlapClassification::Serialized;
    ar.bandwidth.dram_ok = true;
    ar.bandwidth.dram_read_gbps = 320.0;
    ar.bandwidth.theoretical_dram_gbps = 360.0;
    ar.bandwidth.dram_pct_of_peak = 88.9;
    ar.bandwidth.pcie_htod_gbps = 24.0;

    const auto rx = wddm_probe::build_prescription(env, ar);
    check(rx.warnings.size() >= 3, "prescription flags spillover, PCIe width, and serialized overlap");
    check(rx.estimates.size() == 3, "prescription produces 4/8/10 GiB estimates");
    check(rx.estimates[0].fits_safe_vram && rx.estimates[2].fits_safe_vram, "4 and 10 GiB fit in 10644 MiB");
}

void test_basename_and_redaction() {
    check(wddm_probe::extract_basename_utf8(L"C:\\Program Files\\App\\sample.exe") == "sample.exe",
          "windows backslash basename extraction");
    check(wddm_probe::extract_basename_utf8(L"D:/tools/runner.exe") == "runner.exe",
          "forward slash basename extraction");
    check(wddm_probe::should_keep_process_name_when_redacted("dwm.exe"), "keep dwm.exe");
    check(wddm_probe::should_keep_process_name_when_redacted("System"), "keep System");
    check(!wddm_probe::should_keep_process_name_when_redacted("chrome.exe"), "redact third-party chrome.exe");
}

void test_json_writer_escaping() {
    wddm_probe::JsonWriter j;
    j.begin_object();
    j.kv_string("msg", "line1\n\"quoted\"\\path");
    j.kv_null("empty");
    j.kv_double("nan_safe", std::nan(""));
    j.kv_double("inf_safe", HUGE_VAL);
    j.end_object();
    const std::string out = j.str();
    check(out.find("line1\\n\\\"quoted\\\"\\\\path") != std::string::npos, "JSON escaping works");
    check(out.find("\"empty\": null") != std::string::npos, "JSON null formatting works");
    check(out.find("\"nan_safe\": 0.00") != std::string::npos, "NaN guarded to 0.00");
    check(out.find("\"inf_safe\": 0.00") != std::string::npos, "Inf guarded to 0.00");
}

void test_pdh_instance_parser() {
    std::uint32_t pid = 0;
    LUID luid{};
    check(wddm_probe::parse_pdh_gpu_instance(
              L"pid_12004_luid_0x00000000_0x0000e0e0_phys_0", pid, luid),
          "valid PDH GPU instance parses");
    check(pid == 12004u, "parsed PDH PID == 12004");
    check(luid.HighPart == 0 && luid.LowPart == 0x0000e0e0u, "parsed PDH LUID matches");

    check(wddm_probe::parse_pdh_gpu_instance(
              L"pid_4_luid_0x00000001_0x12345678_phys_1", pid, luid),
          "high-part LUID PDH instance parses");
    check(pid == 4u && luid.HighPart == 1 && luid.LowPart == 0x12345678u, "high-part LUID values match");

    check(!wddm_probe::parse_pdh_gpu_instance(L"not_a_gpu_instance", pid, luid),
          "malformed PDH instance rejected");
    check(!wddm_probe::parse_pdh_gpu_instance(L"pid_0_luid_0x0_0x1_phys_0", pid, luid),
          "PID 0 PDH instance rejected");
}

void test_external_spillover_and_active_pcie() {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    wddm_probe::VramBudgetReport b;
    b.dedicated_bytes = 12288ULL * kMiB;
    b.dxgi_memory_info_ok = true;
    b.dxgi_local_budget_bytes = 11000ULL * kMiB;
    b.dxgi_local_usage_bytes = 100ULL * kMiB;
    b.cuda_mem_info_ok = true;
    b.cuda_total_bytes = 12288ULL * kMiB;
    b.cuda_free_bytes = 600ULL * kMiB; // 11,688 MiB used (>= 92% of 11,000 budget)

    wddm_probe::ProcessVramEntry p;
    p.pid = 4242;
    p.name = "llama-server.exe";
    p.used_bytes = 9500ULL * kMiB;
    p.shared_bytes = 1536ULL * kMiB;
    p.is_system = false;
    b.processes.push_back(p);

    wddm_probe::compute_budget_metrics(b);
    check(b.external_spillover_active, "external spillover detected via PDH shared+budget");
    check(b.active_spillover, "active_spillover set when external process spills");
    check(b.processes[0].likely_spilling, "offending process flagged likely_spilling");
    check(b.top_spilling_process == "llama-server.exe", "top_spilling_process recorded");
    check(b.max_reclaimable_safe_bytes == (11000ULL - 256ULL) * kMiB, "max_reclaimable_safe_bytes computed");

    wddm_probe::WddmEnvironment env;
    wddm_probe::AdapterReport ar;
    ar.budget = b;
    ar.pcie.available = true;
    ar.pcie.curr_gen = 2;
    ar.pcie.max_gen = 4;
    ar.pcie.curr_width = 16;
    ar.pcie.max_width = 16;
    ar.pcie.gen_degraded = true;
    ar.pcie.degraded = true;

    const auto rx = wddm_probe::build_prescription(env, ar);
    bool saw_ext = false;
    bool saw_gen = false;
    for (const auto& w : rx.warnings) {
        if (w.code == "ACTIVE_EXTERNAL_PROCESS_SPILLOVER") saw_ext = true;
        if (w.code == "PCIE_GEN_DEGRADED") saw_gen = true;
    }
    check(saw_ext, "prescription emits ACTIVE_EXTERNAL_PROCESS_SPILLOVER");
    check(saw_gen, "prescription emits PCIE_GEN_DEGRADED under P0");
}

} // namespace

int main() {
    test_luid_matching();
    test_overlap_and_bandwidth_math();
    test_budget_and_prescription();
    test_basename_and_redaction();
    test_json_writer_escaping();
    test_pdh_instance_parser();
    test_external_spillover_and_active_pcie();

    if (g_failures > 0) {
        std::cerr << g_failures << " assertion(s) failed.\n";
        return 1;
    }
    std::cout << "test_luid_and_math: ALL PASSED\n";
    return 0;
}
