#pragma once

#include "wddm_probe/cuda_dyn.hpp"
#include "wddm_probe/dxgi_probe.hpp"
#include "wddm_probe/gguf_planner.hpp"
#include "wddm_probe/nvml_dyn.hpp"
#include "wddm_probe/types.hpp"

#include <string>

namespace wddm_probe {

// Module 1: OS, WDDM, HAGS, and TDR registry telemetry.
WddmEnvironment probe_wddm_environment();

// Module 2: DXGI WDDM budget vs CUDA/NVML free memory + pure math helper for unit tests.
void compute_budget_metrics(VramBudgetReport& budget);
VramBudgetReport probe_vram_budget(const DxgiAdapterInfo& dxgi,
                                   const CudaApi* cuda,
                                   bool has_cuda_ctx,
                                   const NvmlApi* nvml,
                                   nvmlDevice_t nvml_dev,
                                   bool redact_procs);

// Module 3: HAGS async copy vs compute stream overlap probe (<= 20 ms per step).
double compute_overlap_ratio(double t_compute_ms, double t_copy_ms, double t_both_ms) noexcept;
OverlapClassification classify_overlap(double ratio) noexcept;
StreamOverlapReport probe_stream_overlap(const CudaApi& cuda,
                                         CUfunction fn_spin_fma,
                                         std::uint32_t sm_count);

// Module 4: L2-resident, Cold-DRAM roofline, and pinned PCIe HtoD/DtoH bandwidth (<= 25 ms per launch).
double compute_theoretical_dram_gbps(std::uint32_t mem_clock_khz, std::uint32_t bus_width_bits) noexcept;
double compute_bandwidth_gbps(std::uint64_t bytes, double elapsed_ms) noexcept;
BandwidthReport probe_bandwidth(const CudaApi& cuda,
                                CUdevice dev,
                                CUfunction fn_bw_cs,
                                CUfunction fn_bw_cg);

// Module 5: Opt-in chunked WDDM spillover cliff detector (RAII + Ctrl+C safe).
CliffProbeReport probe_wddm_cliff(const CudaApi& cuda,
                                  IDXGIAdapter3* adapter3,
                                  CUfunction fn_bw_cs,
                                  std::uint32_t sm_count,
                                  const VramBudgetReport& budget,
                                  const BandwidthReport& baseline_bw);

// Module 6: Actionable prescription engine.
PrescriptionReport build_prescription(const WddmEnvironment& env, const AdapterReport& adapter);

// Renderers.
std::string render_cli_report(const ProbeSessionReport& report,
                              bool use_color,
                              const GgufSessionPlan* gguf = nullptr);
std::string render_json_report(const ProbeSessionReport& report,
                               const GgufSessionPlan* gguf = nullptr);

// Live lightweight WDDM spillover monitor (--watch).
int run_watch_mode(const CliOptions& opts,
                   const std::vector<DxgiAdapterInfo>& dxgi_adapters,
                   const CudaApi& cuda,
                   const NvmlApi& nvml,
                   bool use_color);

} // namespace wddm_probe
