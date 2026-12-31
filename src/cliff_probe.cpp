#include "wddm_probe/probes.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace wddm_probe {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kChunkBytes = 64ULL * kMiB;
constexpr unsigned int kThreadsPerBlock = 256u;

bool has_safe_system_commit_headroom() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return false;
    }
    // Never risk system commit exhaustion; keep at least 1.5 GiB commit headroom.
    return ms.ullAvailPageFile > (1536ULL * kMiB);
}

bool measure_chunk_bw(const CudaApi& cuda,
                      CUfunction fn_bw_cs,
                      unsigned int grid_x,
                      CUstream stream,
                      CUevent ev_start,
                      CUevent ev_end,
                      CUdeviceptr chunk_ptr,
                      std::uint32_t iters,
                      CUdeviceptr sink,
                      double& out_gbps) {
    std::uint64_t num_vec4 = kChunkBytes / 16ULL;
    void* params[4] = { &chunk_ptr, &num_vec4, &iters, &sink };

    if (cuda.cuEventRecord(ev_start, stream) != CUDA_SUCCESS ||
        cuda.cuLaunchKernel(fn_bw_cs, grid_x, 1, 1, kThreadsPerBlock, 1, 1, 0, stream, params, nullptr) != CUDA_SUCCESS ||
        cuda.cuEventRecord(ev_end, stream) != CUDA_SUCCESS ||
        cuda.cuEventSynchronize(ev_end) != CUDA_SUCCESS) {
        return false;
    }
    float ms = 0.0f;
    if (cuda.cuEventElapsedTime(&ms, ev_start, ev_end) != CUDA_SUCCESS || ms <= 0.0f) {
        return false;
    }
    const std::uint64_t total_bytes = kChunkBytes * static_cast<std::uint64_t>(iters);
    out_gbps = compute_bandwidth_gbps(total_bytes, static_cast<double>(ms));
    return true;
}

} // namespace

CliffProbeReport probe_wddm_cliff(const CudaApi& cuda,
                                  IDXGIAdapter3* adapter3,
                                  CUfunction fn_bw_cs,
                                  std::uint32_t sm_count,
                                  const VramBudgetReport& budget,
                                  const BandwidthReport& baseline_bw) {
    CliffProbeReport rep;
    rep.requested = true;

    if (!fn_bw_cs || !adapter3) {
        rep.error = "Cliff probe requires both DXGI IDXGIAdapter3 and probe_bw_v4_u32_cs";
        return rep;
    }

    const DxgiMemorySnapshot init_snap = query_dxgi_memory(adapter3);
    rep.baseline_non_local_bytes = init_snap.non_local_current_usage;

    // Reusable 16 MiB non-zero host pattern to force physical page backing per 64 MiB chunk.
    constexpr std::size_t kPatternBytes = 16ULL * kMiB;
    void* raw_host = nullptr;
    if (cuda.cuMemAllocHost_v2(&raw_host, kPatternBytes) != CUDA_SUCCESS) {
        rep.error = "Failed to allocate host staging buffer for cliff probe";
        return rep;
    }
    UniqueCuHostMem host_pat(&cuda, raw_host);
    auto* u32 = static_cast<std::uint32_t*>(host_pat.get());
    for (std::size_t i = 0; i < kPatternBytes / 4; ++i) {
        u32[i] = static_cast<std::uint32_t>(i * 1664525u + 1013904223u) | 1u;
    }

    CUdeviceptr raw_sink = 0;
    CUstream raw_stream = nullptr;
    CUevent raw_evs = nullptr;
    CUevent raw_eve = nullptr;
    if (cuda.cuMemAlloc_v2(&raw_sink, 16) != CUDA_SUCCESS ||
        cuda.cuStreamCreate(&raw_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuda.cuEventCreate(&raw_evs, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
        cuda.cuEventCreate(&raw_eve, CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
        if (raw_sink) (void)cuda.cuMemFree_v2(raw_sink);
        if (raw_stream) (void)cuda.cuStreamDestroy_v2(raw_stream);
        if (raw_evs) (void)cuda.cuEventDestroy_v2(raw_evs);
        if (raw_eve) (void)cuda.cuEventDestroy_v2(raw_eve);
        rep.error = "Failed to initialize CUDA resources for cliff probe";
        return rep;
    }
    UniqueCuMem sink(&cuda, raw_sink);
    UniqueCuStream stream(&cuda, raw_stream);
    UniqueCuEvent ev_start(&cuda, raw_evs);
    UniqueCuEvent ev_end(&cuda, raw_eve);

    const unsigned int grid_x = std::clamp(sm_count * 8u, 32u, 2048u);

    // Estimate step window: ramp gently to ~256 MiB below safe ceiling, then probe up to +1024 MiB past it
    // (strictly bounded by dedicated VRAM + 1024 MiB and OS commit safety reserve).
    const std::uint64_t safe_mib = budget.safe_alloc_bytes / kMiB;
    const std::uint64_t start_probe_mib = safe_mib > 256ULL ? (safe_mib - 256ULL) : 64ULL;
    const std::uint64_t max_alloc_mib = std::min<std::uint64_t>(
        safe_mib + 1024ULL,
        (budget.dedicated_bytes / kMiB) + 512ULL);

    // Calibrate inner pass count for ~8 ms per 64 MiB chunk scan.
    const double est_dram = baseline_bw.dram_read_gbps > 10.0 ? baseline_bw.dram_read_gbps : 150.0;
    const double one_pass_ms = static_cast<double>(kChunkBytes) / (est_dram * 1e6);
    const std::uint32_t pass_iters = static_cast<std::uint32_t>(
        std::clamp(std::floor(8.0 / std::max(one_pass_ms, 0.05)), 1.0, 64.0));

    // All allocated chunks are owned by RAII vector; destroyed automatically on return or Ctrl+C.
    std::vector<UniqueCuMem> chunks;
    chunks.reserve(static_cast<std::size_t>((max_alloc_mib / 64ULL) + 2ULL));

    std::uint64_t allocated_mib = 0;
    double last_healthy_bw = baseline_bw.dram_read_gbps;
    std::uint64_t external_used_mib = budget.system_external_used_bytes / kMiB;

    rep.executed = true;
    rep.baseline_bw_gbps = baseline_bw.dram_read_gbps;

    while (allocated_mib + 64ULL <= max_alloc_mib) {
        if (get_cancel_flag().load()) {
            rep.interrupted = true;
            rep.trigger_reason = "Interrupted by user (Ctrl+C)";
            break;
        }
        if (!has_safe_system_commit_headroom()) {
            rep.trigger_reason = "Stopped early to protect system commit limit";
            break;
        }

        CUdeviceptr raw_chunk = 0;
        const CUresult arc = cuda.cuMemAlloc_v2(&raw_chunk, static_cast<std::size_t>(kChunkBytes));
        if (arc == CUDA_ERROR_OUT_OF_MEMORY || arc != CUDA_SUCCESS) {
            CliffStep step;
            step.allocated_mib = allocated_mib + 64ULL;
            step.oom = true;
            step.spilled = true;
            const DxgiMemorySnapshot snap = query_dxgi_memory(adapter3);
            step.non_local_mib = snap.non_local_current_usage / kMiB;
            rep.steps.push_back(step);

            rep.cliff_detected = true;
            rep.cliff_process_alloc_mib = allocated_mib;
            rep.cliff_total_used_mib = allocated_mib + external_used_mib;
            rep.pre_cliff_gbps = last_healthy_bw;
            rep.post_cliff_gbps = 0.0;
            rep.trigger_reason = (arc == CUDA_ERROR_OUT_OF_MEMORY)
                                     ? "CUDA_ERROR_OUT_OF_MEMORY"
                                     : cuda.format_error(arc);
            break;
        }

        chunks.emplace_back(&cuda, raw_chunk);
        allocated_mib += 64ULL;

        // Touch the new chunk with non-zero bytes so WDDM commits physical pages immediately.
        for (std::uint64_t off = 0; off < kChunkBytes; off += kPatternBytes) {
            const CUresult crc = cuda.cuMemcpyHtoDAsync_v2(
                chunks.back().get() + off, host_pat.get(), kPatternBytes, stream.get());
            if (crc != CUDA_SUCCESS) {
                break;
            }
        }
        (void)cuda.cuStreamSynchronize(stream.get());

        const DxgiMemorySnapshot snap = query_dxgi_memory(adapter3);
        const std::uint64_t non_local_delta =
            snap.non_local_current_usage > rep.baseline_non_local_bytes
                ? (snap.non_local_current_usage - rep.baseline_non_local_bytes)
                : 0ULL;

        const bool in_probe_window = (allocated_mib >= start_probe_mib) || (non_local_delta >= 32ULL * kMiB);
        if (!in_probe_window) {
            continue;
        }

        double bw_gbps = 0.0;
        const bool bw_ok = measure_chunk_bw(
            cuda, fn_bw_cs, grid_x, stream.get(), ev_start.get(), ev_end.get(),
            chunks.back().get(), pass_iters, sink.get(), bw_gbps);

        if (bw_ok && bw_gbps > rep.baseline_bw_gbps) {
            rep.baseline_bw_gbps = bw_gbps;
        }

        const double pct = (rep.baseline_bw_gbps > 0.0)
                               ? (bw_gbps / rep.baseline_bw_gbps) * 100.0
                               : 0.0;
        const double pct_peak = (baseline_bw.theoretical_dram_gbps > 0.0)
                                    ? (bw_gbps / baseline_bw.theoretical_dram_gbps) * 100.0
                                    : 0.0;

        // Trigger immediately on EITHER severe bandwidth drop (< 55% of baseline)
        // OR NON_LOCAL growth >= 32 MiB.
        const bool bw_collapsed = bw_ok && (rep.baseline_bw_gbps > 0.0) && (pct < 55.0);
        const bool non_local_spilled = (non_local_delta >= 32ULL * kMiB);

        CliffStep step;
        step.allocated_mib = allocated_mib;
        step.non_local_mib = snap.non_local_current_usage / kMiB;
        step.bandwidth_gbps = bw_gbps;
        step.pct_of_baseline = pct;
        step.pct_of_peak = pct_peak;
        step.spilled = bw_collapsed || non_local_spilled;
        rep.steps.push_back(step);

        if (step.spilled) {
            rep.cliff_detected = true;
            rep.cliff_process_alloc_mib = allocated_mib;
            rep.cliff_total_used_mib = allocated_mib + external_used_mib;
            rep.pre_cliff_gbps = last_healthy_bw;
            rep.post_cliff_gbps = bw_gbps;
            rep.slowdown_factor = (bw_gbps > 0.1) ? (last_healthy_bw / bw_gbps) : 0.0;
            if (bw_collapsed && non_local_spilled) {
                rep.trigger_reason = "Bandwidth collapsed (<55%) + NON_LOCAL spillover >= 32 MiB";
            } else if (bw_collapsed) {
                rep.trigger_reason = "Bandwidth collapsed below 55% of baseline DRAM speed";
            } else {
                rep.trigger_reason = "DXGI NON_LOCAL usage jumped >= 32 MiB";
            }
            break;
        }

        if (bw_ok) {
            last_healthy_bw = bw_gbps;
        }
    }

    // Also synchronize before RAII destructor frees every chunk cleanly.
    (void)cuda.cuStreamSynchronize(stream.get());
    chunks.clear();
    return rep;
}

} // namespace wddm_probe
