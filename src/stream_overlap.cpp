#include "wddm_probe/probes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace wddm_probe {

namespace {

constexpr std::size_t kTransferBytes = 16ULL * 1024ULL * 1024ULL;
constexpr unsigned int kThreadsPerBlock = 256u;

double median_val(std::vector<double>& v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

bool time_fma(const CudaApi& cuda,
              CUfunction fn,
              unsigned int grid_x,
              CUstream stream,
              CUevent ev_start,
              CUevent ev_end,
              std::uint32_t fma_iters,
              CUdeviceptr sink,
              double& out_ms) {
    void* params[2] = { &fma_iters, &sink };
    if (cuda.cuEventRecord(ev_start, stream) != CUDA_SUCCESS) {
        return false;
    }
    if (cuda.cuLaunchKernel(fn, grid_x, 1, 1, kThreadsPerBlock, 1, 1, 0, stream, params, nullptr) != CUDA_SUCCESS) {
        return false;
    }
    if (cuda.cuEventRecord(ev_end, stream) != CUDA_SUCCESS) {
        return false;
    }
    if (cuda.cuEventSynchronize(ev_end) != CUDA_SUCCESS) {
        return false;
    }
    float ms = 0.0f;
    if (cuda.cuEventElapsedTime(&ms, ev_start, ev_end) != CUDA_SUCCESS) {
        return false;
    }
    out_ms = static_cast<double>(ms);
    return true;
}

bool time_copies(const CudaApi& cuda,
                 CUdeviceptr dst,
                 const void* src,
                 std::uint32_t copy_iters,
                 CUstream stream,
                 CUevent ev_start,
                 CUevent ev_end,
                 double& out_ms) {
    if (cuda.cuEventRecord(ev_start, stream) != CUDA_SUCCESS) {
        return false;
    }
    for (std::uint32_t i = 0; i < copy_iters; ++i) {
        if (cuda.cuMemcpyHtoDAsync_v2(dst, src, kTransferBytes, stream) != CUDA_SUCCESS) {
            return false;
        }
    }
    if (cuda.cuEventRecord(ev_end, stream) != CUDA_SUCCESS) {
        return false;
    }
    if (cuda.cuEventSynchronize(ev_end) != CUDA_SUCCESS) {
        return false;
    }
    float ms = 0.0f;
    if (cuda.cuEventElapsedTime(&ms, ev_start, ev_end) != CUDA_SUCCESS) {
        return false;
    }
    out_ms = static_cast<double>(ms);
    return true;
}

} // namespace

double compute_overlap_ratio(double t_compute_ms, double t_copy_ms, double t_both_ms) noexcept {
    const double min_t = std::min(t_compute_ms, t_copy_ms);
    if (min_t <= 0.0 || t_both_ms <= 0.0) {
        return 0.0;
    }
    const double saved = (t_compute_ms + t_copy_ms) - t_both_ms;
    return std::clamp(saved / min_t, 0.0, 1.0);
}

OverlapClassification classify_overlap(double ratio) noexcept {
    if (ratio >= 0.70) {
        return OverlapClassification::Concurrent;
    }
    if (ratio >= 0.30) {
        return OverlapClassification::Partial;
    }
    return OverlapClassification::Serialized;
}

StreamOverlapReport probe_stream_overlap(const CudaApi& cuda,
                                         CUfunction fn_spin_fma,
                                         std::uint32_t sm_count) {
    StreamOverlapReport rep;
    if (!fn_spin_fma) {
        rep.error = "probe_spin_fma kernel unavailable";
        return rep;
    }

    void* raw_host = nullptr;
    CUdeviceptr raw_dev_a = 0;
    CUdeviceptr raw_dev_b = 0;
    CUdeviceptr raw_sink = 0;
    CUstream raw_sc = nullptr;
    CUstream raw_sm = nullptr;
    CUevent raw_evs = nullptr;
    CUevent raw_evc = nullptr;
    CUevent raw_evm = nullptr;

    if (cuda.cuMemAllocHost_v2(&raw_host, kTransferBytes) != CUDA_SUCCESS) {
        rep.error = "Failed to allocate 16 MiB pinned host buffer";
        return rep;
    }
    UniqueCuHostMem host_buf(&cuda, raw_host);

    if (cuda.cuMemAlloc_v2(&raw_dev_a, kTransferBytes) != CUDA_SUCCESS ||
        cuda.cuMemAlloc_v2(&raw_dev_b, kTransferBytes) != CUDA_SUCCESS ||
        cuda.cuMemAlloc_v2(&raw_sink, 16) != CUDA_SUCCESS) {
        if (raw_dev_a) (void)cuda.cuMemFree_v2(raw_dev_a);
        if (raw_dev_b) (void)cuda.cuMemFree_v2(raw_dev_b);
        if (raw_sink) (void)cuda.cuMemFree_v2(raw_sink);
        rep.error = "Failed to allocate device buffers for stream overlap probe";
        return rep;
    }
    UniqueCuMem dev_a(&cuda, raw_dev_a);
    UniqueCuMem dev_b(&cuda, raw_dev_b);
    UniqueCuMem sink(&cuda, raw_sink);

    if (cuda.cuStreamCreate(&raw_sc, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuda.cuStreamCreate(&raw_sm, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuda.cuEventCreate(&raw_evs, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
        cuda.cuEventCreate(&raw_evc, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
        cuda.cuEventCreate(&raw_evm, CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
        if (raw_sc) (void)cuda.cuStreamDestroy_v2(raw_sc);
        if (raw_sm) (void)cuda.cuStreamDestroy_v2(raw_sm);
        if (raw_evs) (void)cuda.cuEventDestroy_v2(raw_evs);
        if (raw_evc) (void)cuda.cuEventDestroy_v2(raw_evc);
        if (raw_evm) (void)cuda.cuEventDestroy_v2(raw_evm);
        rep.error = "Failed to create CUDA streams/events for overlap probe";
        return rep;
    }
    UniqueCuStream s_compute(&cuda, raw_sc);
    UniqueCuStream s_copy(&cuda, raw_sm);
    UniqueCuEvent ev_start(&cuda, raw_evs);
    UniqueCuEvent ev_end_c(&cuda, raw_evc);
    UniqueCuEvent ev_end_m(&cuda, raw_evm);

    // Initialize pinned buffer deterministically.
    auto* u32 = static_cast<std::uint32_t*>(host_buf.get());
    const std::size_t n_words = kTransferBytes / sizeof(std::uint32_t);
    for (std::size_t i = 0; i < n_words; ++i) {
        u32[i] = static_cast<std::uint32_t>(i * 2654435761u) | 1u;
    }

    const unsigned int grid_x = std::clamp(sm_count * 2u, 16u, 512u);

    // Warm-up both streams briefly.
    double tmp_ms = 0.0;
    if (!time_fma(cuda, fn_spin_fma, grid_x, s_compute.get(), ev_start.get(), ev_end_c.get(), 256u, sink.get(), tmp_ms) ||
        !time_copies(cuda, dev_a.get(), host_buf.get(), 1u, s_copy.get(), ev_start.get(), ev_end_m.get(), tmp_ms)) {
        rep.error = "Warm-up launch failed during stream overlap probe";
        return rep;
    }

    // Calibrate copy_iters so T_copy lands near 14 ms (strictly <= 22 ms).
    const double one_copy_ms = std::max(tmp_ms, 0.2);
    std::uint32_t copy_iters = static_cast<std::uint32_t>(std::clamp(std::round(14.0 / one_copy_ms), 1.0, 64.0));
    while (copy_iters > 1u && static_cast<double>(copy_iters) * one_copy_ms > 22.0) {
        --copy_iters;
    }

    // Calibrate fma_iters via a quick <= 2 ms pilot so T_compute matches T_copy (~14 ms, <= 22 ms).
    double pilot_fma_ms = 0.0;
    std::uint32_t pilot_iters = 4096u;
    if (!time_fma(cuda, fn_spin_fma, grid_x, s_compute.get(), ev_start.get(), ev_end_c.get(), pilot_iters, sink.get(), pilot_fma_ms)) {
        rep.error = "Pilot FMA launch failed";
        return rep;
    }
    if (pilot_fma_ms < 0.25) {
        pilot_iters = 32768u;
        if (!time_fma(cuda, fn_spin_fma, grid_x, s_compute.get(), ev_start.get(), ev_end_c.get(), pilot_iters, sink.get(), pilot_fma_ms)) {
            rep.error = "Secondary pilot FMA launch failed";
            return rep;
        }
    }
    const double target_ms = std::clamp(one_copy_ms * static_cast<double>(copy_iters), 8.0, 18.0);
    std::uint32_t fma_iters = pilot_iters;
    if (pilot_fma_ms > 0.01) {
        const double scaled = (target_ms / pilot_fma_ms) * static_cast<double>(pilot_iters);
        fma_iters = static_cast<std::uint32_t>(std::clamp(std::floor(scaled), 256.0, 50000000.0));
    }

    rep.copy_iters = copy_iters;
    rep.fma_iters = fma_iters;

    std::vector<double> c_samples, m_samples, b_samples;
    for (int trial = 0; trial < 3 && !get_cancel_flag().load(); ++trial) {
        double tc = 0.0;
        double tm = 0.0;
        if (!time_fma(cuda, fn_spin_fma, grid_x, s_compute.get(), ev_start.get(), ev_end_c.get(), fma_iters, sink.get(), tc)) {
            rep.error = "Compute timing failed";
            return rep;
        }
        if (!time_copies(cuda, dev_a.get(), host_buf.get(), copy_iters, s_copy.get(), ev_start.get(), ev_end_m.get(), tm)) {
            rep.error = "Copy timing failed";
            return rep;
        }

        // Concurrent launch: align both streams to the same GPU start event.
        (void)cuda.cuStreamSynchronize(s_compute.get());
        (void)cuda.cuStreamSynchronize(s_copy.get());

        if (cuda.cuEventRecord(ev_start.get(), s_compute.get()) != CUDA_SUCCESS ||
            cuda.cuStreamWaitEvent(s_copy.get(), ev_start.get(), 0u) != CUDA_SUCCESS) {
            rep.error = "Stream event synchronization setup failed";
            return rep;
        }

        void* params[2] = { &fma_iters, &sink };
        if (cuda.cuLaunchKernel(fn_spin_fma, grid_x, 1, 1, kThreadsPerBlock, 1, 1, 0, s_compute.get(), params, nullptr) != CUDA_SUCCESS) {
            rep.error = "Concurrent compute launch failed";
            return rep;
        }
        for (std::uint32_t i = 0; i < copy_iters; ++i) {
            const CUdeviceptr target = (i % 2 == 0) ? dev_a.get() : dev_b.get();
            if (cuda.cuMemcpyHtoDAsync_v2(target, host_buf.get(), kTransferBytes, s_copy.get()) != CUDA_SUCCESS) {
                rep.error = "Concurrent async copy failed";
                return rep;
            }
        }
        if (cuda.cuEventRecord(ev_end_c.get(), s_compute.get()) != CUDA_SUCCESS ||
            cuda.cuEventRecord(ev_end_m.get(), s_copy.get()) != CUDA_SUCCESS ||
            cuda.cuStreamSynchronize(s_compute.get()) != CUDA_SUCCESS ||
            cuda.cuStreamSynchronize(s_copy.get()) != CUDA_SUCCESS) {
            rep.error = "Concurrent stream completion failed";
            return rep;
        }

        float ms_c = 0.0f;
        float ms_m = 0.0f;
        if (cuda.cuEventElapsedTime(&ms_c, ev_start.get(), ev_end_c.get()) != CUDA_SUCCESS ||
            cuda.cuEventElapsedTime(&ms_m, ev_start.get(), ev_end_m.get()) != CUDA_SUCCESS) {
            rep.error = "Failed to read concurrent elapsed time";
            return rep;
        }
        const double tb = static_cast<double>(std::max(ms_c, ms_m));
        c_samples.push_back(tc);
        m_samples.push_back(tm);
        b_samples.push_back(tb);
    }

    if (c_samples.empty()) {
        rep.error = "Overlap probe interrupted";
        return rep;
    }

    rep.t_compute_ms = median_val(c_samples);
    rep.t_copy_ms = median_val(m_samples);
    rep.t_both_ms = median_val(b_samples);
    rep.overlap_ratio = compute_overlap_ratio(rep.t_compute_ms, rep.t_copy_ms, rep.t_both_ms);
    rep.classification = classify_overlap(rep.overlap_ratio);
    rep.executed = true;
    return rep;
}

} // namespace wddm_probe
