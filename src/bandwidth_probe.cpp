#include "wddm_probe/probes.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace wddm_probe {

namespace {

constexpr std::uint64_t kKiB = 1024ULL;
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr unsigned int kThreadsPerBlock = 256u;

void fill_pattern(std::uint32_t* dst, std::size_t count) {
    std::uint32_t x = 0x9e3779b9u;
    for (std::size_t i = 0; i < count; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        dst[i] = x | 1u;
    }
}

double median_of(std::vector<double>& vals) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    if (n % 2 == 1) {
        return vals[n / 2];
    }
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

bool time_kernel_ms(const CudaApi& cuda,
                    CUfunction fn,
                    unsigned int grid_x,
                    CUstream stream,
                    CUevent ev_start,
                    CUevent ev_end,
                    CUdeviceptr src,
                    std::uint64_t num_vec4,
                    std::uint32_t iters,
                    CUdeviceptr sink,
                    double& out_ms) {
    void* params[4] = { &src, &num_vec4, &iters, &sink };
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

bool run_calibrated_bw_probe(const CudaApi& cuda,
                             CUfunction fn,
                             unsigned int grid_x,
                             CUstream stream,
                             CUevent ev_start,
                             CUevent ev_end,
                             CUdeviceptr src,
                             std::uint64_t bytes,
                             CUdeviceptr sink,
                             double target_ms,
                             double max_ms,
                             double& out_gbps,
                             double& out_launch_ms) {
    const std::uint64_t num_vec4 = bytes / 16ULL;
    if (num_vec4 == 0) {
        return false;
    }

    // Warm-up pass (also warms L2 lines for the .ca probe).
    double warmup_ms = 0.0;
    if (!time_kernel_ms(cuda, fn, grid_x, stream, ev_start, ev_end, src, num_vec4, 1u, sink, warmup_ms)) {
        return false;
    }

    // Pilot calibration after warm-up so cold launch latency never fools the L2 pilot.
    double pilot_total_ms = 0.0;
    std::uint32_t probe_iters = 1u;
    if (!time_kernel_ms(cuda, fn, grid_x, stream, ev_start, ev_end, src, num_vec4, probe_iters, sink, pilot_total_ms)) {
        return false;
    }
    while (pilot_total_ms < 0.8 && probe_iters < 65536u) {
        if (get_cancel_flag().load()) {
            return false;
        }
        probe_iters *= 8u;
        if (!time_kernel_ms(cuda, fn, grid_x, stream, ev_start, ev_end, src, num_vec4, probe_iters, sink, pilot_total_ms)) {
            return false;
        }
    }
    const double pilot_per_iter_ms = pilot_total_ms / static_cast<double>(probe_iters);

    std::uint32_t iters = probe_iters;
    if (pilot_per_iter_ms > 0.00001) {
        const double desired = target_ms / pilot_per_iter_ms;
        iters = static_cast<std::uint32_t>(std::clamp(std::floor(desired), 1.0, 200000.0));
        while (iters > 1u && static_cast<double>(iters) * pilot_per_iter_ms > max_ms) {
            iters /= 2u;
        }
    }

    std::vector<double> samples_ms;
    samples_ms.reserve(3);
    for (int i = 0; i < 3; ++i) {
        if (get_cancel_flag().load()) {
            return false;
        }
        double elapsed_ms = 0.0;
        if (!time_kernel_ms(cuda, fn, grid_x, stream, ev_start, ev_end, src, num_vec4, iters, sink, elapsed_ms)) {
            return false;
        }
        samples_ms.push_back(elapsed_ms);
        (void)cuda.cuStreamSynchronize(stream);
    }

    out_launch_ms = median_of(samples_ms);
    const double total_bytes = static_cast<double>(num_vec4) * 16.0 * static_cast<double>(iters);
    out_gbps = (out_launch_ms > 0.0) ? (total_bytes / (out_launch_ms * 1e6)) : 0.0;
    return out_launch_ms > 0.0;
}

bool measure_host_dram_mt(double& out_gbps, std::uint32_t& out_threads) {
    // Baseline x64 (ZERO AVX2) multi-threaded 64 MiB host DRAM read probe (< 8 ms total).
    constexpr std::size_t kBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kWords = kBytes / sizeof(std::uint64_t);
    const std::uint32_t hw = std::thread::hardware_concurrency();
    const std::uint32_t n_threads = std::clamp(hw > 0u ? hw : 4u, 1u, 16u);
    out_threads = n_threads;

    std::vector<std::uint64_t> buf(kWords);
    // Touch pages across threads so OS commits physical RAM cleanly.
    const std::size_t chunk = (kWords + n_threads - 1u) / n_threads;
    {
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (std::uint32_t t = 0; t < n_threads; ++t) {
            const std::size_t beg = t * chunk;
            const std::size_t end = std::min(kWords, beg + chunk);
            workers.emplace_back([&, beg, end]() {
                for (std::size_t i = beg; i < end; i += 64u) {
                    buf[i] = static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL + 1ULL;
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    std::atomic<std::uint64_t> sink{0};
    auto run_pass = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (std::uint32_t t = 0; t < n_threads; ++t) {
            const std::size_t beg = t * chunk;
            const std::size_t end = std::min(kWords, beg + chunk);
            workers.emplace_back([&, beg, end]() {
                std::uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                const std::uint64_t* p = buf.data();
                std::size_t i = beg;
                for (; i + 4u <= end; i += 4u) {
                    a0 += p[i];
                    a1 ^= p[i + 1u];
                    a2 += p[i + 2u];
                    a3 ^= p[i + 3u];
                }
                for (; i < end; ++i) {
                    a0 += p[i];
                }
                sink.fetch_xor(a0 ^ a1 ^ a2 ^ a3, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) w.join();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    (void)run_pass(); // warm-up
    std::vector<double> samples_ms;
    samples_ms.reserve(3);
    for (int i = 0; i < 3 && !get_cancel_flag().load(); ++i) {
        samples_ms.push_back(run_pass());
    }
    if (samples_ms.empty()) return false;
    const double med_ms = median_of(samples_ms);
    if (med_ms <= 0.0) return false;
    out_gbps = static_cast<double>(kBytes) / (med_ms * 1e6);
    return out_gbps > 0.0;
}

} // namespace

double compute_theoretical_dram_gbps(std::uint32_t mem_clock_khz, std::uint32_t bus_width_bits) noexcept {
    if (mem_clock_khz == 0 || bus_width_bits == 0) {
        return 0.0;
    }
    // DDR effective rate = 2 * mem_clock_hz * (bus_width_bits / 8) / 1e9
    const double mem_hz = static_cast<double>(mem_clock_khz) * 1000.0;
    const double bus_bytes = static_cast<double>(bus_width_bits) / 8.0;
    return (2.0 * mem_hz * bus_bytes) / 1e9;
}

double compute_bandwidth_gbps(std::uint64_t bytes, double elapsed_ms) noexcept {
    if (bytes == 0 || elapsed_ms <= 0.0) {
        return 0.0;
    }
    return static_cast<double>(bytes) / (elapsed_ms * 1e6);
}

BandwidthReport probe_bandwidth(const CudaApi& cuda,
                                CUdevice dev,
                                CUfunction fn_bw_cs,
                                CUfunction fn_bw_cg) {
    BandwidthReport rep;

    int l2_bytes = 0;
    int mem_clk_khz = 0;
    int core_clk_khz = 0;
    int bus_bits = 0;
    int sm_count = 0;
    int async_engines = 0;

    (void)cuda.cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
    (void)cuda.cuDeviceGetAttribute(&mem_clk_khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
    (void)cuda.cuDeviceGetAttribute(&core_clk_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
    (void)cuda.cuDeviceGetAttribute(&bus_bits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
    (void)cuda.cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    (void)cuda.cuDeviceGetAttribute(&async_engines, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, dev);

    rep.l2_cache_bytes = l2_bytes > 0 ? static_cast<std::uint64_t>(l2_bytes) : 0ULL;
    rep.memory_clock_khz = mem_clk_khz > 0 ? static_cast<std::uint32_t>(mem_clk_khz) : 0u;
    rep.core_clock_khz = core_clk_khz > 0 ? static_cast<std::uint32_t>(core_clk_khz) : 0u;
    rep.bus_width_bits = bus_bits > 0 ? static_cast<std::uint32_t>(bus_bits) : 0u;
    rep.sm_count = sm_count > 0 ? static_cast<std::uint32_t>(sm_count) : 1u;
    rep.async_engine_count = async_engines > 0 ? static_cast<std::uint32_t>(async_engines) : 0u;
    rep.theoretical_dram_gbps = compute_theoretical_dram_gbps(rep.memory_clock_khz, rep.bus_width_bits);

    CUstream raw_stream = nullptr;
    CUevent raw_ev_s = nullptr;
    CUevent raw_ev_e = nullptr;
    if (cuda.cuStreamCreate(&raw_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuda.cuEventCreate(&raw_ev_s, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
        cuda.cuEventCreate(&raw_ev_e, CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
        rep.error = "Failed to create CUDA stream/events for bandwidth probe";
        if (raw_ev_s) (void)cuda.cuEventDestroy_v2(raw_ev_s);
        if (raw_ev_e) (void)cuda.cuEventDestroy_v2(raw_ev_e);
        if (raw_stream) (void)cuda.cuStreamDestroy_v2(raw_stream);
        return rep;
    }
    UniqueCuStream stream(&cuda, raw_stream);
    UniqueCuEvent ev_start(&cuda, raw_ev_s);
    UniqueCuEvent ev_end(&cuda, raw_ev_e);

    // 4A: Pinned PCIe HtoD / DtoH (32 MiB)
    constexpr std::uint64_t kPcieBytes = 32ULL * kMiB;
    rep.pcie_buffer_mib = 32u;
    {
        void* raw_host = nullptr;
        CUdeviceptr raw_dev = 0;
        if (cuda.cuMemAllocHost_v2(&raw_host, static_cast<std::size_t>(kPcieBytes)) == CUDA_SUCCESS &&
            cuda.cuMemAlloc_v2(&raw_dev, static_cast<std::size_t>(kPcieBytes)) == CUDA_SUCCESS) {
            UniqueCuHostMem host_buf(&cuda, raw_host);
            UniqueCuMem dev_buf(&cuda, raw_dev);

            fill_pattern(static_cast<std::uint32_t*>(host_buf.get()), static_cast<std::size_t>(kPcieBytes / 4));

            // Warm-up
            (void)cuda.cuMemcpyHtoDAsync_v2(dev_buf.get(), host_buf.get(), static_cast<std::size_t>(kPcieBytes), stream.get());
            (void)cuda.cuMemcpyDtoHAsync_v2(host_buf.get(), dev_buf.get(), static_cast<std::size_t>(kPcieBytes), stream.get());
            (void)cuda.cuStreamSynchronize(stream.get());

            std::vector<double> htod_ms;
            std::vector<double> dtoh_ms;
            for (int i = 0; i < 3 && !get_cancel_flag().load(); ++i) {
                float ms = 0.0f;
                if (cuda.cuEventRecord(ev_start.get(), stream.get()) == CUDA_SUCCESS &&
                    cuda.cuMemcpyHtoDAsync_v2(dev_buf.get(), host_buf.get(), static_cast<std::size_t>(kPcieBytes), stream.get()) == CUDA_SUCCESS &&
                    cuda.cuEventRecord(ev_end.get(), stream.get()) == CUDA_SUCCESS &&
                    cuda.cuEventSynchronize(ev_end.get()) == CUDA_SUCCESS &&
                    cuda.cuEventElapsedTime(&ms, ev_start.get(), ev_end.get()) == CUDA_SUCCESS) {
                    htod_ms.push_back(static_cast<double>(ms));
                }
                ms = 0.0f;
                if (cuda.cuEventRecord(ev_start.get(), stream.get()) == CUDA_SUCCESS &&
                    cuda.cuMemcpyDtoHAsync_v2(host_buf.get(), dev_buf.get(), static_cast<std::size_t>(kPcieBytes), stream.get()) == CUDA_SUCCESS &&
                    cuda.cuEventRecord(ev_end.get(), stream.get()) == CUDA_SUCCESS &&
                    cuda.cuEventSynchronize(ev_end.get()) == CUDA_SUCCESS &&
                    cuda.cuEventElapsedTime(&ms, ev_start.get(), ev_end.get()) == CUDA_SUCCESS) {
                    dtoh_ms.push_back(static_cast<double>(ms));
                }
            }

            if (!htod_ms.empty() && !dtoh_ms.empty()) {
                const double med_htod = median_of(htod_ms);
                const double med_dtoh = median_of(dtoh_ms);
                rep.pcie_htod_gbps = compute_bandwidth_gbps(kPcieBytes, med_htod);
                rep.pcie_dtoh_gbps = compute_bandwidth_gbps(kPcieBytes, med_dtoh);
                rep.pcie_ok = true;
            }

            // 4A.2: Pageable Host RAM HtoD (16 MiB normal heap buffer)
            constexpr std::uint64_t kPageableBytes = 16ULL * kMiB;
            if (!get_cancel_flag().load()) {
                std::vector<std::uint32_t> pageable_buf(static_cast<std::size_t>(kPageableBytes / 4));
                fill_pattern(pageable_buf.data(), pageable_buf.size());
                (void)cuda.cuMemcpyHtoD_v2(dev_buf.get(), pageable_buf.data(), static_cast<std::size_t>(kPageableBytes));
                std::vector<double> pg_ms;
                for (int i = 0; i < 3 && !get_cancel_flag().load(); ++i) {
                    float ms = 0.0f;
                    if (cuda.cuEventRecord(ev_start.get(), stream.get()) == CUDA_SUCCESS &&
                        cuda.cuMemcpyHtoDAsync_v2(dev_buf.get(), pageable_buf.data(), static_cast<std::size_t>(kPageableBytes), stream.get()) == CUDA_SUCCESS &&
                        cuda.cuEventRecord(ev_end.get(), stream.get()) == CUDA_SUCCESS &&
                        cuda.cuEventSynchronize(ev_end.get()) == CUDA_SUCCESS &&
                        cuda.cuEventElapsedTime(&ms, ev_start.get(), ev_end.get()) == CUDA_SUCCESS) {
                        pg_ms.push_back(static_cast<double>(ms));
                    }
                }
                if (!pg_ms.empty()) {
                    rep.pageable_htod_gbps = compute_bandwidth_gbps(kPageableBytes, median_of(pg_ms));
                    rep.pageable_ok = true;
                }
            }

            // 4A.3: Full-Duplex Bidirectional Pinned PCIe (16 MiB HtoD + 16 MiB DtoH simultaneously on 2 streams)
            constexpr std::uint64_t kBidirBytes = 16ULL * kMiB;
            if (!get_cancel_flag().load()) {
                CUstream raw_s2 = nullptr;
                CUevent raw_e2 = nullptr;
                if (cuda.cuStreamCreate(&raw_s2, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
                    cuda.cuEventCreate(&raw_e2, CU_EVENT_DEFAULT) == CUDA_SUCCESS) {
                    UniqueCuStream stream_b(&cuda, raw_s2);
                    UniqueCuEvent ev_end_b(&cuda, raw_e2);
                    auto* host_a = static_cast<std::uint8_t*>(host_buf.get());
                    auto* host_b = host_a + kBidirBytes;
                    const CUdeviceptr dev_a = dev_buf.get();
                    const CUdeviceptr dev_b = dev_buf.get() + kBidirBytes;

                    std::vector<double> bidir_ms;
                    for (int i = 0; i < 3 && !get_cancel_flag().load(); ++i) {
                        (void)cuda.cuStreamSynchronize(stream.get());
                        (void)cuda.cuStreamSynchronize(stream_b.get());
                        float ms_a = 0.0f;
                        float ms_b = 0.0f;
                        if (cuda.cuEventRecord(ev_start.get(), stream.get()) == CUDA_SUCCESS &&
                            cuda.cuStreamWaitEvent(stream_b.get(), ev_start.get(), 0u) == CUDA_SUCCESS &&
                            cuda.cuMemcpyHtoDAsync_v2(dev_a, host_a, static_cast<std::size_t>(kBidirBytes), stream.get()) == CUDA_SUCCESS &&
                            cuda.cuMemcpyDtoHAsync_v2(host_b, dev_b, static_cast<std::size_t>(kBidirBytes), stream_b.get()) == CUDA_SUCCESS &&
                            cuda.cuEventRecord(ev_end.get(), stream.get()) == CUDA_SUCCESS &&
                            cuda.cuEventRecord(ev_end_b.get(), stream_b.get()) == CUDA_SUCCESS &&
                            cuda.cuStreamSynchronize(stream.get()) == CUDA_SUCCESS &&
                            cuda.cuStreamSynchronize(stream_b.get()) == CUDA_SUCCESS &&
                            cuda.cuEventElapsedTime(&ms_a, ev_start.get(), ev_end.get()) == CUDA_SUCCESS &&
                            cuda.cuEventElapsedTime(&ms_b, ev_start.get(), ev_end_b.get()) == CUDA_SUCCESS) {
                            bidir_ms.push_back(static_cast<double>(std::max(ms_a, ms_b)));
                        }
                    }
                    if (!bidir_ms.empty()) {
                        rep.pcie_bidir_gbps = compute_bandwidth_gbps(kBidirBytes * 2ULL, median_of(bidir_ms));
                        rep.pcie_bidir_ok = true;
                    }
                } else {
                    if (raw_s2) (void)cuda.cuStreamDestroy_v2(raw_s2);
                    if (raw_e2) (void)cuda.cuEventDestroy_v2(raw_e2);
                }
            }
        } else {
            if (raw_host) (void)cuda.cuMemFreeHost(raw_host);
            if (raw_dev) (void)cuda.cuMemFree_v2(raw_dev);
        }
    }

    // Shared dummy sink buffer (4 bytes)
    CUdeviceptr raw_sink = 0;
    if (cuda.cuMemAlloc_v2(&raw_sink, 16) != CUDA_SUCCESS) {
        rep.error = "Failed to allocate kernel sink buffer";
        return rep;
    }
    UniqueCuMem sink_buf(&cuda, raw_sink);

    // Compute saturation grid: enough CTAs to keep memory controllers fully busy on any GPU.
    const unsigned int grid_x = std::clamp(rep.sm_count * 8u, 32u, 2048u);

    // 4B: L2-resident read using .cg (Cache Global, bypasses L1): clamp(L2 * 3/4, 512 KiB, 32 MiB)
    const std::uint64_t l2_target = rep.l2_cache_bytes > 0
                                        ? std::clamp((rep.l2_cache_bytes * 3ULL) / 4ULL, 512ULL * kKiB, 32ULL * kMiB)
                                        : 512ULL * kKiB;
    // Align to 16-byte vector boundary.
    const std::uint64_t l2_bytes_alloc = (l2_target / 16ULL) * 16ULL;
    rep.l2_buffer_kib = static_cast<std::uint32_t>(l2_bytes_alloc / kKiB);
    if (fn_bw_cg && !get_cancel_flag().load()) {
        CUdeviceptr raw_l2 = 0;
        if (cuda.cuMemAlloc_v2(&raw_l2, static_cast<std::size_t>(l2_bytes_alloc)) == CUDA_SUCCESS) {
            UniqueCuMem l2_buf(&cuda, raw_l2);
            std::vector<std::uint32_t> init_data(static_cast<std::size_t>(l2_bytes_alloc / 4ULL));
            fill_pattern(init_data.data(), init_data.size());
            (void)cuda.cuMemcpyHtoD_v2(l2_buf.get(), init_data.data(), static_cast<std::size_t>(l2_bytes_alloc));

            rep.l2_ok = run_calibrated_bw_probe(
                cuda, fn_bw_cg, grid_x, stream.get(), ev_start.get(), ev_end.get(),
                l2_buf.get(), l2_bytes_alloc, sink_buf.get(), 10.0, 20.0,
                rep.l2_read_gbps, rep.l2_launch_ms);
        }
    }

    // 4C: Cold-DRAM roofline read (clamp(16 * L2, 64 MiB, 128 MiB))
    const std::uint64_t dram_target = rep.l2_cache_bytes > 0
                                          ? std::clamp(rep.l2_cache_bytes * 16ULL, 64ULL * kMiB, 128ULL * kMiB)
                                          : 64ULL * kMiB;
    const std::uint64_t dram_bytes_alloc = (dram_target / (16ULL * kMiB)) * (16ULL * kMiB);
    rep.dram_buffer_mib = static_cast<std::uint32_t>(dram_bytes_alloc / kMiB);
    if (fn_bw_cs && !get_cancel_flag().load()) {
        CUdeviceptr raw_dram = 0;
        if (cuda.cuMemAlloc_v2(&raw_dram, static_cast<std::size_t>(dram_bytes_alloc)) == CUDA_SUCCESS) {
            UniqueCuMem dram_buf(&cuda, raw_dram);
            // Populate in 16 MiB chunks so pages are physically backed without extra host bloat.
            constexpr std::size_t kInitChunk = 16ULL * 1024ULL * 1024ULL;
            std::vector<std::uint32_t> init_chunk(kInitChunk / 4);
            fill_pattern(init_chunk.data(), init_chunk.size());
            for (std::uint64_t off = 0; off < dram_bytes_alloc; off += kInitChunk) {
                (void)cuda.cuMemcpyHtoD_v2(dram_buf.get() + off, init_chunk.data(), kInitChunk);
            }

            rep.dram_ok = run_calibrated_bw_probe(
                cuda, fn_bw_cs, grid_x, stream.get(), ev_start.get(), ev_end.get(),
                dram_buf.get(), dram_bytes_alloc, sink_buf.get(), 14.0, 25.0,
                rep.dram_read_gbps, rep.dram_launch_ms);
            if (rep.dram_ok && rep.theoretical_dram_gbps > 0.0) {
                rep.dram_pct_of_peak = (rep.dram_read_gbps / rep.theoretical_dram_gbps) * 100.0;
            }
        }
    }

    // 4D: Multi-Threaded Host System RAM Bandwidth (64 MiB, baseline x64 / zero AVX2)
    if (!get_cancel_flag().load()) {
        rep.host_dram_ok = measure_host_dram_mt(rep.host_dram_read_gbps, rep.host_dram_threads);
    }

    rep.executed = rep.pcie_ok || rep.l2_ok || rep.dram_ok || rep.host_dram_ok;
    return rep;
}

} // namespace wddm_probe
