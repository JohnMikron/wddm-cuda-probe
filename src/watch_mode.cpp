#include "wddm_probe/probes.hpp"

#include "wddm_probe/json_writer.hpp"
#include "wddm_probe/pdh_gpu_procs.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>

namespace wddm_probe {

namespace {

constexpr double kMiB = 1024.0 * 1024.0;

std::string to_compact_json_line(const std::string& pretty) {
    // Convert pretty-printed JSON into a single NDJSON line without touching spaces inside strings.
    std::string out;
    out.reserve(pretty.size());
    bool in_string = false;
    bool escape = false;
    for (char c : pretty) {
        if (in_string) {
            out.push_back(c);
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
        } else {
            if (c == '"') {
                in_string = true;
                out.push_back(c);
            } else if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
                continue;
            } else {
                out.push_back(c);
            }
        }
    }
    return out;
}

} // namespace

int run_watch_mode(const CliOptions& opts,
                   const std::vector<DxgiAdapterInfo>& dxgi_adapters,
                   const CudaApi& cuda,
                   const NvmlApi& nvml,
                   bool use_color) {
    const DxgiAdapterInfo* target = nullptr;
    for (const auto& a : dxgi_adapters) {
        if (opts.device_index.has_value()) {
            if (a.dxgi_index == *opts.device_index) {
                target = &a;
                break;
            }
        } else {
            target = &a;
            break;
        }
    }
    if (!target) {
        if (!opts.json) {
            std::cerr << "No compatible DXGI adapter found for --watch.\n";
        }
        return 2;
    }

    // Resolve matching NVML handle via exact 8-byte LUID -> CUDA PCI bus ID -> NVML handle.
    nvmlDevice_t nvml_dev = nullptr;
    if (cuda.loaded() && nvml.loaded() && cuda.cuDeviceGetCount && cuda.cuDeviceGet &&
        cuda.cuDeviceGetLuid && cuda.cuDeviceGetPCIBusId) {
        int dev_count = 0;
        if (cuda.cuDeviceGetCount(&dev_count) == CUDA_SUCCESS) {
            for (int i = 0; i < dev_count; ++i) {
                CUdevice dev = 0;
                char luid[8]{};
                unsigned int mask = 0;
                if (cuda.cuDeviceGet(&dev, i) == CUDA_SUCCESS &&
                    cuda.cuDeviceGetLuid(luid, &mask, dev) == CUDA_SUCCESS &&
                    luids_equal(target->luid, luid)) {
                    char bus[64]{};
                    if (cuda.cuDeviceGetPCIBusId(bus, sizeof(bus), dev) == CUDA_SUCCESS) {
                        nvml_dev = nvml.find_device_by_pci_bus_id(bus);
                    }
                    break;
                }
            }
        }
    }

    const char* c_bold = use_color ? "\x1b[1m" : "";
    const char* c_cyan = use_color ? "\x1b[36m" : "";
    const char* c_red = use_color ? "\x1b[31m" : "";
    const char* c_green = use_color ? "\x1b[32m" : "";
    const char* c_reset = use_color ? "\x1b[0m" : "";

    if (!opts.json) {
        std::cout << c_bold << c_cyan << "wddm-cuda-probe --watch" << c_reset
                  << " | Adapter [DXGI #" << target->dxgi_index << "]: " << target->name
                  << " | interval=" << opts.watch_interval_ms << " ms (Ctrl+C to stop)\n";
        std::cout << "  t(s)   Budget(MiB)  DedUsed(MiB)  SafeFree(MiB)  Shared(MiB)  GPU%  Temp  PSt  Status     Top Consumer\n";
        std::cout << std::string(110, '-') << "\n";
    }

    // Persistent PDH query session opened once for sub-3 ms per-tick overhead.
    PdhGpuQuerySession pdh_session;
    constexpr std::uint64_t kDwmMargin = 256ULL * 1024ULL * 1024ULL;

    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t sample = 0;
    bool any_spillover = false;

    while (!get_cancel_flag().load()) {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(now - t0).count();

        const DxgiMemorySnapshot dxgi_mem = query_dxgi_memory(target->adapter3.Get());
        const PdhGpuProcessSnapshot pdh = pdh_session.collect(target->luid, opts.redact_procs);

        VramBudgetReport nvml_mem{};
        GpuLiveTelemetry telem{};
        if (nvml.loaded() && nvml_dev) {
            (void)nvml.query_memory(nvml_dev, nvml_mem);
            telem = nvml.query_telemetry(nvml_dev);
        }

        const std::uint64_t budget_bytes = dxgi_mem.local_budget;
        const std::uint64_t ded_used_bytes =
            nvml_mem.nvml_mem_info_ok ? nvml_mem.nvml_used_bytes : pdh.total_dedicated_bytes;
        const std::uint64_t shared_bytes =
            pdh.available ? pdh.total_shared_bytes : dxgi_mem.non_local_current_usage;
        const std::uint64_t budget_minus_margin =
            budget_bytes > kDwmMargin ? (budget_bytes - kDwmMargin) : 0ULL;
        const std::uint64_t safe_free_bytes =
            budget_minus_margin > ded_used_bytes ? (budget_minus_margin - ded_used_bytes) : 0ULL;

        // Spillover risk alert: dedicated VRAM usage >= 97% of DXGI Local Budget OR
        // process shared system RAM usage >= 512 MiB.
        const bool over_budget = (budget_bytes > 0) && (ded_used_bytes * 100ULL >= budget_bytes * 97ULL);
        const bool high_shared = (shared_bytes >= 512ULL * 1024ULL * 1024ULL);
        const bool spillover_warn = over_budget || high_shared;
        if (spillover_warn) {
            any_spillover = true;
        }

        std::string top_name = "-";
        std::uint64_t top_mib = 0;
        if (!pdh.processes.empty()) {
            top_name = pdh.processes.front().name;
            top_mib = pdh.processes.front().used_bytes.value_or(0) / (1024ULL * 1024ULL);
        }

        if (opts.json) {
            JsonWriter j;
            j.begin_object();
            j.kv_string("schema_version", "1.0");
            j.kv_string("mode", "watch");
            j.kv_uint("sample", sample);
            j.kv_double("elapsed_s", elapsed_s, 2);
            j.kv_int("dxgi_index", target->dxgi_index);
            j.kv_string("adapter", target->name);
            j.kv_uint("dxgi_local_budget_bytes", budget_bytes);
            j.kv_uint("dedicated_used_bytes", ded_used_bytes);
            j.kv_uint("safe_free_bytes", safe_free_bytes);
            j.kv_uint("shared_used_bytes", shared_bytes);
            if (telem.gpu_util_pct.has_value()) j.kv_uint("gpu_util_pct", *telem.gpu_util_pct);
            else j.kv_null("gpu_util_pct");
            if (telem.temperature_c.has_value()) j.kv_uint("temperature_c", *telem.temperature_c);
            else j.kv_null("temperature_c");
            if (telem.pstate.has_value()) j.kv_uint("pstate", *telem.pstate);
            else j.kv_null("pstate");
            j.kv_bool("spillover_warning", spillover_warn);
            j.kv_string("top_process_name", top_name);
            j.kv_uint("top_process_mib", top_mib);
            j.end_object();
            std::cout << to_compact_json_line(j.str()) << "\n" << std::flush;
        } else {
            char gpu_buf[16] = "  -";
            char tmp_buf[16] = "   -";
            char pst_buf[16] = "  -";
            if (telem.gpu_util_pct.has_value()) {
                std::snprintf(gpu_buf, sizeof(gpu_buf), "%3u%%", *telem.gpu_util_pct);
            }
            if (telem.temperature_c.has_value()) {
                std::snprintf(tmp_buf, sizeof(tmp_buf), "%3uC", *telem.temperature_c);
            }
            if (telem.pstate.has_value()) {
                std::snprintf(pst_buf, sizeof(pst_buf), " P%-2u", *telem.pstate);
            }

            char line[256]{};
            std::snprintf(line, sizeof(line),
                          "%6.1f  %11.0f  %12.0f  %13.0f  %11.0f  %4s  %4s  %3s  ",
                          elapsed_s,
                          static_cast<double>(budget_bytes) / kMiB,
                          static_cast<double>(ded_used_bytes) / kMiB,
                          static_cast<double>(safe_free_bytes) / kMiB,
                          static_cast<double>(shared_bytes) / kMiB,
                          gpu_buf, tmp_buf, pst_buf);

            std::cout << line
                      << (spillover_warn ? c_red : c_green)
                      << (spillover_warn ? "SPILLOVER!" : "OK        ")
                      << c_reset << " " << top_name;
            if (top_mib > 0) {
                std::cout << " (" << top_mib << " MiB)";
            }
            std::cout << "\n" << std::flush;
        }

        ++sample;
        if (opts.watch_count.has_value() && sample >= *opts.watch_count) {
            break;
        }

        // Sleep in small slices so Ctrl+C exits responsively.
        std::uint32_t remaining = opts.watch_interval_ms;
        while (remaining > 0 && !get_cancel_flag().load()) {
            const std::uint32_t step = std::min<std::uint32_t>(remaining, 50u);
            std::this_thread::sleep_for(std::chrono::milliseconds(step));
            remaining -= step;
        }
    }

    return (opts.check_mode && any_spillover) ? 3 : 0;
}

} // namespace wddm_probe
