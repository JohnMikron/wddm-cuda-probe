#include "wddm_probe/cuda_dyn.hpp"
#include "wddm_probe/dxgi_probe.hpp"
#include "wddm_probe/gguf_planner.hpp"
#include "wddm_probe/nvml_dyn.hpp"
#include "wddm_probe/probes.hpp"
#include "wddm_probe/ptx_kernels.hpp"
#include "wddm_probe/types.hpp"

#include <windows.h>
#include <shellapi.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#ifndef WDDM_PROBE_VERSION_STRING
#define WDDM_PROBE_VERSION_STRING "1.0.0"
#endif

namespace {

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
            wddm_probe::get_cancel_flag().store(true);
            return TRUE;
        default:
            return FALSE;
    }
}

bool should_use_color(const wddm_probe::CliOptions& opts) {
    if (opts.no_color || opts.json) {
        return false;
    }
    char* no_color_env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&no_color_env, &len, "NO_COLOR") == 0 && no_color_env != nullptr) {
        const bool non_empty = (no_color_env[0] != '\0');
        std::free(no_color_env);
        if (non_empty) {
            return false;
        }
    }
    HANDLE h_out = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h_out == nullptr || h_out == INVALID_HANDLE_VALUE) {
        return false;
    }
    if (GetFileType(h_out) != FILE_TYPE_CHAR) {
        return false;
    }
    DWORD mode = 0;
    if (!GetConsoleMode(h_out, &mode)) {
        return false;
    }
    if ((mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) == 0) {
        (void)SetConsoleMode(h_out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
    return true;
}

std::string wide_arg_to_utf8(const wchar_t* ws) {
    if (!ws || ws[0] == L'\0') return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<std::size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), needed - 1, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_wide_path(const std::string& s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

struct ScopedArgvW {
    LPWSTR* argv = nullptr;
    int argc = 0;
    ScopedArgvW() {
        argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    }
    ~ScopedArgvW() {
        if (argv) LocalFree(argv);
    }
};

void print_help() {
    std::cout
        << "wddm-cuda-probe v" << WDDM_PROBE_VERSION_STRING << "\n"
        << "Windows 10/11 WDDM, DXGI & Dynamic CUDA Driver API diagnostic CLI for local LLM engines.\n\n"
        << "Usage:\n"
        << "  wddm-cuda-probe.exe [options]\n\n"
        << "Options:\n"
        << "  --json                  Emit deterministic schema v1.0 JSON (or NDJSON with --watch)\n"
        << "  --device <N>            Probe only hardware DXGI/output index N\n"
        << "  --probe-cliff           Run opt-in empirical WDDM shared-VRAM spillover cliff detector\n"
        << "  --gguf <file|dir>       Run zero-spill GGUF planner on a model file, split shard, or directory\n"
        << "  --ctx <N>               Target context length for --gguf (default 8192, range 128..2097152)\n"
        << "  --kv <f16|q8_0|q4_0>    Target KV cache type for --gguf (default f16)\n"
        << "  --parallel <N>          Parallel sequence slots for --gguf (default 1, range 1..256)\n"
        << "  --watch [ms]            Live lightweight WDDM spillover monitor (default 1000 ms, 0 GPU kernels)\n"
        << "  --count <N>             Stop --watch after N samples\n"
        << "  --redact-procs          Anonymize third-party GPU process names (keeps dwm.exe/System)\n"
        << "  --include-software      Include software DXGI adapters (e.g. Basic Render Driver)\n"
        << "  --check                 Return exit code 3 if any warning (not just critical) is raised\n"
        << "  --no-color              Disable ANSI terminal colors\n"
        << "  --version               Print version and exit\n"
        << "  --help, -h              Print this help and exit\n\n"
        << "Exit codes:\n"
        << "  0  Healthy (no critical spillover; no warnings in --check mode)\n"
        << "  1  Invalid CLI argument or runtime error\n"
        << "  2  No compatible hardware DXGI adapter detected\n"
        << "  3  Active critical warning flagged (or any warning in --check mode)\n";
}

bool parse_cli(const std::vector<std::string>& args, wddm_probe::CliOptions& opts, std::string& err) {
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--json") {
            opts.json = true;
        } else if (arg == "--probe-cliff") {
            opts.probe_cliff = true;
        } else if (arg == "--redact-procs") {
            opts.redact_procs = true;
        } else if (arg == "--include-software") {
            opts.include_software = true;
        } else if (arg == "--no-color") {
            opts.no_color = true;
        } else if (arg == "--check") {
            opts.check_mode = true;
        } else if (arg == "--watch") {
            opts.watch_mode = true;
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-') {
                const char* val = args[i + 1].c_str();
                char* endp = nullptr;
                const long parsed = std::strtol(val, &endp, 10);
                if (endp && *endp == '\0' && parsed >= 100 && parsed <= 60000) {
                    opts.watch_interval_ms = static_cast<std::uint32_t>(parsed);
                    ++i;
                } else {
                    err = "Invalid --watch interval (expected 100..60000 ms): " + args[i + 1];
                    return false;
                }
            }
        } else if (arg == "--count") {
            if (i + 1 >= args.size()) {
                err = "Missing integer value after --count";
                return false;
            }
            const char* val = args[++i].c_str();
            char* endp = nullptr;
            const long parsed = std::strtol(val, &endp, 10);
            if (!endp || *endp != '\0' || parsed < 1 || parsed > 1000000) {
                err = "Invalid --count value (expected 1..1000000): " + std::string(val);
                return false;
            }
            opts.watch_count = static_cast<std::uint32_t>(parsed);
        } else if (arg == "--gguf") {
            if (i + 1 >= args.size()) {
                err = "Missing file or directory path after --gguf";
                return false;
            }
            opts.gguf_path = args[++i];
        } else if (arg == "--ctx") {
            if (i + 1 >= args.size()) {
                err = "Missing integer value after --ctx";
                return false;
            }
            const char* val = args[++i].c_str();
            char* endp = nullptr;
            const long parsed = std::strtol(val, &endp, 10);
            if (!endp || *endp != '\0' || parsed < 128 || parsed > 2097152) {
                err = "Invalid --ctx value (expected 128..2097152): " + std::string(val);
                return false;
            }
            opts.gguf_ctx = static_cast<std::uint32_t>(parsed);
        } else if (arg == "--kv") {
            if (i + 1 >= args.size()) {
                err = "Missing KV cache type after --kv (f16, q8_0, or q4_0)";
                return false;
            }
            const std::string kv = args[++i];
            if (kv != "f16" && kv != "q8_0" && kv != "q4_0") {
                err = "Invalid --kv value (expected f16, q8_0, or q4_0): " + kv;
                return false;
            }
            opts.gguf_kv = kv;
        } else if (arg == "--parallel") {
            if (i + 1 >= args.size()) {
                err = "Missing integer value after --parallel";
                return false;
            }
            const char* val = args[++i].c_str();
            char* endp = nullptr;
            const long parsed = std::strtol(val, &endp, 10);
            if (!endp || *endp != '\0' || parsed < 1 || parsed > 256) {
                err = "Invalid --parallel value (expected 1..256): " + std::string(val);
                return false;
            }
            opts.gguf_parallel = static_cast<std::uint32_t>(parsed);
        } else if (arg == "--help" || arg == "-h") {
            opts.show_help = true;
        } else if (arg == "--version") {
            opts.show_version = true;
        } else if (arg == "--device") {
            if (i + 1 >= args.size()) {
                err = "Missing integer value after --device";
                return false;
            }
            const char* val = args[++i].c_str();
            char* endp = nullptr;
            const long parsed = std::strtol(val, &endp, 10);
            if (!endp || *endp != '\0' || parsed < 0 || parsed > 1024) {
                err = "Invalid --device index: " + std::string(val);
                return false;
            }
            opts.device_index = static_cast<int>(parsed);
        } else {
            err = "Unknown argument: " + arg;
            return false;
        }
    }
    return true;
}

struct CudaDeviceInfo {
    wddm_probe::CUdevice dev = -1;
    bool has_luid = false;
    char luid[8]{};
    unsigned int node_mask = 0;
    std::string pci_bus_id;
    int major = 0;
    int minor = 0;
    int integrated = 0;
    int vmm = 0;
    int sm_count = 1;
};

} // namespace

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

    // Parse full UTF-16 Unicode command line via GetCommandLineW + CommandLineToArgvW.
    std::vector<std::string> utf8_args;
    {
        ScopedArgvW wargs;
        if (wargs.argv && wargs.argc > 0) {
            utf8_args.reserve(static_cast<std::size_t>(wargs.argc));
            for (int i = 0; i < wargs.argc; ++i) {
                utf8_args.push_back(wide_arg_to_utf8(wargs.argv[i]));
            }
        } else {
            utf8_args.reserve(static_cast<std::size_t>(argc));
            for (int i = 0; i < argc; ++i) {
                utf8_args.emplace_back(argv[i]);
            }
        }
    }

    wddm_probe::CliOptions opts;
    std::string cli_err;
    if (!parse_cli(utf8_args, opts, cli_err)) {
        std::cerr << "Error: " << cli_err << "\nRun with --help for usage.\n";
        return 1;
    }

    if (opts.show_help) {
        print_help();
        return 0;
    }
    if (opts.show_version) {
        std::cout << "wddm-cuda-probe " << WDDM_PROBE_VERSION_STRING << "\n";
        return 0;
    }

    const auto t_start = std::chrono::steady_clock::now();

    wddm_probe::ProbeSessionReport session;
    session.tool_version = WDDM_PROBE_VERSION_STRING;
    session.env = wddm_probe::probe_wddm_environment();

    // Enumerate DXGI adapters.
    auto dxgi_adapters = wddm_probe::enumerate_dxgi_adapters(opts.include_software);

    // Dynamically load nvcuda.dll and optional nvml.dll from System32 only.
    wddm_probe::CudaApi cuda;
    wddm_probe::NvmlApi nvml;
    std::vector<CudaDeviceInfo> cuda_devices;

    if (cuda.load()) {
        const wddm_probe::CUresult init_rc = cuda.cuInit(0);
        if (init_rc == wddm_probe::CUDA_SUCCESS) {
            session.env.cuda_dll_loaded = true;
            int drv_ver = 0;
            if (cuda.cuDriverGetVersion(&drv_ver) == wddm_probe::CUDA_SUCCESS) {
                session.env.cuda_driver_version = drv_ver;
            }
            int dev_count = 0;
            if (cuda.cuDeviceGetCount(&dev_count) == wddm_probe::CUDA_SUCCESS && dev_count > 0) {
                for (int i = 0; i < dev_count; ++i) {
                    wddm_probe::CUdevice dev = 0;
                    if (cuda.cuDeviceGet(&dev, i) != wddm_probe::CUDA_SUCCESS) {
                        continue;
                    }
                    CudaDeviceInfo info;
                    info.dev = dev;
                    if (cuda.cuDeviceGetLuid) {
                        if (cuda.cuDeviceGetLuid(info.luid, &info.node_mask, dev) == wddm_probe::CUDA_SUCCESS) {
                            info.has_luid = true;
                        }
                    }
                    if (cuda.cuDeviceGetPCIBusId) {
                        char bus[64]{};
                        if (cuda.cuDeviceGetPCIBusId(bus, sizeof(bus), dev) == wddm_probe::CUDA_SUCCESS) {
                            info.pci_bus_id = bus;
                        }
                    }
                    (void)cuda.cuDeviceGetAttribute(&info.major, wddm_probe::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
                    (void)cuda.cuDeviceGetAttribute(&info.minor, wddm_probe::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
                    (void)cuda.cuDeviceGetAttribute(&info.integrated, wddm_probe::CU_DEVICE_ATTRIBUTE_INTEGRATED, dev);
                    (void)cuda.cuDeviceGetAttribute(&info.vmm, wddm_probe::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
                    (void)cuda.cuDeviceGetAttribute(&info.sm_count, wddm_probe::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
                    if (info.sm_count <= 0) {
                        info.sm_count = 1;
                    }
                    cuda_devices.push_back(std::move(info));
                }
            } else {
                session.global_notes.push_back("nvcuda.dll loaded, but no CUDA-capable device reported; running in DXGI-only mode.");
            }
        } else {
            session.global_notes.push_back("cuInit failed (" + cuda.format_error(init_rc) + "); running in DXGI-only mode.");
        }
    } else {
        session.global_notes.push_back("nvcuda.dll not found in System32; running in DXGI-only mode.");
    }

    session.dxgi_only_mode = !session.env.cuda_dll_loaded || cuda_devices.empty();

    if (nvml.load()) {
        session.env.nvml_dll_loaded = true;
        session.env.driver_version_string = nvml.get_driver_version();
    }

    if (opts.watch_mode) {
        return wddm_probe::run_watch_mode(opts, dxgi_adapters, cuda, nvml, should_use_color(opts));
    }

    bool device_filter_matched = false;
    bool has_critical_warning = false;
    bool has_any_warning = false;

    for (const auto& dxgi : dxgi_adapters) {
        if (opts.device_index.has_value() && dxgi.dxgi_index != *opts.device_index) {
            continue;
        }
        device_filter_matched = true;

        wddm_probe::AdapterReport rep;
        rep.dxgi_index = dxgi.dxgi_index;
        rep.name = dxgi.name;
        rep.vendor_id = dxgi.vendor_id;
        rep.device_id = dxgi.device_id;
        rep.luid_u64 = wddm_probe::luid_to_u64(dxgi.luid);
        rep.luid_hex = wddm_probe::luid_to_hex(dxgi.luid);
        rep.is_software = dxgi.is_software;
        rep.wddm_version_raw = dxgi.wddm_version_raw;
        rep.wddm_version_str = dxgi.wddm_version_str;
        rep.gpu_role = dxgi.gpu_role;

        // Exact 8-byte AdapterLuid pairing (never by device index or adapter name string).
        const CudaDeviceInfo* matched = nullptr;
        if (!session.dxgi_only_mode) {
            for (const auto& cd : cuda_devices) {
                if (cd.has_luid && wddm_probe::luids_equal(dxgi.luid, cd.luid)) {
                    matched = &cd;
                    break;
                }
            }
        }

        wddm_probe::UniqueCuContext ctx;
        wddm_probe::UniqueCuModule mod;
        wddm_probe::nvmlDevice_t nvml_dev = nullptr;

        if (matched) {
            rep.cuda_matched = true;
            rep.cuda_device = matched->dev;
            rep.compute_major = matched->major;
            rep.compute_minor = matched->minor;
            rep.integrated = (matched->integrated != 0);
            rep.vmm_supported = (matched->vmm != 0);

            std::uint32_t idle_pcie_gen = 0;
            if (nvml.loaded() && !matched->pci_bus_id.empty()) {
                nvml_dev = nvml.find_device_by_pci_bus_id(matched->pci_bus_id);
                if (nvml_dev) {
                    rep.pcie = nvml.query_pcie_link(nvml_dev, matched->pci_bus_id, false, 0u);
                    idle_pcie_gen = rep.pcie.curr_gen;
                    rep.bar1 = nvml.query_bar1(nvml_dev, dxgi.dedicated_video_memory);
                    rep.telemetry = nvml.query_telemetry(nvml_dev);
                }
            }

            // Capture pre-context NON_LOCAL baseline before cuCtxCreate_v2 maps driver command buffers.
            const wddm_probe::DxgiMemorySnapshot pre_ctx_snap = wddm_probe::query_dxgi_memory(dxgi.adapter3.Get());

            wddm_probe::CUcontext raw_ctx = nullptr;
            if (cuda.cuCtxCreate_v2(&raw_ctx, wddm_probe::CU_CTX_SCHED_AUTO, matched->dev) == wddm_probe::CUDA_SUCCESS && raw_ctx) {
                ctx = wddm_probe::UniqueCuContext(&cuda, raw_ctx);

                // Query VRAM budget immediately BEFORE loading PTX / allocating probe buffers.
                rep.budget = wddm_probe::probe_vram_budget(dxgi, &cuda, true, &nvml, nvml_dev, opts.redact_procs);
                rep.budget.dxgi_non_local_pre_ctx_bytes = pre_ctx_snap.non_local_current_usage;
                wddm_probe::compute_budget_metrics(rep.budget);

                // Load handwritten PTX .version 7.0 / .target sm_50.
                char jit_err[1024]{};
                wddm_probe::CUjit_option jit_opts[2] = {
                    wddm_probe::CU_JIT_ERROR_LOG_BUFFER,
                    wddm_probe::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
                };
                void* jit_vals[2] = {
                    jit_err,
                    reinterpret_cast<void*>(static_cast<std::uintptr_t>(sizeof(jit_err) - 1))
                };
                wddm_probe::CUmodule raw_mod = nullptr;
                const wddm_probe::CUresult mod_rc = cuda.cuModuleLoadDataEx(
                    &raw_mod, wddm_probe::kProbePtxSource, 2, jit_opts, jit_vals);

                if (mod_rc == wddm_probe::CUDA_SUCCESS && raw_mod) {
                    mod = wddm_probe::UniqueCuModule(&cuda, raw_mod);
                    rep.ptx_loaded = true;

                    wddm_probe::CUfunction fn_bw_cs = nullptr;
                    wddm_probe::CUfunction fn_bw_cg = nullptr;
                    wddm_probe::CUfunction fn_spin_fma = nullptr;
                    (void)cuda.cuModuleGetFunction(&fn_bw_cs, mod.get(), "probe_bw_v4_u32_cs");
                    (void)cuda.cuModuleGetFunction(&fn_bw_cg, mod.get(), "probe_bw_v4_u32_cg");
                    (void)cuda.cuModuleGetFunction(&fn_spin_fma, mod.get(), "probe_spin_fma");

                    // Module 3: HAGS async copy vs compute stream overlap.
                    if (!wddm_probe::get_cancel_flag().load()) {
                        rep.overlap = wddm_probe::probe_stream_overlap(
                            cuda, fn_spin_fma, static_cast<std::uint32_t>(matched->sm_count));
                    }

                    // Module 4: L2, Cold-DRAM roofline, and pinned/pageable/bidir PCIe bandwidth.
                    if (!wddm_probe::get_cancel_flag().load()) {
                        rep.bandwidth = wddm_probe::probe_bandwidth(
                            cuda, matched->dev, fn_bw_cs, fn_bw_cg);
                    }

                    // Re-query NVML PCIe link & telemetry under active P0 load (right after transfers/kernels)
                    // so idle ASPM P8/Gen1 never masks true link capability or P0 Gen degradation.
                    if (nvml.loaded() && nvml_dev) {
                        const wddm_probe::GpuLiveTelemetry active_t = nvml.query_telemetry(nvml_dev);
                        if (active_t.available) {
                            rep.telemetry = active_t;
                        }
                        const bool is_p0 = active_t.pstate.has_value() && (*active_t.pstate == 0u);
                        rep.pcie = nvml.query_pcie_link(nvml_dev, matched->pci_bus_id, is_p0, idle_pcie_gen);
                    }

                    // Module 5: Opt-in empirical WDDM spillover cliff detector.
                    if (opts.probe_cliff && !wddm_probe::get_cancel_flag().load()) {
                        rep.cliff = wddm_probe::probe_wddm_cliff(
                            cuda, dxgi.adapter3.Get(), fn_bw_cs,
                            static_cast<std::uint32_t>(matched->sm_count),
                            rep.budget, rep.bandwidth);
                    }
                } else {
                    rep.ptx_loaded = false;
                    rep.ptx_error = cuda.format_error(mod_rc);
                    if (jit_err[0] != '\0') {
                        rep.ptx_error += " | " + std::string(jit_err);
                    }
                }
            } else {
                rep.budget = wddm_probe::probe_vram_budget(dxgi, &cuda, false, &nvml, nvml_dev, opts.redact_procs);
                rep.ptx_error = "cuCtxCreate_v2 failed";
            }
        } else {
            // DXGI-only telemetry for non-NVIDIA or unmatched adapters.
            rep.budget = wddm_probe::probe_vram_budget(dxgi, nullptr, false, nullptr, nullptr, opts.redact_procs);
        }

        // Module 6: Prescription engine.
        rep.prescription = wddm_probe::build_prescription(session.env, rep);
        for (const auto& w : rep.prescription.warnings) {
            has_any_warning = true;
            if (w.severity == "critical") {
                has_critical_warning = true;
            }
        }

        // Explicitly destroy module and context RAII objects cleanly before moving to next adapter.
        mod.reset();
        ctx.reset();
        session.adapters.push_back(std::move(rep));
    }

    // Part II: Optional --gguf zero-spill planner intersected with primary GPU telemetry.
    wddm_probe::GgufSessionPlan gguf_plan;
    if (!opts.gguf_path.empty()) {
        gguf_plan.requested = true;
        if (!session.adapters.empty()) {
            const wddm_probe::AdapterReport* primary = &session.adapters.front();
            for (const auto& a : session.adapters) {
                if (a.cuda_matched) {
                    primary = &a;
                    break;
                }
            }
            const std::wstring path_w = utf8_to_wide_path(opts.gguf_path);
            gguf_plan.plans = wddm_probe::plan_gguf_path(
                path_w, *primary, opts.gguf_ctx, opts.gguf_kv, opts.gguf_parallel,
                gguf_plan.is_directory, gguf_plan.error, &gguf_plan.skipped_artifacts);
        } else {
            gguf_plan.error = "No compatible GPU adapter available for GGUF planning";
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    session.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (opts.json) {
        std::cout << wddm_probe::render_json_report(session, gguf_plan.requested ? &gguf_plan : nullptr);
    } else {
        std::cout << wddm_probe::render_cli_report(session, should_use_color(opts), gguf_plan.requested ? &gguf_plan : nullptr);
    }

    if (gguf_plan.requested && !gguf_plan.error.empty() && gguf_plan.plans.empty()) {
        return 1;
    }

    if (session.adapters.empty() || (opts.device_index.has_value() && !device_filter_matched)) {
        return 2;
    }
    if (has_critical_warning || (opts.check_mode && has_any_warning)) {
        return 3;
    }
    return 0;
}
