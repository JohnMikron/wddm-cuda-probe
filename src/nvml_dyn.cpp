#include "wddm_probe/nvml_dyn.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace wddm_probe {

namespace {

template <typename FnPtr>
bool load_sym(HMODULE mod, const char* name, FnPtr& out) noexcept {
    out = reinterpret_cast<FnPtr>(GetProcAddress(mod, name));
    return out != nullptr;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool parse_pci_bus_id(const std::string& id, unsigned int& domain, unsigned int& bus, unsigned int& device) {
    unsigned int func = 0;
    if (sscanf_s(id.c_str(), "%x:%x:%x.%x", &domain, &bus, &device, &func) == 4) {
        return true;
    }
    return false;
}

std::string query_process_basename(std::uint32_t pid, bool& access_denied) {
    access_denied = false;
    if (pid == 4) {
        return "System";
    }
    HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!proc) {
        const DWORD err = GetLastError();
        if (err == ERROR_ACCESS_DENIED) {
            access_denied = true;
            return "System / Protected PID";
        }
        return "PID " + std::to_string(pid);
    }

    std::wstring buf(512, L'\0');
    DWORD size = static_cast<DWORD>(buf.size());
    BOOL ok = QueryFullProcessImageNameW(proc, 0, buf.data(), &size);
    if (!ok && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        buf.resize(4096);
        size = static_cast<DWORD>(buf.size());
        ok = QueryFullProcessImageNameW(proc, 0, buf.data(), &size);
    }
    CloseHandle(proc);

    if (!ok || size == 0) {
        access_denied = true;
        return "System / Protected PID";
    }
    buf.resize(size);
    return extract_basename_utf8(buf);
}

using QueryProcsFn = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_t*);

std::vector<nvmlProcessInfo_t> fetch_nvml_procs(nvmlDevice_t dev, QueryProcsFn fn) {
    std::vector<nvmlProcessInfo_t> result;
    if (!fn || !dev) {
        return result;
    }
    unsigned int count = 0;
    nvmlReturn_t rc = fn(dev, &count, nullptr);
    if (rc == NVML_SUCCESS || count == 0) {
        return result;
    }
    if (rc != NVML_ERROR_INSUFFICIENT_SIZE) {
        return result;
    }
    for (int attempt = 0; attempt < 3; ++attempt) {
        const unsigned int alloc_count = count + 16;
        result.assign(alloc_count, nvmlProcessInfo_t{});
        count = alloc_count;
        rc = fn(dev, &count, result.data());
        if (rc == NVML_SUCCESS) {
            result.resize(count);
            return result;
        }
        if (rc != NVML_ERROR_INSUFFICIENT_SIZE) {
            result.clear();
            return result;
        }
    }
    result.clear();
    return result;
}

} // namespace

std::string extract_basename_utf8(const std::wstring& full_path) {
    const std::size_t pos = full_path.find_last_of(L"\\/");
    const std::wstring base = (pos == std::wstring::npos) ? full_path : full_path.substr(pos + 1);
    if (base.empty()) {
        return {};
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, base.data(), static_cast<int>(base.size()),
                                           nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        return {};
    }
    std::string out(static_cast<std::size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, base.data(), static_cast<int>(base.size()),
                        out.data(), needed, nullptr, nullptr);
    return out;
}

bool should_keep_process_name_when_redacted(const std::string& basename) {
    const std::string lower = to_lower_ascii(basename);
    return lower == "dwm.exe" ||
           lower == "csrss.exe" ||
           lower == "system" ||
           lower == "system / protected pid";
}

NvmlApi::~NvmlApi() {
    unload();
}

bool NvmlApi::load() {
    if (initialized_) {
        return true;
    }
    HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) {
        return false;
    }

    bool ok = true;
    ok = ok && load_sym(h, "nvmlInit_v2", nvmlInit_v2_);
    ok = ok && load_sym(h, "nvmlShutdown", nvmlShutdown_);
    if (!ok) {
        FreeLibrary(h);
        return false;
    }

    (void)load_sym(h, "nvmlSystemGetDriverVersion", nvmlSystemGetDriverVersion_);
    (void)load_sym(h, "nvmlDeviceGetHandleByPciBusId_v2", nvmlDeviceGetHandleByPciBusId_v2_);
    (void)load_sym(h, "nvmlDeviceGetCount_v2", nvmlDeviceGetCount_v2_);
    (void)load_sym(h, "nvmlDeviceGetHandleByIndex_v2", nvmlDeviceGetHandleByIndex_v2_);
    (void)load_sym(h, "nvmlDeviceGetPciInfo_v3", nvmlDeviceGetPciInfo_v3_);
    (void)load_sym(h, "nvmlDeviceGetMemoryInfo", nvmlDeviceGetMemoryInfo_);
    (void)load_sym(h, "nvmlDeviceGetMemoryInfo_v2", nvmlDeviceGetMemoryInfo_v2_);
    (void)load_sym(h, "nvmlDeviceGetCurrPcieLinkGeneration", nvmlDeviceGetCurrPcieLinkGeneration_);
    (void)load_sym(h, "nvmlDeviceGetMaxPcieLinkGeneration", nvmlDeviceGetMaxPcieLinkGeneration_);
    (void)load_sym(h, "nvmlDeviceGetCurrPcieLinkWidth", nvmlDeviceGetCurrPcieLinkWidth_);
    (void)load_sym(h, "nvmlDeviceGetMaxPcieLinkWidth", nvmlDeviceGetMaxPcieLinkWidth_);
    (void)load_sym(h, "nvmlDeviceGetBAR1MemoryInfo", nvmlDeviceGetBAR1MemoryInfo_);
    (void)load_sym(h, "nvmlDeviceGetTemperature", nvmlDeviceGetTemperature_);
    (void)load_sym(h, "nvmlDeviceGetPowerUsage", nvmlDeviceGetPowerUsage_);
    (void)load_sym(h, "nvmlDeviceGetPerformanceState", nvmlDeviceGetPerformanceState_);
    (void)load_sym(h, "nvmlDeviceGetUtilizationRates", nvmlDeviceGetUtilizationRates_);
    (void)load_sym(h, "nvmlDeviceGetGraphicsRunningProcesses_v3", nvmlDeviceGetGraphicsRunningProcesses_v3_);
    (void)load_sym(h, "nvmlDeviceGetGraphicsRunningProcesses_v2", nvmlDeviceGetGraphicsRunningProcesses_v2_);
    (void)load_sym(h, "nvmlDeviceGetComputeRunningProcesses_v3", nvmlDeviceGetComputeRunningProcesses_v3_);
    (void)load_sym(h, "nvmlDeviceGetComputeRunningProcesses_v2", nvmlDeviceGetComputeRunningProcesses_v2_);

    if (nvmlInit_v2_() != NVML_SUCCESS) {
        FreeLibrary(h);
        return false;
    }

    module_ = h;
    initialized_ = true;
    return true;
}

void NvmlApi::unload() noexcept {
    if (initialized_ && nvmlShutdown_) {
        (void)nvmlShutdown_();
    }
    initialized_ = false;
    if (module_) {
        FreeLibrary(module_);
        module_ = nullptr;
    }
}

std::string NvmlApi::get_driver_version() const {
    if (!initialized_ || !nvmlSystemGetDriverVersion_) {
        return {};
    }
    char buf[96]{};
    if (nvmlSystemGetDriverVersion_(buf, sizeof(buf)) == NVML_SUCCESS) {
        return std::string(buf);
    }
    return {};
}

nvmlDevice_t NvmlApi::find_device_by_pci_bus_id(const std::string& pci_bus_id) const {
    if (!initialized_ || pci_bus_id.empty()) {
        return nullptr;
    }

    if (nvmlDeviceGetHandleByPciBusId_v2_) {
        nvmlDevice_t dev = nullptr;
        if (nvmlDeviceGetHandleByPciBusId_v2_(pci_bus_id.c_str(), &dev) == NVML_SUCCESS && dev) {
            return dev;
        }
    }

    // Fallback: match parsed domain:bus:device across enumerated NVML handles.
    unsigned int target_dom = 0, target_bus = 0, target_dev = 0;
    if (!parse_pci_bus_id(pci_bus_id, target_dom, target_bus, target_dev)) {
        return nullptr;
    }
    if (!nvmlDeviceGetCount_v2_ || !nvmlDeviceGetHandleByIndex_v2_ || !nvmlDeviceGetPciInfo_v3_) {
        return nullptr;
    }
    unsigned int count = 0;
    if (nvmlDeviceGetCount_v2_(&count) != NVML_SUCCESS) {
        return nullptr;
    }
    for (unsigned int i = 0; i < count; ++i) {
        nvmlDevice_t dev = nullptr;
        if (nvmlDeviceGetHandleByIndex_v2_(i, &dev) != NVML_SUCCESS || !dev) {
            continue;
        }
        nvmlPciInfo_t pci{};
        if (nvmlDeviceGetPciInfo_v3_(dev, &pci) == NVML_SUCCESS) {
            if (pci.domain == target_dom && pci.bus == target_bus && pci.device == target_dev) {
                return dev;
            }
        }
    }
    return nullptr;
}

bool NvmlApi::query_memory(nvmlDevice_t dev, VramBudgetReport& out) const {
    if (!initialized_ || !dev) {
        return false;
    }
    if (nvmlDeviceGetMemoryInfo_v2_) {
        nvmlMemory_v2_t mem{};
        mem.version = kNvmlMemoryV2Version;
        if (nvmlDeviceGetMemoryInfo_v2_(dev, &mem) == NVML_SUCCESS) {
            out.nvml_mem_info_ok = true;
            out.nvml_total_bytes = mem.total;
            out.nvml_used_bytes = mem.used;
            out.nvml_free_bytes = mem.free;
            out.nvml_reserved_bytes = mem.reserved;
            return true;
        }
    }
    if (nvmlDeviceGetMemoryInfo_) {
        nvmlMemory_t mem{};
        if (nvmlDeviceGetMemoryInfo_(dev, &mem) == NVML_SUCCESS) {
            out.nvml_mem_info_ok = true;
            out.nvml_total_bytes = mem.total;
            out.nvml_used_bytes = mem.used;
            out.nvml_free_bytes = mem.free;
            out.nvml_reserved_bytes = 0;
            return true;
        }
    }
    return false;
}

PcieLinkInfo NvmlApi::query_pcie_link(nvmlDevice_t dev,
                                      const std::string& bus_id,
                                      bool active_p0,
                                      std::uint32_t idle_gen) const {
    PcieLinkInfo info;
    info.bus_id = bus_id;
    info.idle_gen = idle_gen;
    info.active_p0_sampled = active_p0;
    if (!initialized_ || !dev) {
        return info;
    }
    unsigned int cg = 0, mg = 0, cw = 0, mw = 0;
    const bool ok_cg = nvmlDeviceGetCurrPcieLinkGeneration_ &&
                       nvmlDeviceGetCurrPcieLinkGeneration_(dev, &cg) == NVML_SUCCESS;
    const bool ok_mg = nvmlDeviceGetMaxPcieLinkGeneration_ &&
                       nvmlDeviceGetMaxPcieLinkGeneration_(dev, &mg) == NVML_SUCCESS;
    const bool ok_cw = nvmlDeviceGetCurrPcieLinkWidth_ &&
                       nvmlDeviceGetCurrPcieLinkWidth_(dev, &cw) == NVML_SUCCESS;
    const bool ok_mw = nvmlDeviceGetMaxPcieLinkWidth_ &&
                       nvmlDeviceGetMaxPcieLinkWidth_(dev, &mw) == NVML_SUCCESS;

    if (ok_cg || ok_mg || ok_cw || ok_mw) {
        info.available = true;
        info.curr_gen = cg;
        info.max_gen = mg;
        info.curr_width = cw;
        info.max_width = mw;
        info.width_degraded = (ok_cw && ok_mw && cw > 0 && mw > 0 && cw < mw);
        info.gen_degraded = (active_p0 && ok_cg && ok_mg && cg > 0 && mg > 0 && cg < mg);
        info.degraded = info.width_degraded || info.gen_degraded;
    }
    return info;
}

Bar1Info NvmlApi::query_bar1(nvmlDevice_t dev, std::uint64_t dedicated_bytes) const {
    Bar1Info info;
    if (!initialized_ || !dev || !nvmlDeviceGetBAR1MemoryInfo_) {
        return info;
    }
    nvmlBAR1Memory_t bar1{};
    if (nvmlDeviceGetBAR1MemoryInfo_(dev, &bar1) == NVML_SUCCESS) {
        info.available = true;
        info.total_bytes = bar1.bar1Total;
        info.free_bytes = bar1.bar1Free;
        info.used_bytes = bar1.bar1Used;
        // Resizable BAR exposes most/all of dedicated VRAM in BAR1 instead of legacy 256 MiB.
        info.rebar_enabled = (dedicated_bytes > 0) && (info.total_bytes * 2ULL >= dedicated_bytes);
    }
    return info;
}

GpuLiveTelemetry NvmlApi::query_telemetry(nvmlDevice_t dev) const {
    GpuLiveTelemetry t;
    if (!initialized_ || !dev) {
        return t;
    }
    unsigned int val = 0;
    if (nvmlDeviceGetTemperature_ && nvmlDeviceGetTemperature_(dev, 0u, &val) == NVML_SUCCESS) {
        t.temperature_c = val;
        t.available = true;
    }
    if (nvmlDeviceGetPowerUsage_ && nvmlDeviceGetPowerUsage_(dev, &val) == NVML_SUCCESS) {
        t.power_watts = static_cast<double>(val) / 1000.0;
        t.available = true;
    }
    if (nvmlDeviceGetPerformanceState_ && nvmlDeviceGetPerformanceState_(dev, &val) == NVML_SUCCESS && val <= 15u) {
        t.pstate = val;
        t.available = true;
    }
    nvmlUtilization_t util{};
    if (nvmlDeviceGetUtilizationRates_ && nvmlDeviceGetUtilizationRates_(dev, &util) == NVML_SUCCESS) {
        t.gpu_util_pct = util.gpu;
        t.mem_util_pct = util.memory;
        t.available = true;
    }
    return t;
}

std::vector<ProcessVramEntry> NvmlApi::query_processes(nvmlDevice_t dev, bool redact_procs) const {
    std::vector<ProcessVramEntry> entries;
    if (!initialized_ || !dev) {
        return entries;
    }

    QueryProcsFn gfx_fn = nvmlDeviceGetGraphicsRunningProcesses_v3_
                              ? nvmlDeviceGetGraphicsRunningProcesses_v3_
                              : nvmlDeviceGetGraphicsRunningProcesses_v2_;
    QueryProcsFn cmp_fn = nvmlDeviceGetComputeRunningProcesses_v3_
                              ? nvmlDeviceGetComputeRunningProcesses_v3_
                              : nvmlDeviceGetComputeRunningProcesses_v2_;

    const auto gfx = fetch_nvml_procs(dev, gfx_fn);
    const auto cmp = fetch_nvml_procs(dev, cmp_fn);

    struct MergedProc {
        bool has_gfx = false;
        bool has_cmp = false;
        std::optional<std::uint64_t> bytes;
    };
    std::map<std::uint32_t, MergedProc> merged;

    auto ingest = [&](const std::vector<nvmlProcessInfo_t>& list, bool is_gfx) {
        for (const auto& p : list) {
            if (p.pid == 0) {
                continue;
            }
            auto& m = merged[p.pid];
            if (is_gfx) {
                m.has_gfx = true;
            } else {
                m.has_cmp = true;
            }
            if (p.usedGpuMemory != NVML_VALUE_NOT_AVAILABLE) {
                if (!m.bytes.has_value() || p.usedGpuMemory > *m.bytes) {
                    m.bytes = static_cast<std::uint64_t>(p.usedGpuMemory);
                }
            }
        }
    };

    ingest(gfx, true);
    ingest(cmp, false);

    std::uint32_t redact_counter = 1;
    std::map<std::string, std::string> redact_map;
    const DWORD self_pid = GetCurrentProcessId();

    for (const auto& [pid, m] : merged) {
        if (pid == self_pid) {
            continue;
        }
        ProcessVramEntry e;
        e.pid = pid;
        e.used_bytes = m.bytes;
        if (m.has_gfx && m.has_cmp) {
            e.kind = "graphics+compute";
        } else if (m.has_cmp) {
            e.kind = "compute";
        } else {
            e.kind = "graphics";
        }

        std::string basename = query_process_basename(pid, e.access_denied);
        if (redact_procs && !should_keep_process_name_when_redacted(basename)) {
            const std::string key = to_lower_ascii(basename);
            auto it = redact_map.find(key);
            if (it == redact_map.end()) {
                const std::string alias = "proc_" + std::to_string(redact_counter++);
                redact_map.emplace(key, alias);
                e.name = alias;
            } else {
                e.name = it->second;
            }
        } else {
            e.name = std::move(basename);
        }
        entries.push_back(std::move(e));
    }

    std::sort(entries.begin(), entries.end(), [](const ProcessVramEntry& a, const ProcessVramEntry& b) {
        const bool a_has = a.used_bytes.has_value();
        const bool b_has = b.used_bytes.has_value();
        if (a_has != b_has) {
            return a_has;
        }
        if (a_has && *a.used_bytes != *b.used_bytes) {
            return *a.used_bytes > *b.used_bytes;
        }
        if (a.kind != b.kind) {
            return a.kind < b.kind;
        }
        return a.pid < b.pid;
    });

    return entries;
}

} // namespace wddm_probe
