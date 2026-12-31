#pragma once

#include "wddm_probe/types.hpp"

#include <windows.h>

#include <cstdint>
#include <string>
#include <vector>

namespace wddm_probe {

// Minimal self-contained NVML ABI definitions (no nvml.h or nvml.lib dependency).
using nvmlReturn_t = int;
using nvmlDevice_t = struct nvmlDevice_st*;

constexpr nvmlReturn_t NVML_SUCCESS = 0;
constexpr nvmlReturn_t NVML_ERROR_INSUFFICIENT_SIZE = 7;
constexpr unsigned long long NVML_VALUE_NOT_AVAILABLE = ~0ULL;

struct nvmlMemory_t {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct nvmlMemory_v2_t {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
};

constexpr unsigned int kNvmlMemoryV2Version =
    static_cast<unsigned int>(sizeof(nvmlMemory_v2_t) | (2u << 24u));

struct nvmlBAR1Memory_t {
    unsigned long long bar1Total;
    unsigned long long bar1Free;
    unsigned long long bar1Used;
};

struct nvmlProcessInfo_t {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};

struct nvmlPciInfo_t {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
};

struct nvmlUtilization_t {
    unsigned int gpu;
    unsigned int memory;
};

class NvmlApi {
public:
    NvmlApi() = default;
    ~NvmlApi();
    NvmlApi(const NvmlApi&) = delete;
    NvmlApi& operator=(const NvmlApi&) = delete;

    bool load();
    void unload() noexcept;
    bool loaded() const noexcept { return initialized_; }

    std::string get_driver_version() const;
    nvmlDevice_t find_device_by_pci_bus_id(const std::string& pci_bus_id) const;

    bool query_memory(nvmlDevice_t dev, VramBudgetReport& out) const;
    PcieLinkInfo query_pcie_link(nvmlDevice_t dev,
                                 const std::string& bus_id,
                                 bool active_p0 = false,
                                 std::uint32_t idle_gen = 0) const;
    Bar1Info query_bar1(nvmlDevice_t dev, std::uint64_t dedicated_bytes) const;
    GpuLiveTelemetry query_telemetry(nvmlDevice_t dev) const;
    std::vector<ProcessVramEntry> query_processes(nvmlDevice_t dev, bool redact_procs) const;

private:
    HMODULE module_ = nullptr;
    bool initialized_ = false;

    nvmlReturn_t (*nvmlInit_v2_)() = nullptr;
    nvmlReturn_t (*nvmlShutdown_)() = nullptr;
    nvmlReturn_t (*nvmlSystemGetDriverVersion_)(char* version, unsigned int length) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetHandleByPciBusId_v2_)(const char* pci_bus_id, nvmlDevice_t* device) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetCount_v2_)(unsigned int* device_count) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetHandleByIndex_v2_)(unsigned int index, nvmlDevice_t* device) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetPciInfo_v3_)(nvmlDevice_t device, nvmlPciInfo_t* pci) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetMemoryInfo_)(nvmlDevice_t device, nvmlMemory_t* memory) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetMemoryInfo_v2_)(nvmlDevice_t device, nvmlMemory_v2_t* memory) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetCurrPcieLinkGeneration_)(nvmlDevice_t device, unsigned int* gen) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetMaxPcieLinkGeneration_)(nvmlDevice_t device, unsigned int* gen) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetCurrPcieLinkWidth_)(nvmlDevice_t device, unsigned int* width) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetMaxPcieLinkWidth_)(nvmlDevice_t device, unsigned int* width) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetBAR1MemoryInfo_)(nvmlDevice_t device, nvmlBAR1Memory_t* bar1) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetTemperature_)(nvmlDevice_t device, unsigned int sensor_type, unsigned int* temp) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetPowerUsage_)(nvmlDevice_t device, unsigned int* power_mw) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetPerformanceState_)(nvmlDevice_t device, unsigned int* pstate) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetUtilizationRates_)(nvmlDevice_t device, nvmlUtilization_t* util) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetGraphicsRunningProcesses_v3_)(nvmlDevice_t device, unsigned int* count, nvmlProcessInfo_t* infos) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetGraphicsRunningProcesses_v2_)(nvmlDevice_t device, unsigned int* count, nvmlProcessInfo_t* infos) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetComputeRunningProcesses_v3_)(nvmlDevice_t device, unsigned int* count, nvmlProcessInfo_t* infos) = nullptr;
    nvmlReturn_t (*nvmlDeviceGetComputeRunningProcesses_v2_)(nvmlDevice_t device, unsigned int* count, nvmlProcessInfo_t* infos) = nullptr;
};

// Utility exposed for unit testing basename extraction and redaction.
std::string extract_basename_utf8(const std::wstring& full_path);
bool should_keep_process_name_when_redacted(const std::string& basename);

} // namespace wddm_probe
