#pragma once

#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace wddm_probe {

static_assert(sizeof(LUID) == 8, "Win32 LUID must be exactly 8 bytes");

struct DxgiAdapterInfo {
    int dxgi_index = -1;
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    LUID luid{};
    std::uint64_t dedicated_video_memory = 0;
    std::uint64_t dedicated_system_memory = 0;
    std::uint64_t shared_system_memory = 0;
    bool is_software = false;
    std::uint32_t wddm_version_raw = 0;
    std::string wddm_version_str;
    std::string gpu_role; // "High-Performance dGPU", "Power-Saving iGPU", or "Secondary Adapter"
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
};

struct DxgiMemorySnapshot {
    bool ok = false;
    std::uint64_t local_budget = 0;
    std::uint64_t local_current_usage = 0;
    std::uint64_t local_available_reservation = 0;
    std::uint64_t local_current_reservation = 0;

    std::uint64_t non_local_budget = 0;
    std::uint64_t non_local_current_usage = 0;
};

inline bool luids_equal(const LUID& dxgi_luid, const char cuda_luid[8]) noexcept {
    static_assert(sizeof(LUID) == 8, "Win32 LUID must be 8 bytes");
    return std::memcmp(&dxgi_luid, cuda_luid, 8) == 0;
}

std::uint64_t luid_to_u64(const LUID& luid) noexcept;
std::string luid_to_hex(const LUID& luid);

std::vector<DxgiAdapterInfo> enumerate_dxgi_adapters(bool include_software);
DxgiMemorySnapshot query_dxgi_memory(IDXGIAdapter3* adapter3);

} // namespace wddm_probe
