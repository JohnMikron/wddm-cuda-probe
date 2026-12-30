#include "wddm_probe/dxgi_probe.hpp"

#include <cstdio>
#include <cstring>

namespace wddm_probe {

namespace {

std::string wide_to_utf8(const wchar_t* ws) {
    if (!ws || ws[0] == L'\0') {
        return {};
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) {
        return {};
    }
    std::string out(static_cast<std::size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), needed - 1, nullptr, nullptr);
    return out;
}

} // namespace

std::uint64_t luid_to_u64(const LUID& luid) noexcept {
    std::uint64_t v = 0;
    std::memcpy(&v, &luid, sizeof(v));
    return v;
}

std::string luid_to_hex(const LUID& luid) {
    unsigned char bytes[8]{};
    std::memcpy(bytes, &luid, 8);
    char buf[24]{};
    std::snprintf(buf, sizeof(buf), "%02x%02x%02x%02x%02x%02x%02x%02x",
                  bytes[7], bytes[6], bytes[5], bytes[4],
                  bytes[3], bytes[2], bytes[1], bytes[0]);
    return std::string(buf);
}

std::vector<DxgiAdapterInfo> enumerate_dxgi_adapters(bool include_software) {
    std::vector<DxgiAdapterInfo> out;

    Microsoft::WRL::ComPtr<IDXGIFactory1> factory1;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory1))) || !factory1) {
        return out;
    }

    for (UINT idx = 0;; ++idx) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter1;
        const HRESULT hr = factory1->EnumAdapters1(idx, &adapter1);
        if (hr == DXGI_ERROR_NOT_FOUND || FAILED(hr) || !adapter1) {
            break;
        }

        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter1->GetDesc1(&desc))) {
            continue;
        }

        const bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        if (is_sw && !include_software) {
            continue;
        }

        DxgiAdapterInfo info;
        info.dxgi_index = static_cast<int>(idx);
        info.name = wide_to_utf8(desc.Description);
        info.vendor_id = desc.VendorId;
        info.device_id = desc.DeviceId;
        info.luid = desc.AdapterLuid;
        info.dedicated_video_memory = static_cast<std::uint64_t>(desc.DedicatedVideoMemory);
        info.dedicated_system_memory = static_cast<std::uint64_t>(desc.DedicatedSystemMemory);
        info.shared_system_memory = static_cast<std::uint64_t>(desc.SharedSystemMemory);
        info.is_software = is_sw;

        Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
        if (SUCCEEDED(adapter1.As(&adapter3)) && adapter3) {
            info.adapter3 = adapter3;
        }
        out.push_back(std::move(info));
    }

    return out;
}

DxgiMemorySnapshot query_dxgi_memory(IDXGIAdapter3* adapter3) {
    DxgiMemorySnapshot snap;
    if (!adapter3) {
        return snap;
    }

    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    const HRESULT hr_local = adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
    if (SUCCEEDED(hr_local)) {
        snap.ok = true;
        snap.local_budget = local.Budget;
        snap.local_current_usage = local.CurrentUsage;
        snap.local_available_reservation = local.AvailableForReservation;
        snap.local_current_reservation = local.CurrentReservation;
    }

    DXGI_QUERY_VIDEO_MEMORY_INFO non_local{};
    const HRESULT hr_non_local = adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &non_local);
    if (SUCCEEDED(hr_non_local)) {
        snap.non_local_budget = non_local.Budget;
        snap.non_local_current_usage = non_local.CurrentUsage;
    }

    return snap;
}

} // namespace wddm_probe
