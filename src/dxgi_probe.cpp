#include "wddm_probe/dxgi_probe.hpp"

#include <cstdio>
#include <cstring>
#include <optional>

namespace wddm_probe {

namespace {

using D3DKMT_HANDLE = UINT;

struct D3DKMT_OPENADAPTERFROMLUID_MIN {
    LUID AdapterLuid;
    D3DKMT_HANDLE hAdapter;
};

struct D3DKMT_CLOSEADAPTER_MIN {
    D3DKMT_HANDLE hAdapter;
};

struct D3DKMT_QUERYADAPTERINFO_MIN {
    D3DKMT_HANDLE hAdapter;
    UINT Type;
    VOID* pPrivateDriverData;
    UINT PrivateDriverDataSize;
};

constexpr UINT kKmtQaiTypeDriverVersion = 13u;

using OpenAdapterFromLuidFn = LONG(WINAPI*)(D3DKMT_OPENADAPTERFROMLUID_MIN*);
using QueryAdapterInfoFn = LONG(WINAPI*)(const D3DKMT_QUERYADAPTERINFO_MIN*);
using CloseAdapterFn = LONG(WINAPI*)(const D3DKMT_CLOSEADAPTER_MIN*);

std::string format_wddm_version(std::uint32_t raw) {
    if (raw < 1000u) {
        return {};
    }
    const std::uint32_t major = raw / 1000u;
    const std::uint32_t minor = (raw % 1000u) / 100u;
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "WDDM %u.%u", major, minor);
    return std::string(buf);
}

void query_wddm_driver_version(const LUID& luid, std::uint32_t& out_raw, std::string& out_str) {
    out_raw = 0;
    out_str.clear();
    HMODULE gdi = LoadLibraryExW(L"gdi32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!gdi) {
        return;
    }
    auto fn_open = reinterpret_cast<OpenAdapterFromLuidFn>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid"));
    auto fn_query = reinterpret_cast<QueryAdapterInfoFn>(GetProcAddress(gdi, "D3DKMTQueryAdapterInfo"));
    auto fn_close = reinterpret_cast<CloseAdapterFn>(GetProcAddress(gdi, "D3DKMTCloseAdapter"));
    if (fn_open && fn_query && fn_close) {
        D3DKMT_OPENADAPTERFROMLUID_MIN open_arg{};
        open_arg.AdapterLuid = luid;
        if (fn_open(&open_arg) == 0 && open_arg.hAdapter != 0) {
            UINT drv_ver = 0;
            D3DKMT_QUERYADAPTERINFO_MIN q{};
            q.hAdapter = open_arg.hAdapter;
            q.Type = kKmtQaiTypeDriverVersion;
            q.pPrivateDriverData = &drv_ver;
            q.PrivateDriverDataSize = sizeof(drv_ver);
            if (fn_query(&q) == 0 && drv_ver >= 1000u) {
                out_raw = static_cast<std::uint32_t>(drv_ver);
                out_str = format_wddm_version(out_raw);
            }
            D3DKMT_CLOSEADAPTER_MIN close_arg{open_arg.hAdapter};
            (void)fn_close(&close_arg);
        }
    }
    FreeLibrary(gdi);
}

std::optional<LUID> query_preferred_luid(IDXGIFactory6* factory6, DXGI_GPU_PREFERENCE pref) {
    if (!factory6) {
        return std::nullopt;
    }
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory6->EnumAdapterByGpuPreference(0, pref, IID_PPV_ARGS(&adapter))) && adapter) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            return desc.AdapterLuid;
        }
    }
    return std::nullopt;
}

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

    Microsoft::WRL::ComPtr<IDXGIFactory6> factory6;
    (void)factory1.As(&factory6);
    const auto hp_luid = query_preferred_luid(factory6.Get(), DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE);
    const auto mp_luid = query_preferred_luid(factory6.Get(), DXGI_GPU_PREFERENCE_MINIMUM_POWER);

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

        if (!is_sw) {
            query_wddm_driver_version(desc.AdapterLuid, info.wddm_version_raw, info.wddm_version_str);
            const bool is_hp = hp_luid.has_value() && std::memcmp(&desc.AdapterLuid, &(*hp_luid), sizeof(LUID)) == 0;
            const bool is_mp = mp_luid.has_value() && std::memcmp(&desc.AdapterLuid, &(*mp_luid), sizeof(LUID)) == 0;
            if (is_hp && !is_mp) {
                info.gpu_role = "High-Performance dGPU";
            } else if (is_mp && !is_hp) {
                info.gpu_role = "Power-Saving iGPU";
            } else if (is_hp && is_mp) {
                info.gpu_role = (info.dedicated_video_memory >= 512ULL * 1024ULL * 1024ULL)
                                    ? "High-Performance dGPU"
                                    : "Power-Saving iGPU";
            } else {
                info.gpu_role = "Secondary Adapter";
            }
        } else {
            info.gpu_role = "Software Adapter";
        }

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
