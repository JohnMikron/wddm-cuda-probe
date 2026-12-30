#include "wddm_probe/probes.hpp"

#include <windows.h>

#include <string>

namespace wddm_probe {

std::atomic<bool>& get_cancel_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}

namespace {

using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);

bool read_reg_dword(HKEY root, const wchar_t* subkey, const wchar_t* value_name, std::uint32_t& out) {
    DWORD data = 0;
    DWORD data_size = sizeof(data);
    DWORD type = 0;
    const LSTATUS st = RegGetValueW(root, subkey, value_name, RRF_RT_REG_DWORD, &type, &data, &data_size);
    if (st == ERROR_SUCCESS && type == REG_DWORD) {
        out = static_cast<std::uint32_t>(data);
        return true;
    }
    return false;
}

bool read_reg_string_utf8(HKEY root, const wchar_t* subkey, const wchar_t* value_name, std::string& out) {
    DWORD data_size = 0;
    DWORD type = 0;
    LSTATUS st = RegGetValueW(root, subkey, value_name, RRF_RT_REG_SZ, &type, nullptr, &data_size);
    if (st != ERROR_SUCCESS || data_size == 0) {
        return false;
    }
    std::wstring buf(data_size / sizeof(wchar_t), L'\0');
    st = RegGetValueW(root, subkey, value_name, RRF_RT_REG_SZ, &type, buf.data(), &data_size);
    if (st != ERROR_SUCCESS) {
        return false;
    }
    while (!buf.empty() && buf.back() == L'\0') {
        buf.pop_back();
    }
    if (buf.empty()) {
        out.clear();
        return true;
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, buf.data(), static_cast<int>(buf.size()),
                                           nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        return false;
    }
    out.resize(static_cast<std::size_t>(needed));
    WideCharToMultiByte(CP_UTF8, 0, buf.data(), static_cast<int>(buf.size()),
                        out.data(), needed, nullptr, nullptr);
    return true;
}

} // namespace

WddmEnvironment probe_wddm_environment() {
    WddmEnvironment env;

    // Query true OS version/build via RtlGetVersion (never GetVersionExW).
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        auto rtl_get_version = reinterpret_cast<RtlGetVersionFn>(
            GetProcAddress(ntdll, "RtlGetVersion"));
        if (rtl_get_version) {
            RTL_OSVERSIONINFOW osvi{};
            osvi.dwOSVersionInfoSize = sizeof(osvi);
            if (rtl_get_version(&osvi) == 0) {
                env.major_version = osvi.dwMajorVersion;
                env.minor_version = osvi.dwMinorVersion;
                env.build_number = osvi.dwBuildNumber;
            }
        }
    }

    // Registry ProductName still says "Windows 10 Pro" on Win11; build >= 22000 is Windows 11.
    if (env.major_version == 10 && env.build_number >= 22000) {
        env.os_name = "Windows 11";
    } else if (env.major_version == 10) {
        env.os_name = "Windows 10";
    } else if (env.major_version > 0) {
        env.os_name = "Windows " + std::to_string(env.major_version) + "." + std::to_string(env.minor_version);
    } else {
        env.os_name = "Windows (unknown)";
    }

    constexpr const wchar_t* kCurrentVersionKey = L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
    (void)read_reg_string_utf8(HKEY_LOCAL_MACHINE, kCurrentVersionKey, L"DisplayVersion", env.display_version);
    std::uint32_t ubr = 0;
    if (read_reg_dword(HKEY_LOCAL_MACHINE, kCurrentVersionKey, L"UBR", ubr)) {
        env.ubr = ubr;
    }

    constexpr const wchar_t* kGraphicsDriversKey = L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers";
    std::uint32_t hw_sch_mode = 0;
    if (read_reg_dword(HKEY_LOCAL_MACHINE, kGraphicsDriversKey, L"HwSchMode", hw_sch_mode)) {
        env.hw_sch_mode_raw = hw_sch_mode;
        if (hw_sch_mode == 2) {
            env.hags_state = HagsState::ExplicitlyEnabled;
            env.hags_likely_active = true;
        } else if (hw_sch_mode == 1) {
            env.hags_state = HagsState::ExplicitlyDisabled;
            env.hags_likely_active = false;
        } else {
            env.hags_state = HagsState::OsDefault;
            env.hags_likely_active = (env.build_number >= 22621);
        }
    } else {
        env.hags_state = HagsState::OsDefault;
        // On Windows 11 22H2+ (build 22621+) with WDDM 3.0+ drivers, HAGS defaults to ON.
        env.hags_likely_active = (env.build_number >= 22621);
    }

    std::uint32_t tdr_level = 0;
    if (read_reg_dword(HKEY_LOCAL_MACHINE, kGraphicsDriversKey, L"TdrLevel", tdr_level)) {
        env.tdr_level = tdr_level;
    }

    std::uint32_t tdr_delay = 0;
    if (read_reg_dword(HKEY_LOCAL_MACHINE, kGraphicsDriversKey, L"TdrDelay", tdr_delay)) {
        env.tdr_delay_sec = tdr_delay;
        env.tdr_delay_is_default = false;
    }

    std::uint32_t tdr_ddi_delay = 0;
    if (read_reg_dword(HKEY_LOCAL_MACHINE, kGraphicsDriversKey, L"TdrDdiDelay", tdr_ddi_delay)) {
        env.tdr_ddi_delay_sec = tdr_ddi_delay;
        env.tdr_ddi_delay_is_default = false;
    }

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        env.host_ram_total_bytes = static_cast<std::uint64_t>(ms.ullTotalPhys);
        env.host_ram_avail_bytes = static_cast<std::uint64_t>(ms.ullAvailPhys);
        env.host_commit_total_bytes = static_cast<std::uint64_t>(ms.ullTotalPageFile);
        env.host_commit_avail_bytes = static_cast<std::uint64_t>(ms.ullAvailPageFile);
    }

    return env;
}

} // namespace wddm_probe
