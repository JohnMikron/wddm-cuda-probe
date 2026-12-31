#include "wddm_probe/pdh_gpu_procs.hpp"

#include "wddm_probe/nvml_dyn.hpp"

#include <pdh.h>
#include <pdhmsg.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <cwchar>
#include <map>
#include <string>
#include <vector>

namespace wddm_probe {

namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string query_pid_basename(std::uint32_t pid, bool& access_denied, bool& is_system) {
    access_denied = false;
    is_system = false;
    if (pid == 4u) {
        is_system = true;
        return "System";
    }

    HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!proc) {
        if (GetLastError() == ERROR_ACCESS_DENIED) {
            access_denied = true;
            is_system = true;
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
        is_system = true;
        return "System / Protected PID";
    }
    buf.resize(size);
    std::string base = extract_basename_utf8(buf);
    is_system = should_keep_process_name_when_redacted(base);
    return base;
}

struct PdhAccum {
    std::uint64_t dedicated = 0;
    std::uint64_t shared = 0;
};

void collect_counter_array(PDH_HCOUNTER counter,
                           const LUID& target_luid,
                           bool is_dedicated,
                           std::map<std::uint32_t, PdhAccum>& by_pid) {
    DWORD buf_size = 0;
    DWORD item_count = 0;
    PDH_STATUS st = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &buf_size, &item_count, nullptr);
    if (st != static_cast<PDH_STATUS>(PDH_MORE_DATA) || buf_size == 0) {
        return;
    }

    std::vector<std::uint8_t> raw(buf_size);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(raw.data());
    st = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &buf_size, &item_count, items);
    if (st != ERROR_SUCCESS) {
        return;
    }

    for (DWORD i = 0; i < item_count; ++i) {
        if (!items[i].szName || items[i].FmtValue.CStatus != ERROR_SUCCESS) {
            continue;
        }
        const LONGLONG val = items[i].FmtValue.largeValue;
        if (val <= 0) {
            continue;
        }
        std::uint32_t pid = 0;
        LUID inst_luid{};
        if (!parse_pdh_gpu_instance(items[i].szName, pid, inst_luid)) {
            continue;
        }
        if (std::memcmp(&inst_luid, &target_luid, sizeof(LUID)) != 0) {
            continue;
        }
        if (is_dedicated) {
            by_pid[pid].dedicated += static_cast<std::uint64_t>(val);
        } else {
            by_pid[pid].shared += static_cast<std::uint64_t>(val);
        }
    }
}

} // namespace

bool parse_pdh_gpu_instance(const std::wstring& instance_name,
                            std::uint32_t& out_pid,
                            LUID& out_luid) noexcept {
    // Expected format: pid_<dec>_luid_0x<hex_high>_0x<hex_low>_phys_<dec>
    unsigned long pid = 0;
    unsigned long high_part = 0;
    unsigned long low_part = 0;
    const int parsed = swscanf_s(
        instance_name.c_str(),
        L"pid_%lu_luid_0x%lx_0x%lx",
        &pid, &high_part, &low_part);
    if (parsed != 3 || pid == 0) {
        return false;
    }
    out_pid = static_cast<std::uint32_t>(pid);
    out_luid.HighPart = static_cast<LONG>(static_cast<std::uint32_t>(high_part));
    out_luid.LowPart = static_cast<DWORD>(static_cast<std::uint32_t>(low_part));
    return true;
}

PdhGpuQuerySession::PdhGpuQuerySession() {
    PDH_HQUERY query = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS || !query) {
        return;
    }
    PDH_HCOUNTER c_ded = nullptr;
    PDH_HCOUNTER c_shr = nullptr;
    const bool ok_ded = PdhAddEnglishCounterW(query, L"\\GPU Process Memory(*)\\Dedicated Usage", 0, &c_ded) == ERROR_SUCCESS;
    const bool ok_shr = PdhAddEnglishCounterW(query, L"\\GPU Process Memory(*)\\Shared Usage", 0, &c_shr) == ERROR_SUCCESS;
    if (!ok_ded && !ok_shr) {
        PdhCloseQuery(query);
        return;
    }
    query_ = query;
    c_ded_ = ok_ded ? c_ded : nullptr;
    c_shr_ = ok_shr ? c_shr : nullptr;
}

PdhGpuQuerySession::~PdhGpuQuerySession() {
    if (query_) {
        PdhCloseQuery(static_cast<PDH_HQUERY>(query_));
        query_ = nullptr;
        c_ded_ = nullptr;
        c_shr_ = nullptr;
    }
}

bool PdhGpuQuerySession::valid() const noexcept {
    return query_ != nullptr;
}

PdhGpuProcessSnapshot PdhGpuQuerySession::collect(const LUID& adapter_luid, bool redact_procs) const {
    PdhGpuProcessSnapshot snap;
    if (!query_) {
        return snap;
    }
    if (PdhCollectQueryData(static_cast<PDH_HQUERY>(query_)) != ERROR_SUCCESS) {
        return snap;
    }

    std::map<std::uint32_t, PdhAccum> by_pid;
    if (c_ded_) {
        collect_counter_array(static_cast<PDH_HCOUNTER>(c_ded_), adapter_luid, true, by_pid);
    }
    if (c_shr_) {
        collect_counter_array(static_cast<PDH_HCOUNTER>(c_shr_), adapter_luid, false, by_pid);
    }

    snap.available = true;
    const DWORD self_pid = GetCurrentProcessId();
    std::uint32_t redact_counter = 1;
    std::map<std::string, std::string> redact_map;

    for (const auto& [pid, acc] : by_pid) {
        if (pid == self_pid) {
            continue;
        }
        if (acc.dedicated == 0 && acc.shared == 0) {
            continue;
        }
        snap.total_dedicated_bytes += acc.dedicated;
        snap.total_shared_bytes += acc.shared;

        ProcessVramEntry e;
        e.pid = pid;
        e.kind = "wddm";
        e.used_bytes = acc.dedicated;
        e.shared_bytes = acc.shared;

        std::string basename = query_pid_basename(pid, e.access_denied, e.is_system);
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
        snap.processes.push_back(std::move(e));
    }

    std::sort(snap.processes.begin(), snap.processes.end(),
              [](const ProcessVramEntry& a, const ProcessVramEntry& b) {
                  const std::uint64_t ad = a.used_bytes.value_or(0);
                  const std::uint64_t bd = b.used_bytes.value_or(0);
                  if (ad != bd) {
                      return ad > bd;
                  }
                  const std::uint64_t as = a.shared_bytes.value_or(0);
                  const std::uint64_t bs = b.shared_bytes.value_or(0);
                  if (as != bs) {
                      return as > bs;
                  }
                  return a.pid < b.pid;
              });

    return snap;
}

PdhGpuProcessSnapshot query_pdh_gpu_processes(const LUID& adapter_luid, bool redact_procs) {
    PdhGpuQuerySession session;
    return session.collect(adapter_luid, redact_procs);
}

} // namespace wddm_probe
