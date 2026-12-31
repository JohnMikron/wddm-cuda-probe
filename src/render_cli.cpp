#include "wddm_probe/probes.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>

namespace wddm_probe {

namespace {

constexpr double kMiB = 1024.0 * 1024.0;

struct Ansi {
    bool on = false;
    const char* reset() const { return on ? "\x1b[0m" : ""; }
    const char* bold() const { return on ? "\x1b[1m" : ""; }
    const char* dim() const { return on ? "\x1b[2m" : ""; }
    const char* cyan() const { return on ? "\x1b[36m" : ""; }
    const char* green() const { return on ? "\x1b[32m" : ""; }
    const char* yellow() const { return on ? "\x1b[33m" : ""; }
    const char* red() const { return on ? "\x1b[31m" : ""; }
};

std::string fmt_mib_d(std::uint64_t bytes) {
    char buf[64]{};
    const double mib = static_cast<double>(bytes) / kMiB;
    std::snprintf(buf, sizeof(buf), "%.0f MiB (%.2f GiB)", mib, mib / 1024.0);
    return std::string(buf);
}

std::string fmt_hags(const WddmEnvironment& env) {
    switch (env.hags_state) {
        case HagsState::ExplicitlyEnabled:
            return "Explicitly Enabled (HwSchMode=2)";
        case HagsState::ExplicitlyDisabled:
            return "Explicitly Disabled (HwSchMode=1)";
        case HagsState::OsDefault:
            return env.hags_likely_active
                       ? "OS Default (Enabled on Win11 22H2+ / WDDM 3.x)"
                       : "OS Default (HwSchMode absent)";
    }
    return "Unknown";
}

std::string fmt_overlap_class(OverlapClassification c) {
    switch (c) {
        case OverlapClassification::Concurrent:
            return "CONCURRENT (Healthy Async DMA + Compute)";
        case OverlapClassification::Partial:
            return "PARTIAL OVERLAP";
        case OverlapClassification::Serialized:
            return "SERIALIZED (WDDM Queue Bottleneck)";
        case OverlapClassification::Unavailable:
            return "UNAVAILABLE";
    }
    return "UNAVAILABLE";
}

} // namespace

std::string render_cli_report(const ProbeSessionReport& r, bool use_color, const GgufSessionPlan* gguf) {
    const Ansi c{use_color};
    std::ostringstream os;

    os << c.bold() << c.cyan() << "wddm-cuda-probe v" << r.tool_version << c.reset()
       << c.dim() << "  (Windows WDDM / DXGI / Dynamic CUDA Diagnostic)" << c.reset() << "\n";
    os << std::string(78, '=') << "\n";

    // Section 1: Environment
    os << c.bold() << "[1] OS, WDDM, HAGS & TDR Environment" << c.reset() << "\n";
    os << "  OS Build        : " << r.env.os_name;
    if (!r.env.display_version.empty()) {
        os << " " << r.env.display_version;
    }
    os << " (Build " << r.env.build_number;
    if (r.env.ubr > 0) {
        os << "." << r.env.ubr;
    }
    os << ")\n";
    os << "  HAGS State      : " << fmt_hags(r.env) << "\n";
    os << "  TDR Config      : TdrDelay=" << r.env.tdr_delay_sec << "s"
       << (r.env.tdr_delay_is_default ? " (default)" : " (custom)")
       << ", TdrDdiDelay=" << r.env.tdr_ddi_delay_sec << "s"
       << (r.env.tdr_ddi_delay_is_default ? " (default)" : " (custom)");
    if (r.env.tdr_level.has_value()) {
        os << ", TdrLevel=" << *r.env.tdr_level;
    }
    os << "\n";
    if (r.env.host_ram_total_bytes > 0) {
        char ram_buf[160]{};
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        std::snprintf(ram_buf, sizeof(ram_buf),
                      "  Host RAM        : %.1f / %.1f GiB free  (Commit free: %.1f GiB)",
                      static_cast<double>(r.env.host_ram_avail_bytes) / kGiB,
                      static_cast<double>(r.env.host_ram_total_bytes) / kGiB,
                      static_cast<double>(r.env.host_commit_avail_bytes) / kGiB);
        os << ram_buf << "\n";
    }
    os << "  Driver Mode     : ";
    if (r.dxgi_only_mode) {
        os << c.yellow() << "DXGI-Only Mode (nvcuda.dll not loaded)" << c.reset() << "\n";
    } else {
        os << c.green() << "Dynamic nvcuda.dll" << c.reset();
        if (r.env.nvml_dll_loaded) {
            os << " + nvml.dll";
        }
        if (!r.env.driver_version_string.empty()) {
            os << " | Driver " << r.env.driver_version_string;
        }
        if (r.env.cuda_driver_version > 0) {
            const int maj = r.env.cuda_driver_version / 1000;
            const int min = (r.env.cuda_driver_version % 1000) / 10;
            os << " (CUDA API " << maj << "." << min << ")";
        }
        os << "\n";
    }

    for (const auto& note : r.global_notes) {
        os << "  " << c.dim() << "Note: " << note << c.reset() << "\n";
    }

    if (r.adapters.empty()) {
        os << "\n" << c.yellow() << "No compatible hardware DXGI adapters detected." << c.reset() << "\n";
        return os.str();
    }

    for (const auto& a : r.adapters) {
        os << "\n" << std::string(78, '-') << "\n";
        os << c.bold() << c.cyan() << "Adapter [DXGI #" << a.dxgi_index << "]: " << a.name << c.reset();
        if (!a.wddm_version_str.empty() || !a.gpu_role.empty()) {
            os << "  " << c.dim() << "[";
            if (!a.wddm_version_str.empty()) os << a.wddm_version_str;
            if (!a.wddm_version_str.empty() && !a.gpu_role.empty()) os << " | ";
            if (!a.gpu_role.empty()) os << a.gpu_role;
            os << "]" << c.reset();
        }
        os << "\n";
        os << "  AdapterLuid     : 0x" << a.luid_hex;
        if (a.cuda_matched) {
            os << " <-> " << c.green() << "CUDA Device " << a.cuda_device
               << " (sm_" << a.compute_major << a.compute_minor << ")" << c.reset()
               << " [8-byte LUID matched]";
        } else if (!r.dxgi_only_mode) {
            os << " " << c.dim() << "[no matching CUDA device]" << c.reset();
        }
        os << "\n";

        if (a.cuda_matched) {
            os << "  Features        : VMM=" << (a.vmm_supported ? "YES" : "NO")
               << " | PTX v7.0/sm_50 JIT=" << (a.ptx_loaded ? "OK" : "FAILED");
            if (!a.ptx_loaded && !a.ptx_error.empty()) {
                os << " (" << a.ptx_error << ")";
            }
            os << "\n";
        }

        if (a.pcie.available || a.bar1.available) {
            os << "  PCIe / BAR1     : ";
            if (a.pcie.available) {
                if (!a.pcie.bus_id.empty()) {
                    os << a.pcie.bus_id << " | ";
                }
                if (a.pcie.idle_gen > 0 && a.pcie.idle_gen < a.pcie.curr_gen) {
                    os << "Gen" << a.pcie.curr_gen
                       << " (idle Gen" << a.pcie.idle_gen << " -> active "
                       << (a.pcie.active_p0_sampled ? "P0 " : "") << "Gen" << a.pcie.curr_gen
                       << ", max Gen" << a.pcie.max_gen << ")";
                } else {
                    os << "Gen" << a.pcie.curr_gen << " (max Gen" << a.pcie.max_gen << ")";
                }
                os << " x" << a.pcie.curr_width << " (max x" << a.pcie.max_width << ")";
                if (a.pcie.width_degraded) {
                    os << " " << c.red() << "[WIDTH DEGRADED!]" << c.reset();
                }
                if (a.pcie.gen_degraded) {
                    os << " " << c.red() << "[GEN DEGRADED UNDER P0!]" << c.reset();
                }
            }
            if (a.bar1.available) {
                if (a.pcie.available) os << " | ";
                os << "BAR1=" << fmt_mib_d(a.bar1.total_bytes)
                   << " (ReBAR=" << (a.bar1.rebar_enabled ? "ON" : "OFF") << ")";
            }
            os << "\n";
        }

        if (a.telemetry.available) {
            os << "  Live Telemetry  : ";
            bool first = true;
            auto sep = [&]() {
                if (!first) os << " | ";
                first = false;
            };
            if (a.telemetry.pstate.has_value()) {
                sep();
                os << "P" << *a.telemetry.pstate;
            }
            if (a.telemetry.temperature_c.has_value()) {
                sep();
                os << *a.telemetry.temperature_c << " C";
            }
            if (a.telemetry.power_watts.has_value()) {
                sep();
                char pbuf[32]{};
                std::snprintf(pbuf, sizeof(pbuf), "%.1f W", *a.telemetry.power_watts);
                os << pbuf;
            }
            if (a.telemetry.gpu_util_pct.has_value()) {
                sep();
                os << "GPU=" << *a.telemetry.gpu_util_pct << "%";
            }
            os << "\n";
        }

        // Section 2: VRAM Budget
        const auto& b = a.budget;
        os << "\n" << c.bold() << "[2] WDDM VRAM Budget vs nvidia-smi Free Illusion" << c.reset() << "\n";
        os << "  Physical Dedicated : " << fmt_mib_d(b.dedicated_bytes) << "\n";
        os << "  Shared System RAM  : " << fmt_mib_d(b.shared_system_bytes) << "\n";
        if (b.dxgi_memory_info_ok) {
            os << "  DXGI Local Budget  : " << fmt_mib_d(b.dxgi_local_budget_bytes)
               << "  (OS/WDDM reserve: " << fmt_mib_d(b.wddm_os_reserved_bytes) << ")\n";
            os << "  DXGI Local Usage   : " << fmt_mib_d(b.dxgi_local_usage_bytes) << " (this process)\n";
            os << "  DXGI NON_LOCAL Use : " << fmt_mib_d(b.dxgi_non_local_usage_bytes);
            if (b.active_spillover) {
                os << " " << c.red() << "[ACTIVE SPILLOVER!]" << c.reset();
            } else if (b.dxgi_non_local_usage_bytes > b.dxgi_non_local_pre_ctx_bytes) {
                os << " " << c.green() << "[clean — CUDA ctx baseline]" << c.reset();
            } else {
                os << " " << c.green() << "[clean]" << c.reset();
            }
            os << "\n";
        }
        if (b.nvml_mem_info_ok) {
            os << "  NVML Memory        : used " << fmt_mib_d(b.nvml_used_bytes)
               << " | free " << fmt_mib_d(b.nvml_free_bytes);
            if (b.nvml_reserved_bytes > 0) {
                os << " | rsvd " << fmt_mib_d(b.nvml_reserved_bytes);
            }
            os << "\n";
        }
        if (b.cuda_mem_info_ok) {
            os << "  cuMemGetInfo Free  : " << fmt_mib_d(b.cuda_free_bytes)
               << " (external used: " << fmt_mib_d(b.system_external_used_bytes) << ")\n";
        }
        os << "  " << c.bold() << "Instant Safe Ceiling: " << c.green()
           << fmt_mib_d(b.safe_alloc_bytes) << c.reset()
           << c.dim() << "  (right now, incl. 256 MiB DWM margin)" << c.reset() << "\n";
        if (b.max_reclaimable_safe_bytes > b.safe_alloc_bytes) {
            os << "  Max Foreground Ceil : " << fmt_mib_d(b.max_reclaimable_safe_bytes)
               << c.dim() << "  (if background apps are closed / evicted)" << c.reset() << "\n";
        }
        if (b.cuda_mem_info_ok || b.nvml_mem_info_ok) {
            os << "  CUDA/SMI Over-Report: ";
            if (b.over_report_gap_bytes >= 512ULL * 1024ULL * 1024ULL) {
                os << c.yellow();
            }
            os << fmt_mib_d(b.over_report_gap_bytes) << c.reset()
               << "  (allocations in this red zone risk silent WDDM spillover)\n";
        }

        if (!b.processes.empty()) {
            os << "  Active GPU Procs   : " << b.processes.size() << " total (showing top 8, "
               << (b.pdh_available ? "PDH Dedicated + Shared, basenames only" : "basenames only") << ")\n";
            const std::size_t limit = std::min<std::size_t>(b.processes.size(), 8);
            for (std::size_t i = 0; i < limit; ++i) {
                const auto& p = b.processes[i];
                char line[256]{};
                if (p.used_bytes.has_value() && p.shared_bytes.has_value()) {
                    std::snprintf(line, sizeof(line),
                                  "    - %-26s pid=%-6u %-16s %6.1f MiB ded | %5.1f MiB shr",
                                  p.name.c_str(), p.pid, p.kind.c_str(),
                                  static_cast<double>(*p.used_bytes) / kMiB,
                                  static_cast<double>(*p.shared_bytes) / kMiB);
                } else if (p.used_bytes.has_value()) {
                    std::snprintf(line, sizeof(line), "    - %-26s pid=%-6u %-16s %6.1f MiB",
                                  p.name.c_str(), p.pid, p.kind.c_str(),
                                  static_cast<double>(*p.used_bytes) / kMiB);
                } else {
                    std::snprintf(line, sizeof(line), "    - %-26s pid=%-6u %-16s N/A (WDDM)",
                                  p.name.c_str(), p.pid, p.kind.c_str());
                }
                os << line;
                if (p.likely_spilling) {
                    os << " " << c.red() << c.bold() << "[SPILLING OVER PCIe!]" << c.reset();
                }
                os << "\n";
            }
        }

        // Section 3: Stream Overlap
        if (a.overlap.executed) {
            os << "\n" << c.bold() << "[3] HAGS Async Copy vs Compute Stream Overlap" << c.reset() << "\n";
            char buf[256]{};
            std::snprintf(buf, sizeof(buf),
                          "  Timings (%u MiB x %u) : T_compute=%.2f ms | T_copy=%.2f ms | T_both=%.2f ms",
                          a.overlap.transfer_mib, a.overlap.copy_iters,
                          a.overlap.t_compute_ms, a.overlap.t_copy_ms, a.overlap.t_both_ms);
            os << buf << "\n";
            const char* cls_color = c.green();
            if (a.overlap.classification == OverlapClassification::Partial) cls_color = c.yellow();
            if (a.overlap.classification == OverlapClassification::Serialized) cls_color = c.red();
            std::snprintf(buf, sizeof(buf), "  Overlap Ratio         : %.2f  -> ", a.overlap.overlap_ratio);
            os << buf << cls_color << fmt_overlap_class(a.overlap.classification) << c.reset() << "\n";
        } else if (a.cuda_matched && !a.overlap.error.empty()) {
            os << "\n" << c.bold() << "[3] HAGS Async Copy vs Compute Stream Overlap" << c.reset() << "\n";
            os << "  " << c.yellow() << "Skipped: " << a.overlap.error << c.reset() << "\n";
        }

        // Section 4: Bandwidth Roofline
        if (a.bandwidth.executed) {
            const auto& bw = a.bandwidth;
            os << "\n" << c.bold() << "[4] L2, Cold-DRAM Roofline & Pinned PCIe Bandwidth" << c.reset() << "\n";
            char buf[256]{};
            std::snprintf(buf, sizeof(buf),
                          "  GPU Memory Specs      : L2=%.2f MiB | Bus=%u-bit | MemClk=%u MHz | SMs=%u | DMA=%u | Peak=%.1f GB/s",
                          static_cast<double>(bw.l2_cache_bytes) / kMiB,
                          bw.bus_width_bits, bw.memory_clock_khz / 1000u, bw.sm_count,
                          bw.async_engine_count, bw.theoretical_dram_gbps);
            os << buf << "\n";
            if (bw.pcie_ok) {
                std::snprintf(buf, sizeof(buf),
                              "  Pinned PCIe (%u MiB)  : HtoD=%.2f GB/s | DtoH=%.2f GB/s",
                              bw.pcie_buffer_mib, bw.pcie_htod_gbps, bw.pcie_dtoh_gbps);
                os << buf;
                if (bw.pcie_bidir_ok) {
                    char bb[64]{};
                    std::snprintf(bb, sizeof(bb), " | Bidir=%.2f GB/s", bw.pcie_bidir_gbps);
                    os << bb;
                }
                os << "\n";
            }
            if (bw.pageable_ok) {
                std::snprintf(buf, sizeof(buf),
                              "  Pageable Host (16 MiB): HtoD=%.2f GB/s",
                              bw.pageable_htod_gbps);
                os << buf << "\n";
            }
            if (bw.host_dram_ok) {
                std::snprintf(buf, sizeof(buf),
                              "  Host System RAM (MT)  : %.1f GB/s  (64 MiB, %u threads)",
                              bw.host_dram_read_gbps, bw.host_dram_threads);
                os << buf << "\n";
            }
            if (bw.l2_ok) {
                std::snprintf(buf, sizeof(buf),
                              "  L2-Resident (.cg)     : %.1f GB/s  (%.2f MiB, %.2f ms)",
                              bw.l2_read_gbps, static_cast<double>(bw.l2_buffer_kib) / 1024.0,
                              bw.l2_launch_ms);
                os << buf << "\n";
            }
            if (bw.dram_ok) {
                std::snprintf(buf, sizeof(buf),
                              "  Cold-DRAM (.cs)       : %.1f GB/s  (%.1f%% of %.1f GB/s peak, %u MiB, %.2f ms)",
                              bw.dram_read_gbps, bw.dram_pct_of_peak, bw.theoretical_dram_gbps,
                              bw.dram_buffer_mib, bw.dram_launch_ms);
                os << buf << "\n";
            }
        }

        // Section 5: Opt-in Cliff Probe
        if (a.cliff.requested) {
            os << "\n" << c.bold() << "[5] Empirical WDDM Spillover Cliff Probe (--probe-cliff)" << c.reset() << "\n";
            if (!a.cliff.executed) {
                os << "  " << c.yellow() << "Skipped: " << a.cliff.error << c.reset() << "\n";
            } else {
                for (const auto& s : a.cliff.steps) {
                    char line[256]{};
                    if (s.oom) {
                        std::snprintf(line, sizeof(line),
                                      "  step %5llu MiB : OOM | NON_LOCAL=%llu MiB  [CLIFF]",
                                      static_cast<unsigned long long>(s.allocated_mib),
                                      static_cast<unsigned long long>(s.non_local_mib));
                    } else if (a.bandwidth.theoretical_dram_gbps > 0.0) {
                        std::snprintf(line, sizeof(line),
                                      "  step %5llu MiB : %6.1f GB/s (%5.1f%% peak) | NON_LOCAL=%llu MiB%s",
                                      static_cast<unsigned long long>(s.allocated_mib),
                                      s.bandwidth_gbps, s.pct_of_peak,
                                      static_cast<unsigned long long>(s.non_local_mib),
                                      s.spilled ? "  [CLIFF]" : "");
                    } else {
                        std::snprintf(line, sizeof(line),
                                      "  step %5llu MiB : %6.1f GB/s (%5.1f%% base) | NON_LOCAL=%llu MiB%s",
                                      static_cast<unsigned long long>(s.allocated_mib),
                                      s.bandwidth_gbps, s.pct_of_baseline,
                                      static_cast<unsigned long long>(s.non_local_mib),
                                      s.spilled ? "  [CLIFF]" : "");
                    }
                    os << (s.spilled ? c.red() : "") << line << (s.spilled ? c.reset() : "") << "\n";
                }
                if (a.cliff.cliff_detected) {
                    char summary[256]{};
                    std::snprintf(summary, sizeof(summary),
                                  "  Cliff Detected : %llu MiB process alloc (~%llu MiB total VRAM) | %.1f -> %.1f GB/s",
                                  static_cast<unsigned long long>(a.cliff.cliff_process_alloc_mib),
                                  static_cast<unsigned long long>(a.cliff.cliff_total_used_mib),
                                  a.cliff.pre_cliff_gbps, a.cliff.post_cliff_gbps);
                    os << c.bold() << summary;
                    if (a.cliff.slowdown_factor > 1.0) {
                        char sf[64]{};
                        std::snprintf(sf, sizeof(sf), " (%.1fx penalty)", a.cliff.slowdown_factor);
                        os << sf;
                    }
                    os << c.reset() << "\n";
                    os << "  Trigger Reason : " << a.cliff.trigger_reason << "\n";
                } else {
                    os << "  Result         : No spillover cliff triggered within probe window.";
                    if (!a.cliff.trigger_reason.empty()) {
                        os << " (" << a.cliff.trigger_reason << ")";
                    }
                    os << "\n";
                }
            }
        }

        // Section 6: Prescriptions
        const auto& rx = a.prescription;
        os << "\n" << c.bold() << "[6] Actionable Local LLM Prescriptions" << c.reset() << "\n";
        if (!rx.estimates.empty()) {
            os << "  Theoretical 1-tok/s Decode Ceiling (dense weights, DRAM vs spilled PCIe):\n";
            for (const auto& e : rx.estimates) {
                char line[192]{};
                std::snprintf(line, sizeof(line),
                              "    - %2u GiB model : %s | in-VRAM ~%.1f tok/s | if spilled ~%.1f tok/s",
                              e.model_gib,
                              e.fits_safe_vram ? "FITS" : "OVER ",
                              e.estimated_tok_s_vram, e.estimated_tok_s_spilled);
                os << line << "\n";
            }
        }
        for (const auto& w : rx.warnings) {
            const char* col = (w.severity == "critical") ? c.red() : c.yellow();
            os << "  " << col << "[" << w.severity << ":" << w.code << "] " << w.message << c.reset() << "\n";
        }
        for (const auto& rec : rx.recommendations) {
            os << "  * " << rec << "\n";
        }
    }

    // Section 7: GGUF Zero-Spill Execution Plan
    if (gguf && gguf->requested) {
        os << "\n" << std::string(78, '-') << "\n";
        os << c.bold() << c.cyan() << "[7] GGUF Zero-Spill Execution Plan (--gguf)" << c.reset() << "\n";
        if (!gguf->error.empty() && gguf->plans.empty()) {
            os << "  " << c.red() << "Error: " << gguf->error << c.reset() << "\n";
        } else if (gguf->is_directory) {
            os << "  Models Discovered : " << gguf->plans.size()
               << " (deduplicated, sorted by fit & size";
            if (gguf->skipped_artifacts > 0u) {
                os << ", skipped " << gguf->skipped_artifacts << " vocab/mmproj/adapter artifact(s)";
            }
            os << ")\n\n";
            os << "  Model                              Arch        Weights   Total@Ctx  Status            Rec            MaxCtx   Tok/s\n";
            os << "  " << std::string(112, '-') << "\n";
            for (const auto& p : gguf->plans) {
                std::string label = p.model.display_name;
                if (label.size() > 34) label = label.substr(0, 31) + "...";
                std::string rec = (p.recommend_moe_cpu_experts)
                                      ? "-ot exps=CPU"
                                      : (p.fit_status == "NEEDS_Q8_KV"
                                             ? "q8_0 KV"
                                             : ("-ngl " + std::to_string(p.recommended_ngl) + "/" + std::to_string(p.model.block_count)));
                char line[256]{};
                std::snprintf(line, sizeof(line),
                              "  %-34s %-10s %6.2f GiB %7.2f GiB  %-17s %-14s %6u  %5.1f",
                              label.c_str(),
                              p.model.architecture.substr(0, 10).c_str(),
                              static_cast<double>(p.model.total_weight_bytes) / (1024.0 * kMiB),
                              static_cast<double>(p.total_needed_bytes) / (1024.0 * kMiB),
                              p.fit_status.c_str(),
                              rec.c_str(),
                              p.max_safe_ctx,
                              p.est_tok_s_recommended);
                os << (p.fits_instant_safe ? c.green() : c.yellow()) << line << c.reset() << "\n";
            }
        } else if (!gguf->plans.empty()) {
            const auto& p = gguf->plans.front();
            const auto& m = p.model;
            os << "  Model File        : " << m.file_name;
            if (m.shard_count > 1u) {
                os << " (" << m.shard_count << " split shards aggregated)";
            }
            os << "\n";
            os << "  Architecture      : " << m.architecture << " | Quant=" << m.quant_label
               << " | Layers=" << m.block_count;
            if (m.is_hybrid_recurrent) {
                os << " (" << m.attention_layer_count << " attn + " << m.recurrent_layer_count << " recurrent/SSM)";
            }
            if (m.is_moe) {
                os << " | MoE=" << m.expert_used_count << "/" << m.expert_count << " active";
            }
            if (m.is_mla) {
                os << " | MLA(rank=" << m.kv_lora_rank << ")";
            }
            if (m.sliding_window > 0) {
                os << " | SWA=" << m.sliding_window;
            }
            os << "\n";
            os << "  Weights Footprint : " << fmt_mib_d(m.total_weight_bytes);
            if (m.is_moe) {
                os << "  (Active/tok: " << fmt_mib_d(m.active_bytes_per_token) << ")";
            }
            os << "\n";
            os << "  KV Cache (" << p.target_kv << ")  : " << fmt_mib_d(p.kv_cache_bytes)
               << " @ ctx=" << p.target_ctx << " x parallel=" << p.parallel_slots;
            if (p.recurrent_state_bytes > 0) {
                os << " + Recurrent State " << fmt_mib_d(p.recurrent_state_bytes);
            }
            os << "\n";
            os << "  Compute Scratch   : " << fmt_mib_d(p.compute_scratch_bytes) << "\n";
            os << "  Total Needed      : " << c.bold() << fmt_mib_d(p.total_needed_bytes) << c.reset()
               << "  vs Instant Safe " << fmt_mib_d(p.instant_safe_bytes)
               << " / Max Foreground " << fmt_mib_d(p.max_reclaimable_safe_bytes) << "\n";
            os << "  Verdict           : " << (p.fits_instant_safe ? c.green() : c.yellow()) << c.bold()
               << p.fit_status << c.reset()
               << " | Max Safe Ctx (" << p.target_kv << ")=" << p.max_safe_ctx << " tok\n";
            if (p.est_tok_s_gpu > 0.0) {
                char tbuf[192]{};
                std::snprintf(tbuf, sizeof(tbuf),
                              "  Est Decode Speed  : Recommended ~%.1f tok/s | 100%% VRAM ~%.1f tok/s | Spilled ~%.1f tok/s",
                              p.est_tok_s_recommended, p.est_tok_s_gpu, p.est_tok_s_spilled);
                os << tbuf << "\n";
            }

            os << "  Context Matrix (FP16 vs Q8_0 KV against Instant Safe Ceiling):\n";
            for (const auto& row : p.ctx_matrix) {
                char rbuf[192]{};
                const char* st16 = row.fits_f16 ? "FITS 100% GPU"
                                                : (row.fits_q8 ? "NEEDS Q8_0 KV" : "PARTIAL -ngl");
                std::snprintf(rbuf, sizeof(rbuf),
                              "    - ctx %5u : FP16 %6.0f MiB (KV %4.0f) | Q8_0 %6.0f MiB (KV %4.0f) -> %s",
                              row.ctx,
                              static_cast<double>(row.total_f16_bytes) / kMiB,
                              static_cast<double>(row.kv_f16_bytes) / kMiB,
                              static_cast<double>(row.total_q8_bytes) / kMiB,
                              static_cast<double>(row.kv_q8_bytes) / kMiB,
                              st16);
                os << rbuf;
                if (!row.fits_f16 && !row.fits_q8) {
                    os << " (" << row.ngl_if_partial_f16 << "/" << m.block_count << ")";
                }
                os << "\n";
            }
            os << "  llama-server Cmd  : " << p.llama_server_cmd << "\n";
            os << "  Ollama Hint       : " << p.ollama_hint << "\n";
        }
    }

    os << "\n" << std::string(78, '=') << "\n";
    char tail[96]{};
    std::snprintf(tail, sizeof(tail), "Completed in %.1f ms.\n", r.elapsed_ms);
    os << c.dim() << tail << c.reset();
    return os.str();
}

} // namespace wddm_probe
