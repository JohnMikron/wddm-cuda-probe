#include "wddm_probe/json_writer.hpp"
#include "wddm_probe/probes.hpp"

#include <string>

namespace wddm_probe {

namespace {

std::string hags_to_str(HagsState st) {
    switch (st) {
        case HagsState::ExplicitlyEnabled:  return "enabled";
        case HagsState::ExplicitlyDisabled: return "disabled";
        case HagsState::OsDefault:          return "os_default";
    }
    return "unknown";
}

std::string overlap_to_str(OverlapClassification c) {
    switch (c) {
        case OverlapClassification::Concurrent:  return "concurrent";
        case OverlapClassification::Partial:     return "partial";
        case OverlapClassification::Serialized:  return "serialized";
        case OverlapClassification::Unavailable: return "unavailable";
    }
    return "unavailable";
}

constexpr double kMiB = 1024.0 * 1024.0;

} // namespace

std::string render_json_report(const ProbeSessionReport& r, const GgufSessionPlan* gguf) {
    JsonWriter j;
    j.begin_object();
    j.kv_string("schema_version", r.schema_version);
    j.kv_string("tool_version", r.tool_version);
    j.kv_bool("dxgi_only_mode", r.dxgi_only_mode);
    j.kv_double("elapsed_ms", r.elapsed_ms, 2);

    j.key("environment");
    j.begin_object();
    j.kv_string("os_name", r.env.os_name);
    j.kv_string("display_version", r.env.display_version);
    j.kv_uint("major_version", r.env.major_version);
    j.kv_uint("minor_version", r.env.minor_version);
    j.kv_uint("build_number", r.env.build_number);
    j.kv_uint("ubr", r.env.ubr);
    j.kv_string("hags_state", hags_to_str(r.env.hags_state));
    if (r.env.hw_sch_mode_raw.has_value()) {
        j.kv_uint("hw_sch_mode_raw", *r.env.hw_sch_mode_raw);
    } else {
        j.kv_null("hw_sch_mode_raw");
    }
    j.kv_bool("hags_likely_active", r.env.hags_likely_active);
    if (r.env.tdr_level.has_value()) {
        j.kv_uint("tdr_level", *r.env.tdr_level);
    } else {
        j.kv_null("tdr_level");
    }
    j.kv_uint("tdr_delay_sec", r.env.tdr_delay_sec);
    j.kv_bool("tdr_delay_is_default", r.env.tdr_delay_is_default);
    j.kv_uint("tdr_ddi_delay_sec", r.env.tdr_ddi_delay_sec);
    j.kv_bool("tdr_ddi_delay_is_default", r.env.tdr_ddi_delay_is_default);
    j.kv_bool("cuda_dll_loaded", r.env.cuda_dll_loaded);
    j.kv_bool("nvml_dll_loaded", r.env.nvml_dll_loaded);
    j.kv_int("cuda_driver_version", r.env.cuda_driver_version);
    j.kv_string("driver_version_string", r.env.driver_version_string);
    j.kv_uint("host_ram_total_bytes", r.env.host_ram_total_bytes);
    j.kv_uint("host_ram_avail_bytes", r.env.host_ram_avail_bytes);
    j.kv_uint("host_commit_total_bytes", r.env.host_commit_total_bytes);
    j.kv_uint("host_commit_avail_bytes", r.env.host_commit_avail_bytes);
    j.end_object();

    j.key("global_notes");
    j.begin_array();
    for (const auto& note : r.global_notes) {
        j.value_string(note);
    }
    j.end_array();

    j.key("adapters");
    j.begin_array();
    for (const auto& a : r.adapters) {
        j.begin_object();
        j.kv_int("dxgi_index", a.dxgi_index);
        j.kv_string("name", a.name);
        j.kv_uint("vendor_id", a.vendor_id);
        j.kv_uint("device_id", a.device_id);
        j.kv_string("luid_hex", a.luid_hex);
        j.kv_bool("is_software", a.is_software);
        j.kv_uint("wddm_version_raw", a.wddm_version_raw);
        j.kv_string("wddm_version_str", a.wddm_version_str);
        j.kv_string("gpu_role", a.gpu_role);
        j.kv_bool("cuda_matched", a.cuda_matched);
        if (a.cuda_matched) {
            j.kv_int("cuda_device", a.cuda_device);
            j.kv_int("compute_major", a.compute_major);
            j.kv_int("compute_minor", a.compute_minor);
            j.kv_bool("integrated", a.integrated);
            j.kv_bool("vmm_supported", a.vmm_supported);
            j.kv_bool("ptx_loaded", a.ptx_loaded);
        } else {
            j.kv_null("cuda_device");
            j.kv_null("compute_major");
            j.kv_null("compute_minor");
            j.kv_null("integrated");
            j.kv_null("vmm_supported");
            j.kv_bool("ptx_loaded", false);
        }
        j.kv_string("ptx_error", a.ptx_error);

        j.key("pcie");
        j.begin_object();
        j.kv_bool("available", a.pcie.available);
        j.kv_string("bus_id", a.pcie.bus_id);
        j.kv_uint("idle_gen", a.pcie.idle_gen);
        j.kv_uint("curr_gen", a.pcie.curr_gen);
        j.kv_uint("max_gen", a.pcie.max_gen);
        j.kv_uint("curr_width", a.pcie.curr_width);
        j.kv_uint("max_width", a.pcie.max_width);
        j.kv_bool("width_degraded", a.pcie.width_degraded);
        j.kv_bool("gen_degraded", a.pcie.gen_degraded);
        j.kv_bool("degraded", a.pcie.degraded);
        j.kv_bool("active_p0_sampled", a.pcie.active_p0_sampled);
        j.end_object();

        j.key("bar1");
        j.begin_object();
        j.kv_bool("available", a.bar1.available);
        j.kv_uint("total_bytes", a.bar1.total_bytes);
        j.kv_uint("free_bytes", a.bar1.free_bytes);
        j.kv_uint("used_bytes", a.bar1.used_bytes);
        j.kv_bool("rebar_enabled", a.bar1.rebar_enabled);
        j.end_object();

        j.key("telemetry");
        j.begin_object();
        j.kv_bool("available", a.telemetry.available);
        if (a.telemetry.temperature_c.has_value()) j.kv_uint("temperature_c", *a.telemetry.temperature_c);
        else j.kv_null("temperature_c");
        if (a.telemetry.power_watts.has_value()) j.kv_double("power_watts", *a.telemetry.power_watts, 2);
        else j.kv_null("power_watts");
        if (a.telemetry.pstate.has_value()) j.kv_uint("pstate", *a.telemetry.pstate);
        else j.kv_null("pstate");
        if (a.telemetry.gpu_util_pct.has_value()) j.kv_uint("gpu_util_pct", *a.telemetry.gpu_util_pct);
        else j.kv_null("gpu_util_pct");
        if (a.telemetry.mem_util_pct.has_value()) j.kv_uint("mem_util_pct", *a.telemetry.mem_util_pct);
        else j.kv_null("mem_util_pct");
        j.end_object();

        const auto& b = a.budget;
        j.key("vram_budget");
        j.begin_object();
        j.kv_uint("dedicated_bytes", b.dedicated_bytes);
        j.kv_uint("shared_system_bytes", b.shared_system_bytes);
        j.kv_bool("dxgi_memory_info_ok", b.dxgi_memory_info_ok);
        j.kv_uint("dxgi_local_budget_bytes", b.dxgi_local_budget_bytes);
        j.kv_uint("dxgi_local_usage_bytes", b.dxgi_local_usage_bytes);
        j.kv_uint("dxgi_local_avail_res_bytes", b.dxgi_local_avail_res_bytes);
        j.kv_uint("dxgi_local_curr_res_bytes", b.dxgi_local_curr_res_bytes);
        j.kv_uint("dxgi_non_local_budget_bytes", b.dxgi_non_local_budget_bytes);
        j.kv_uint("dxgi_non_local_usage_bytes", b.dxgi_non_local_usage_bytes);
        j.kv_uint("dxgi_non_local_pre_ctx_bytes", b.dxgi_non_local_pre_ctx_bytes);
        j.kv_bool("cuda_mem_info_ok", b.cuda_mem_info_ok);
        j.kv_uint("cuda_free_bytes", b.cuda_free_bytes);
        j.kv_uint("cuda_total_bytes", b.cuda_total_bytes);
        j.kv_bool("nvml_mem_info_ok", b.nvml_mem_info_ok);
        j.kv_uint("nvml_total_bytes", b.nvml_total_bytes);
        j.kv_uint("nvml_used_bytes", b.nvml_used_bytes);
        j.kv_uint("nvml_free_bytes", b.nvml_free_bytes);
        j.kv_uint("nvml_reserved_bytes", b.nvml_reserved_bytes);
        j.kv_uint("wddm_os_reserved_bytes", b.wddm_os_reserved_bytes);
        j.kv_uint("system_used_bytes", b.system_used_bytes);
        j.kv_uint("system_external_used_bytes", b.system_external_used_bytes);
        j.kv_uint("dwm_safety_margin_bytes", b.dwm_safety_margin_bytes);
        j.kv_uint("safe_alloc_bytes", b.safe_alloc_bytes);
        j.kv_double("safe_alloc_mib", static_cast<double>(b.safe_alloc_bytes) / kMiB, 1);
        j.kv_uint("max_reclaimable_safe_bytes", b.max_reclaimable_safe_bytes);
        j.kv_double("max_reclaimable_safe_mib", static_cast<double>(b.max_reclaimable_safe_bytes) / kMiB, 1);
        j.kv_uint("over_report_gap_bytes", b.over_report_gap_bytes);
        j.kv_double("over_report_gap_mib", static_cast<double>(b.over_report_gap_bytes) / kMiB, 1);
        j.kv_bool("active_spillover", b.active_spillover);
        j.kv_bool("external_spillover_active", b.external_spillover_active);
        j.kv_string("top_spilling_process", b.top_spilling_process);
        j.kv_uint("top_spilling_shared_bytes", b.top_spilling_shared_bytes);
        j.kv_bool("pdh_available", b.pdh_available);
        j.kv_uint("pdh_total_dedicated_bytes", b.pdh_total_dedicated_bytes);
        j.kv_uint("pdh_total_shared_bytes", b.pdh_total_shared_bytes);
        j.kv_uint("reclaimable_top3_bytes", b.reclaimable_top3_bytes);

        j.key("processes");
        j.begin_array();
        for (const auto& p : b.processes) {
            j.begin_object();
            j.kv_uint("pid", p.pid);
            j.kv_string("name", p.name);
            j.kv_string("kind", p.kind);
            if (p.used_bytes.has_value()) {
                j.kv_uint("used_bytes", *p.used_bytes);
            } else {
                j.kv_null("used_bytes");
            }
            if (p.shared_bytes.has_value()) {
                j.kv_uint("shared_bytes", *p.shared_bytes);
            } else {
                j.kv_null("shared_bytes");
            }
            j.kv_bool("is_system", p.is_system);
            j.kv_bool("access_denied", p.access_denied);
            j.kv_bool("spilling", p.likely_spilling);
            j.end_object();
        }
        j.end_array();
        j.end_object();

        j.key("stream_overlap");
        j.begin_object();
        j.kv_bool("executed", a.overlap.executed);
        j.kv_string("error", a.overlap.error);
        j.kv_uint("transfer_mib", a.overlap.transfer_mib);
        j.kv_uint("copy_iters", a.overlap.copy_iters);
        j.kv_uint("fma_iters", a.overlap.fma_iters);
        j.kv_double("t_compute_ms", a.overlap.t_compute_ms, 3);
        j.kv_double("t_copy_ms", a.overlap.t_copy_ms, 3);
        j.kv_double("t_both_ms", a.overlap.t_both_ms, 3);
        j.kv_double("overlap_ratio", a.overlap.overlap_ratio, 3);
        j.kv_string("classification", overlap_to_str(a.overlap.classification));
        j.end_object();

        j.key("bandwidth");
        j.begin_object();
        j.kv_bool("executed", a.bandwidth.executed);
        j.kv_string("error", a.bandwidth.error);
        j.kv_uint("l2_cache_bytes", a.bandwidth.l2_cache_bytes);
        j.kv_uint("memory_clock_khz", a.bandwidth.memory_clock_khz);
        j.kv_uint("core_clock_khz", a.bandwidth.core_clock_khz);
        j.kv_uint("bus_width_bits", a.bandwidth.bus_width_bits);
        j.kv_uint("sm_count", a.bandwidth.sm_count);
        j.kv_uint("async_engine_count", a.bandwidth.async_engine_count);
        j.kv_double("theoretical_dram_gbps", a.bandwidth.theoretical_dram_gbps, 2);
        j.kv_bool("pcie_ok", a.bandwidth.pcie_ok);
        j.kv_uint("pcie_buffer_mib", a.bandwidth.pcie_buffer_mib);
        j.kv_double("pcie_htod_gbps", a.bandwidth.pcie_htod_gbps, 2);
        j.kv_double("pcie_dtoh_gbps", a.bandwidth.pcie_dtoh_gbps, 2);
        j.kv_bool("pageable_ok", a.bandwidth.pageable_ok);
        j.kv_double("pageable_htod_gbps", a.bandwidth.pageable_htod_gbps, 2);
        j.kv_bool("pcie_bidir_ok", a.bandwidth.pcie_bidir_ok);
        j.kv_double("pcie_bidir_gbps", a.bandwidth.pcie_bidir_gbps, 2);
        j.kv_bool("host_dram_ok", a.bandwidth.host_dram_ok);
        j.kv_double("host_dram_read_gbps", a.bandwidth.host_dram_read_gbps, 2);
        j.kv_uint("host_dram_threads", a.bandwidth.host_dram_threads);
        j.kv_bool("l2_ok", a.bandwidth.l2_ok);
        j.kv_uint("l2_buffer_kib", a.bandwidth.l2_buffer_kib);
        j.kv_double("l2_read_gbps", a.bandwidth.l2_read_gbps, 2);
        j.kv_double("l2_launch_ms", a.bandwidth.l2_launch_ms, 3);
        j.kv_bool("dram_ok", a.bandwidth.dram_ok);
        j.kv_uint("dram_buffer_mib", a.bandwidth.dram_buffer_mib);
        j.kv_double("dram_read_gbps", a.bandwidth.dram_read_gbps, 2);
        j.kv_double("dram_pct_of_peak", a.bandwidth.dram_pct_of_peak, 2);
        j.kv_double("dram_launch_ms", a.bandwidth.dram_launch_ms, 3);
        j.end_object();

        j.key("cliff_probe");
        j.begin_object();
        j.kv_bool("requested", a.cliff.requested);
        j.kv_bool("executed", a.cliff.executed);
        j.kv_bool("interrupted", a.cliff.interrupted);
        j.kv_bool("cliff_detected", a.cliff.cliff_detected);
        j.kv_string("error", a.cliff.error);
        j.kv_double("baseline_bw_gbps", a.cliff.baseline_bw_gbps, 2);
        j.kv_uint("baseline_non_local_bytes", a.cliff.baseline_non_local_bytes);
        j.kv_uint("cliff_process_alloc_mib", a.cliff.cliff_process_alloc_mib);
        j.kv_uint("cliff_total_used_mib", a.cliff.cliff_total_used_mib);
        j.kv_double("pre_cliff_gbps", a.cliff.pre_cliff_gbps, 2);
        j.kv_double("post_cliff_gbps", a.cliff.post_cliff_gbps, 2);
        j.kv_double("slowdown_factor", a.cliff.slowdown_factor, 2);
        j.kv_string("trigger_reason", a.cliff.trigger_reason);
        j.key("steps");
        j.begin_array();
        for (const auto& s : a.cliff.steps) {
            j.begin_object();
            j.kv_uint("allocated_mib", s.allocated_mib);
            j.kv_uint("non_local_mib", s.non_local_mib);
            j.kv_double("bandwidth_gbps", s.bandwidth_gbps, 2);
            j.kv_double("pct_of_baseline", s.pct_of_baseline, 2);
            j.kv_double("pct_of_peak", s.pct_of_peak, 2);
            j.kv_bool("oom", s.oom);
            j.kv_bool("spilled", s.spilled);
            j.end_object();
        }
        j.end_array();
        j.end_object();

        j.key("prescription");
        j.begin_object();
        j.kv_uint("safe_max_vram_mib", a.prescription.safe_max_vram_mib);
        j.kv_double("safe_utilization_ratio", a.prescription.safe_utilization_ratio, 3);
        j.kv_uint("nvidia_smi_illusion_mib", a.prescription.nvidia_smi_illusion_mib);
        j.key("estimates");
        j.begin_array();
        for (const auto& e : a.prescription.estimates) {
            j.begin_object();
            j.kv_uint("model_gib", e.model_gib);
            j.kv_bool("fits_safe_vram", e.fits_safe_vram);
            j.kv_double("estimated_tok_s_vram", e.estimated_tok_s_vram, 2);
            j.kv_double("estimated_tok_s_spilled", e.estimated_tok_s_spilled, 2);
            j.end_object();
        }
        j.end_array();
        j.key("warnings");
        j.begin_array();
        for (const auto& w : a.prescription.warnings) {
            j.begin_object();
            j.kv_string("code", w.code);
            j.kv_string("severity", w.severity);
            j.kv_string("message", w.message);
            j.end_object();
        }
        j.end_array();
        j.key("recommendations");
        j.begin_array();
        for (const auto& rec : a.prescription.recommendations) {
            j.value_string(rec);
        }
        j.end_array();
        j.end_object();

        j.end_object();
    }
    j.end_array();

    if (gguf && gguf->requested) {
        j.kv_bool("gguf_is_directory", gguf->is_directory);
        j.kv_uint("gguf_skipped_artifacts", gguf->skipped_artifacts);
        j.kv_string("gguf_error", gguf->error);
        j.key("gguf_models");
        j.begin_array();
        for (const auto& p : gguf->plans) {
            j.begin_object();
            j.kv_string("file_name", p.model.file_name);
            j.kv_string("display_name", p.model.display_name);
            j.kv_string("architecture", p.model.architecture);
            j.kv_string("quant_label", p.model.quant_label);
            j.kv_uint("gguf_version", p.model.gguf_version);
            j.kv_uint("shard_count", p.model.shard_count);
            j.kv_uint("block_count", p.model.block_count);
            j.kv_uint("attention_layer_count", p.model.attention_layer_count);
            j.kv_uint("recurrent_layer_count", p.model.recurrent_layer_count);
            j.kv_bool("is_moe", p.model.is_moe);
            j.kv_bool("is_hybrid_recurrent", p.model.is_hybrid_recurrent);
            j.kv_bool("is_mla", p.model.is_mla);
            j.kv_uint("total_weight_bytes", p.model.total_weight_bytes);
            j.kv_uint("active_bytes_per_token", p.model.active_bytes_per_token);
            j.kv_uint("target_ctx", p.target_ctx);
            j.kv_string("target_kv", p.target_kv);
            j.kv_uint("parallel_slots", p.parallel_slots);
            j.kv_uint("kv_cache_bytes", p.kv_cache_bytes);
            j.kv_uint("recurrent_state_bytes", p.recurrent_state_bytes);
            j.kv_uint("compute_scratch_bytes", p.compute_scratch_bytes);
            j.kv_uint("total_needed_bytes", p.total_needed_bytes);
            j.kv_uint("instant_safe_bytes", p.instant_safe_bytes);
            j.kv_uint("max_reclaimable_safe_bytes", p.max_reclaimable_safe_bytes);
            j.kv_bool("fits_instant_safe", p.fits_instant_safe);
            j.kv_bool("fits_if_reclaimed", p.fits_if_reclaimed);
            j.kv_bool("fits_with_q8_kv", p.fits_with_q8_kv);
            j.kv_bool("fits_with_q4_kv", p.fits_with_q4_kv);
            j.kv_bool("recommend_moe_cpu_experts", p.recommend_moe_cpu_experts);
            j.kv_uint("recommended_ngl", p.recommended_ngl);
            j.kv_uint("max_safe_ctx", p.max_safe_ctx);
            j.kv_string("fit_status", p.fit_status);
            j.kv_double("est_tok_s_gpu", p.est_tok_s_gpu, 2);
            j.kv_double("est_tok_s_spilled", p.est_tok_s_spilled, 2);
            j.kv_double("est_tok_s_recommended", p.est_tok_s_recommended, 2);
            j.kv_string("llama_server_cmd", p.llama_server_cmd);
            j.kv_string("ollama_hint", p.ollama_hint);
            j.key("ctx_matrix");
            j.begin_array();
            for (const auto& row : p.ctx_matrix) {
                j.begin_object();
                j.kv_uint("ctx", row.ctx);
                j.kv_uint("kv_f16_bytes", row.kv_f16_bytes);
                j.kv_uint("total_f16_bytes", row.total_f16_bytes);
                j.kv_bool("fits_f16", row.fits_f16);
                j.kv_uint("kv_q8_bytes", row.kv_q8_bytes);
                j.kv_uint("total_q8_bytes", row.total_q8_bytes);
                j.kv_bool("fits_q8", row.fits_q8);
                j.kv_uint("ngl_if_partial_f16", row.ngl_if_partial_f16);
                j.end_object();
            }
            j.end_array();
            j.end_object();
        }
        j.end_array();
    }
    j.end_object();

    std::string out = j.str();
    out.push_back('\n');
    return out;
}

} // namespace wddm_probe
