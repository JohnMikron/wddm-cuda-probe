#pragma once

#include "wddm_probe/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace wddm_probe {

struct GgufModelMetadata {
    bool ok = false;
    std::string error;
    std::string file_name;        // Basename only (OpSec privacy)
    std::string display_name;     // general.name (or basename)
    std::string architecture;     // general.architecture (e.g. "qwen3", "qwen3moe", "qwen35", "deepseek2")
    std::string quant_label;      // Dominant tensor quant (e.g. "Q4_K", "Q6_K", "I2_S")
    std::uint32_t gguf_version = 0;
    std::uint32_t shard_count = 1;
    std::uint64_t total_file_bytes = 0;

    std::uint32_t block_count = 0;
    std::uint32_t embedding_length = 0;
    std::uint32_t head_count = 0;
    std::uint32_t head_count_kv_default = 0;
    std::vector<std::uint32_t> head_count_kv_per_layer;
    std::uint32_t key_length = 0;
    std::uint32_t value_length = 0;
    std::uint32_t key_length_swa = 0;
    std::uint32_t value_length_swa = 0;
    std::uint32_t context_length_max = 0;
    std::uint32_t sliding_window = 0;
    std::uint32_t shared_kv_layers = 0;
    std::uint32_t full_attention_interval = 0;
    std::vector<std::uint8_t> sliding_window_pattern;
    std::vector<std::uint8_t> is_recurrent_layer;

    // SSM / Gated-DeltaNet state dimensions
    std::uint32_t ssm_inner_size = 0;
    std::uint32_t ssm_state_size = 0;
    std::uint32_t ssm_conv_kernel = 0;

    // DeepSeek MLA
    std::uint32_t kv_lora_rank = 0;
    std::uint32_t qk_rope_head_dim = 0;

    // MoE
    std::uint32_t expert_count = 0;
    std::uint32_t expert_used_count = 0;

    // Hybrid / Recurrent / Attention / Artifact classification
    std::uint32_t attention_layer_count = 0;
    std::uint32_t recurrent_layer_count = 0;
    bool is_moe = false;
    bool is_hybrid_recurrent = false;
    bool is_mla = false;
    bool is_vision_mmproj = false;
    bool is_non_llm_artifact = false;
    bool used_file_size_fallback = false;

    // Exact byte breakdown from tensor headers
    std::uint64_t total_weight_bytes = 0;
    std::uint64_t non_block_bytes = 0;
    std::uint64_t multimodal_tower_bytes = 0;
    std::uint64_t total_routed_expert_bytes = 0;
    std::uint64_t active_bytes_per_token = 0;
    std::vector<std::uint64_t> layer_bytes;
    std::vector<std::uint64_t> layer_routed_expert_bytes;
};

struct GgufContextMatrixRow {
    std::uint32_t ctx = 0;
    std::uint64_t kv_f16_bytes = 0;
    std::uint64_t total_f16_bytes = 0;
    bool fits_f16 = false;
    std::uint64_t kv_q8_bytes = 0;
    std::uint64_t total_q8_bytes = 0;
    bool fits_q8 = false;
    std::uint32_t ngl_if_partial_f16 = 0;
};

struct GgufPlanReport {
    GgufModelMetadata model;
    std::uint32_t target_ctx = 8192;
    std::string target_kv = "f16";
    std::uint32_t parallel_slots = 1;

    std::uint64_t kv_cache_bytes = 0;
    std::uint64_t recurrent_state_bytes = 0;
    std::uint64_t compute_scratch_bytes = 0;
    std::uint64_t total_needed_bytes = 0;

    std::uint64_t instant_safe_bytes = 0;
    std::uint64_t max_reclaimable_safe_bytes = 0;

    bool fits_instant_safe = false;
    bool fits_if_reclaimed = false;
    bool fits_with_q8_kv = false;
    bool fits_with_q4_kv = false;
    bool recommend_moe_cpu_experts = false;
    std::uint64_t moe_non_expert_gpu_bytes = 0;

    std::uint32_t recommended_ngl = 0;
    std::uint32_t max_safe_ctx = 0;
    std::string fit_status; // "FITS_100_GPU", "FITS_IF_RECLAIMED", "NEEDS_Q8_KV", "MOE_CPU_EXPERTS", "PARTIAL_NGL"

    double est_tok_s_gpu = 0.0;
    double est_tok_s_spilled = 0.0;
    double est_tok_s_recommended = 0.0;

    std::string llama_server_cmd;
    std::string ollama_hint;
    std::vector<GgufContextMatrixRow> ctx_matrix;
};

struct GgufSessionPlan {
    bool requested = false;
    bool is_directory = false;
    std::uint32_t skipped_artifacts = 0;
    std::string error;
    std::vector<GgufPlanReport> plans;
};

// Parse a single GGUF v2/v3 file (auto-aggregates sibling split shards *-00001-of-0000N.gguf).
GgufModelMetadata parse_gguf_file(const std::wstring& path_w);

// Compute exact KV cache + recurrent state bytes for a parsed model.
std::uint64_t compute_gguf_kv_bytes(const GgufModelMetadata& m,
                                    std::uint32_t ctx,
                                    const std::string& kv_type,
                                    std::uint32_t parallel_slots,
                                    std::uint64_t* out_recurrent_bytes = nullptr) noexcept;

// Build a full Zero-Spill execution plan intersecting model metadata with live GPU telemetry.
GgufPlanReport plan_gguf_for_adapter(const GgufModelMetadata& model,
                                     const AdapterReport& adapter,
                                     std::uint32_t target_ctx,
                                     const std::string& target_kv,
                                     std::uint32_t parallel_slots);

// Inspect either a single GGUF file or scan a directory (depth <= 4, hardlink dedup, Ollama blobs).
std::vector<GgufPlanReport> plan_gguf_path(const std::wstring& path_w,
                                           const AdapterReport& adapter,
                                           std::uint32_t target_ctx,
                                           const std::string& target_kv,
                                           std::uint32_t parallel_slots,
                                           bool& out_is_directory,
                                           std::string& out_error,
                                           std::uint32_t* out_skipped_artifacts = nullptr);

} // namespace wddm_probe
