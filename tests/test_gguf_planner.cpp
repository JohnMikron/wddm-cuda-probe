#include "wddm_probe/gguf_planner.hpp"

#include <windows.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

class GgufBuilder {
public:
    void write_u8(std::uint8_t v) { buf_.push_back(v); }
    void write_u32(std::uint32_t v) { append_pod(v); }
    void write_u64(std::uint64_t v) { append_pod(v); }
    void write_str(const std::string& s) {
        write_u64(static_cast<std::uint64_t>(s.size()));
        buf_.insert(buf_.end(), s.begin(), s.end());
    }

    void write_header(std::uint32_t version, std::uint64_t n_tensors, std::uint64_t n_kv) {
        write_u32(0x46554747u); // "GGUF"
        write_u32(version);
        write_u64(n_tensors);
        write_u64(n_kv);
    }

    void kv_string(const std::string& k, const std::string& v) {
        write_str(k);
        write_u32(8u); // STRING
        write_str(v);
    }

    void kv_u32(const std::string& k, std::uint32_t v) {
        write_str(k);
        write_u32(4u); // UINT32
        write_u32(v);
    }

    void kv_u32_array(const std::string& k, const std::vector<std::uint32_t>& vals) {
        write_str(k);
        write_u32(9u); // ARRAY
        write_u32(4u); // UINT32 elem
        write_u64(static_cast<std::uint64_t>(vals.size()));
        for (auto v : vals) write_u32(v);
    }

    void tensor(const std::string& name, const std::vector<std::uint64_t>& dims, std::uint32_t ggml_type, std::uint64_t offset) {
        write_str(name);
        write_u32(static_cast<std::uint32_t>(dims.size()));
        for (auto d : dims) write_u64(d);
        write_u32(ggml_type);
        write_u64(offset);
    }

    void pad_to(std::size_t min_size) {
        if (buf_.size() < min_size) {
            buf_.resize(min_size, 0);
        }
    }

    bool save(const std::wstring& path_w) const {
        HANDLE h = CreateFileW(path_w.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        DWORD written = 0;
        const BOOL ok = buf_.empty() ? TRUE : WriteFile(h, buf_.data(), static_cast<DWORD>(buf_.size()), &written, nullptr);
        CloseHandle(h);
        return ok != FALSE && written == buf_.size();
    }

    std::vector<std::uint8_t> buf_;

private:
    template <typename T>
    void append_pod(const T& v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        buf_.insert(buf_.end(), p, p + sizeof(T));
    }
};

wddm_probe::AdapterReport make_test_adapter(std::uint64_t safe_mib, std::uint64_t max_fg_mib) {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    wddm_probe::AdapterReport a;
    a.cuda_matched = true;
    a.budget.safe_alloc_bytes = safe_mib * kMiB;
    a.budget.max_reclaimable_safe_bytes = max_fg_mib * kMiB;
    a.bandwidth.dram_read_gbps = 340.0;
    a.bandwidth.pcie_htod_gbps = 12.0;
    a.bandwidth.pageable_htod_gbps = 18.0;
    return a;
}

void test_dense_gqa_and_unicode(const std::wstring& dir) {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    // Build a 32-layer dense Qwen3 GGUF v3 with Unicode Greek + Japanese filename.
    const std::wstring path = dir + L"\\\x03B4\x03BF\x03BA\x03B9\x03BC\x03AE_\x30E2\x30C7\x30EB.gguf";
    GgufBuilder b;
    // 32 layer tensors (Q4_K: 256 elems -> 144 bytes; 256*1024*128 = 33,554,432 elems -> 18,874,368 bytes = 18 MiB each)
    // + 2 non-block tensors (Q6_K: 256*1024*64 = 16,777,216 elems -> 13,762,560 bytes each)
    b.write_header(3u, 34u, 7u);
    b.kv_string("general.architecture", "qwen3");
    b.kv_string("general.name", "Qwen3-Dense-Test");
    b.kv_u32("qwen3.block_count", 32u);
    b.kv_u32("qwen3.embedding_length", 4096u);
    b.kv_u32("qwen3.attention.head_count", 32u);
    b.kv_u32("qwen3.attention.head_count_kv", 8u);
    b.kv_u32("qwen3.context_length", 32768u);

    std::uint64_t off = 0;
    b.tensor("token_embd.weight", {4096ULL, 4096ULL}, 14u, off); off += 13762560ULL;
    b.tensor("output.weight", {4096ULL, 4096ULL}, 14u, off); off += 13762560ULL;
    for (std::uint32_t l = 0; l < 32u; ++l) {
        b.tensor("blk." + std::to_string(l) + ".attn_k.weight", {4096ULL, 8192ULL}, 12u, off);
        off += 18874368ULL; // exactly 18 MiB in Q4_K (33554432 / 256 * 144)
    }
    check(b.save(path), "saved Unicode dense GGUF v3 fixture");

    const auto m = wddm_probe::parse_gguf_file(path);
    check(m.ok, "parsed Unicode dense GGUF v3 cleanly");
    check(m.architecture == "qwen3", "arch == qwen3");
    check(m.block_count == 32u, "block_count == 32");
    check(m.attention_layer_count == 32u && m.recurrent_layer_count == 0u, "all 32 layers are attention");
    check(m.quant_label == "Q4_K", "dominant quant == Q4_K");
    const std::uint64_t expected_weights = 32ULL * 18874368ULL + 2ULL * 13762560ULL;
    check(m.total_weight_bytes == expected_weights, "exact dense weight byte sum");

    // KV @ ctx=8192, f16: 32 layers * 8 kv_heads * (128+128) * 2 bytes * 8192 = 1,073,741,824 bytes (1024 MiB)
    const std::uint64_t kv_f16 = wddm_probe::compute_gguf_kv_bytes(m, 8192u, "f16", 1u);
    const std::uint64_t kv_q8 = wddm_probe::compute_gguf_kv_bytes(m, 8192u, "q8_0", 1u);
    const std::uint64_t kv_q4 = wddm_probe::compute_gguf_kv_bytes(m, 8192u, "q4_0", 1u);
    check(kv_f16 == 1024ULL * kMiB, "exact FP16 KV == 1024 MiB");
    check(kv_q8 == 544ULL * kMiB, "exact Q8_0 KV == 544 MiB");
    check(kv_q4 == 288ULL * kMiB, "exact Q4_0 KV == 288 MiB");

    // Test exact partial -ngl = 20/32 (zero off-by-one!):
    // scratch = clamp(160 + 4096*64KiB/MiB = 160+256 = 416 MiB)
    // fixed_gpu = 1024 (kv) + 416 (scratch) + 13762560 (half of non_block = 13.125 MiB)
    // 20 layers = 20 * 18 MiB = 360 MiB -> total ~ 1813.125 MiB; set safe ceiling = 1815 MiB (< 21 layers = 1831.125 MiB)
    const auto adapter_partial = make_test_adapter(1815ULL, 1815ULL);
    const auto plan = wddm_probe::plan_gguf_for_adapter(m, adapter_partial, 8192u, "f16", 1u);
    check(plan.fit_status == "NEEDS_Q8_KV" || plan.fit_status == "PARTIAL_NGL", "partial ceiling triggers non-full-FP16 plan");
    // Check with ctx=8192, kv=q4_0 where safe ceiling fits 20 layers:
    // fixed_gpu = 288 (kv_q4) + 416 (scratch) + 13.125 = 717.125 MiB + 20*18 = 1077.125 MiB; 21 layers = 1095.125 MiB
    const auto adapter_20 = make_test_adapter(1080ULL, 1080ULL);
    const auto plan20 = wddm_probe::plan_gguf_for_adapter(m, adapter_20, 8192u, "q4_0", 1u);
    check(plan20.fit_status == "PARTIAL_NGL", "partial status for 20-layer budget");
    check(plan20.recommended_ngl == 20u, "exact zero-off-by-one partial -ngl == 20/32");

    // Full fit & max_safe_ctx check
    const auto adapter_big = make_test_adapter(4096ULL, 4096ULL);
    const auto plan_big = wddm_probe::plan_gguf_for_adapter(m, adapter_big, 8192u, "f16", 1u);
    check(plan_big.fit_status == "FITS_100_GPU", "big adapter fits 100% GPU");
    check(plan_big.max_safe_ctx >= 16384u, "max_safe_ctx >= 16384 on 4 GiB ceiling");
}

void test_moe_planner(const std::wstring& dir) {
    const std::wstring path = dir + L"\\moe_test.gguf";
    GgufBuilder b;
    b.write_header(3u, 8u, 8u);
    b.kv_string("general.architecture", "qwen3moe");
    b.kv_u32("qwen3moe.block_count", 4u);
    b.kv_u32("qwen3moe.embedding_length", 2048u);
    b.kv_u32("qwen3moe.attention.head_count", 16u);
    b.kv_u32("qwen3moe.attention.head_count_kv", 4u);
    b.kv_u32("qwen3moe.expert_count", 64u);
    b.kv_u32("qwen3moe.expert_used_count", 4u);
    b.kv_u32("qwen3moe.context_length", 32768u);

    std::uint64_t off = 0;
    for (std::uint32_t l = 0; l < 4u; ++l) {
        // Small shared attention tensor (Q4_K: 4 MiB) + huge routed experts tensor (Q4_K: 512 MiB each = 2048 MiB total)
        b.tensor("blk." + std::to_string(l) + ".attn_k.weight", {256ULL, 29127ULL}, 12u, off); off += 4194288ULL;
        b.tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight", {256ULL, 3728270ULL}, 12u, off); off += 536870880ULL;
    }
    check(b.save(path), "saved MoE GGUF fixture");

    const auto m = wddm_probe::parse_gguf_file(path);
    check(m.ok && m.is_moe, "parsed MoE model");
    check(m.active_bytes_per_token * 4ULL < m.total_weight_bytes, "MoE active_bytes_per_token < 25% of total weights");

    // Ceiling = 1024 MiB: total weights (~2064 MiB) don't fit, but non-expert + KV + scratch (~360 MiB) fit!
    const auto adapter = make_test_adapter(1024ULL, 1024ULL);
    const auto plan = wddm_probe::plan_gguf_for_adapter(m, adapter, 8192u, "f16", 1u);
    check(plan.recommend_moe_cpu_experts, "MoE recommends CPU expert offload");
    check(plan.fit_status == "MOE_CPU_EXPERTS", "MoE fit_status == MOE_CPU_EXPERTS");
    check(plan.llama_server_cmd.find("-ot \".ffn_.*_exps.=CPU\"") != std::string::npos,
          "MoE llama-server command includes -ot expert offload");
}

void test_hybrid_and_mla(const std::wstring& dir) {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    // Hybrid qwen35: 4 layers with head_count_kv array [8, 0, 0, 8] -> 2 attn + 2 recurrent!
    {
        const std::wstring path = dir + L"\\hybrid_qwen35.gguf";
        GgufBuilder b;
        b.write_header(3u, 4u, 6u);
        b.kv_string("general.architecture", "qwen35");
        b.kv_u32("qwen35.block_count", 4u);
        b.kv_u32("qwen35.embedding_length", 2048u);
        b.kv_u32("qwen35.attention.head_count", 16u);
        b.kv_u32_array("qwen35.attention.head_count_kv", {8u, 0u, 0u, 8u});
        b.kv_u32("qwen35.attention.key_length", 128u);

        b.tensor("blk.0.attn_k.weight", {256ULL, 256ULL}, 12u, 0);
        b.tensor("blk.1.ssm_in.weight", {256ULL, 256ULL}, 12u, 4096);
        b.tensor("blk.2.ssm_in.weight", {256ULL, 256ULL}, 12u, 8192);
        b.tensor("blk.3.attn_k.weight", {256ULL, 256ULL}, 12u, 12288);
        check(b.save(path), "saved hybrid qwen35 fixture");

        const auto m = wddm_probe::parse_gguf_file(path);
        check(m.ok && m.is_hybrid_recurrent, "hybrid qwen35 detected");
        check(m.attention_layer_count == 2u && m.recurrent_layer_count == 2u, "hybrid 2 attn + 2 recurrent layers");
        std::uint64_t rec = 0;
        // 2 attn layers * 8 kv_heads * 256 * 2 * 8192 = 64 MiB KV, + 2*4 MiB = 8 MiB recurrent state
        const std::uint64_t kv = wddm_probe::compute_gguf_kv_bytes(m, 8192u, "f16", 1u, &rec);
        check(kv == 64ULL * kMiB, "hybrid KV scales ONLY with the 2 attention layers (64 MiB)");
        check(rec == 8ULL * kMiB, "hybrid recurrent state == 8 MiB");
    }

    // DeepSeek MLA: kv_lora_rank=512, qk_rope_head_dim=64, 4 layers
    {
        const std::wstring path = dir + L"\\deepseek_mla.gguf";
        GgufBuilder b;
        b.write_header(3u, 4u, 6u);
        b.kv_string("general.architecture", "deepseek2");
        b.kv_u32("deepseek2.block_count", 4u);
        b.kv_u32("deepseek2.embedding_length", 4096u);
        b.kv_u32("deepseek2.attention.head_count", 32u);
        b.kv_u32("deepseek2.attention.kv_lora_rank", 512u);
        b.kv_u32("deepseek2.attention.qk_rope_head_dim", 64u);

        for (std::uint32_t l = 0; l < 4u; ++l) {
            b.tensor("blk." + std::to_string(l) + ".attn_kv_a_mqa.weight", {256ULL, 256ULL}, 12u, l * 4096ULL);
        }
        check(b.save(path), "saved DeepSeek MLA fixture");

        const auto m = wddm_probe::parse_gguf_file(path);
        check(m.ok && m.is_mla, "DeepSeek MLA detected");
        // 4 layers * (512 + 64) * 2 bytes * 8192 = 37,748,736 bytes (36 MiB)
        const std::uint64_t kv = wddm_probe::compute_gguf_kv_bytes(m, 8192u, "f16", 1u);
        check(kv == 36ULL * kMiB, "MLA KV scales with latent rank (36 MiB)");
    }
}

void test_splits_hardlinks_and_ollama_blob(const std::wstring& dir) {
    const std::wstring scan_dir = dir + L"\\scan_test";
    std::filesystem::create_directories(scan_dir);

    // 2-shard split GGUF v2
    const std::wstring s1 = scan_dir + L"\\my-split-00001-of-00002.gguf";
    const std::wstring s2 = scan_dir + L"\\my-split-00002-of-00002.gguf";
    {
        GgufBuilder b1;
        b1.write_header(2u, 1u, 4u);
        b1.kv_string("general.architecture", "llama");
        b1.kv_u32("llama.block_count", 2u);
        b1.kv_u32("llama.embedding_length", 1024u);
        b1.kv_u32("llama.attention.head_count", 8u);
        b1.tensor("blk.0.attn_k.weight", {256ULL, 1024ULL}, 12u, 0); // 147,456 bytes
        check(b1.save(s1), "saved split shard 1");

        GgufBuilder b2;
        b2.write_header(2u, 1u, 1u);
        b2.kv_u32("general.alignment", 32u);
        b2.tensor("blk.1.attn_k.weight", {256ULL, 1024ULL}, 12u, 0); // 147,456 bytes
        check(b2.save(s2), "saved split shard 2");
    }

    // Hardlink duplicate of shard 1 (must be deduplicated!)
    const std::wstring hl = scan_dir + L"\\hardlink-copy.gguf";
    const BOOL hl_ok = CreateHardLinkW(hl.c_str(), s1.c_str(), nullptr);

    // Extensionless Ollama sha256-* blob (>= 1 MiB)
    const std::wstring blob = scan_dir + L"\\sha256-deadbeef0123456789abcdef";
    {
        GgufBuilder bb;
        bb.write_header(3u, 1u, 5u);
        bb.kv_string("general.architecture", "llama");
        bb.kv_string("general.name", "Ollama-Blob-Model");
        bb.kv_u32("llama.block_count", 1u);
        bb.kv_u32("llama.embedding_length", 1024u);
        bb.kv_u32("llama.attention.head_count", 8u);
        bb.tensor("blk.0.attn_k.weight", {256ULL, 1024ULL}, 12u, 0);
        bb.pad_to(1024u * 1024u + 64u); // >= 1 MiB
        check(bb.save(blob), "saved extensionless Ollama blob");
    }

    const auto sp_meta = wddm_probe::parse_gguf_file(s1);
    check(sp_meta.ok && sp_meta.shard_count == 2u, "2 split shards aggregated");
    check(sp_meta.total_weight_bytes == 2ULL * 147456ULL, "exact combined 2-shard weight sum");

    const auto adapter = make_test_adapter(8192ULL, 8192ULL);
    bool is_dir = false;
    std::string err;
    const auto plans = wddm_probe::plan_gguf_path(scan_dir, adapter, 8192u, "f16", 1u, is_dir, err);
    check(is_dir, "directory scan detected directory");
    const std::size_t expected_count = hl_ok ? 2u : 2u; // split model (1) + ollama blob (1); hardlink deduped
    check(plans.size() == expected_count, "directory scan found exactly 2 deduplicated models (split + Ollama blob)");

    bool found_blob_name = false;
    for (const auto& p : plans) {
        if (p.model.display_name.find("Ollama-Blob-Model") != std::string::npos) {
            found_blob_name = true;
        }
    }
    check(found_blob_name, "Ollama sha256 blob uses general.name as display label");
}

void test_adversarial_fuzz_cases(const std::wstring& dir) {
    // 1. 0-byte file
    {
        GgufBuilder b;
        const std::wstring p = dir + L"\\fuzz_empty.gguf";
        check(b.save(p), "saved fuzz 1");
        check(!wddm_probe::parse_gguf_file(p).ok, "fuzz 1 (0-byte) rejected cleanly");
    }
    // 2. Non-GGUF text file
    {
        GgufBuilder b;
        const std::string txt = "Hello world, definitely not a GGUF binary header!";
        b.buf_.assign(txt.begin(), txt.end());
        const std::wstring p = dir + L"\\fuzz_text.gguf";
        check(b.save(p), "saved fuzz 2");
        check(!wddm_probe::parse_gguf_file(p).ok, "fuzz 2 (non-GGUF text) rejected cleanly");
    }
    // 3. Unsupported GGUF version (v1 and v99)
    {
        GgufBuilder b1, b99;
        b1.write_header(1u, 0u, 0u);
        b99.write_header(99u, 0u, 0u);
        const std::wstring p1 = dir + L"\\fuzz_v1.gguf";
        const std::wstring p99 = dir + L"\\fuzz_v99.gguf";
        check(b1.save(p1) && b99.save(p99), "saved fuzz 3");
        check(!wddm_probe::parse_gguf_file(p1).ok, "fuzz 3a (v1) rejected cleanly");
        check(!wddm_probe::parse_gguf_file(p99).ok, "fuzz 3b (v99) rejected cleanly");
    }
    // 4. Truncated mid-header
    {
        GgufBuilder b;
        b.write_u32(0x46554747u);
        b.write_u32(3u);
        b.write_u32(1u); // truncated!
        const std::wstring p = dir + L"\\fuzz_trunc.gguf";
        check(b.save(p), "saved fuzz 4");
        check(!wddm_probe::parse_gguf_file(p).ok, "fuzz 4 (truncated) rejected cleanly");
    }
    // 5. n_kv = 0xFFFFFFFFFFFFFFFF
    {
        GgufBuilder b;
        b.write_header(3u, 0u, 0xFFFFFFFFFFFFFFFFULL);
        const std::wstring p = dir + L"\\fuzz_max_kv.gguf";
        check(b.save(p), "saved fuzz 5");
        check(!wddm_probe::parse_gguf_file(p).ok, "fuzz 5 (max n_kv) rejected cleanly");
    }
    // 6. n_tensors = 0xFFFFFFFFFFFFFFFF
    {
        GgufBuilder b;
        b.write_header(3u, 0xFFFFFFFFFFFFFFFFULL, 0u);
        const std::wstring p = dir + L"\\fuzz_max_tensors.gguf";
        check(b.save(p), "saved fuzz 6");
        check(!wddm_probe::parse_gguf_file(p).ok, "fuzz 6 (max n_tensors) rejected cleanly");
    }
    // 7. string_len = 0x7FFFFFFFFFFFFFFF
    {
        GgufBuilder b;
        b.write_header(3u, 0u, 1u);
        b.write_u64(0x7FFFFFFFFFFFFFFFULL);
        const std::wstring p = dir + L"\\fuzz_huge_str.gguf";
        check(b.save(p), "saved fuzz 7");
        check(!wddm_probe::parse_gguf_file(p).ok, "fuzz 7 (huge string_len) rejected cleanly");
    }
    // 8. 64-bit multiplication overflow in tensor dims [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF, 0xFFFF]
    {
        GgufBuilder b;
        b.write_header(3u, 1u, 0u);
        b.tensor("blk.0.overflow.weight", {0xFFFFFFFFULL, 0xFFFFFFFFULL, 0xFFFFULL, 0xFFFFULL}, 0u, 0u);
        const std::wstring p = dir + L"\\fuzz_dim_overflow.gguf";
        check(b.save(p), "saved fuzz 8");
        check(!wddm_probe::parse_gguf_file(p).ok, "fuzz 8 (64-bit dim overflow) rejected cleanly");
    }
}

} // namespace

int main() {
    wchar_t tmp_root[MAX_PATH]{};
    GetTempPathW(MAX_PATH, tmp_root);
    const std::wstring work_dir =
        std::wstring(tmp_root) + L"wddm_probe_gguf_test_" + std::to_wstring(GetCurrentProcessId());
    std::filesystem::create_directories(work_dir);

    test_dense_gqa_and_unicode(work_dir);
    test_moe_planner(work_dir);
    test_hybrid_and_mla(work_dir);
    test_splits_hardlinks_and_ollama_blob(work_dir);
    test_adversarial_fuzz_cases(work_dir);

    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);

    if (g_failures > 0) {
        std::cerr << g_failures << " GGUF planner assertion(s) failed.\n";
        return 1;
    }
    std::cout << "test_gguf_planner: ALL PASSED\n";
    return 0;
}
