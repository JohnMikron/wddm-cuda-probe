#include "wddm_probe/gguf_planner.hpp"

#include "wddm_probe/nvml_dyn.hpp"

#include <windows.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace wddm_probe {

namespace {

constexpr std::uint64_t kKiB = 1024ULL;
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian
constexpr std::uint64_t kMaxTensors = 1000000ULL;
constexpr std::uint64_t kMaxKvEntries = 100000ULL;
constexpr std::uint64_t kMaxKeyLen = 4096ULL;
constexpr std::uint64_t kMaxArrayCount = 50000000ULL;

bool checked_mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > (std::numeric_limits<std::uint64_t>::max)() / b) {
        return false;
    }
    out = a * b;
    return true;
}

bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a > (std::numeric_limits<std::uint64_t>::max)() - b) {
        return false;
    }
    out = a + b;
    return true;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool ends_with_ci(const std::wstring& s, const std::wstring& suffix) {
    if (s.size() < suffix.size()) return false;
    const std::size_t off = s.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if (towlower(s[off + i]) != towlower(suffix[i])) {
            return false;
        }
    }
    return true;
}

bool starts_with(const std::string& s, const char* prefix) noexcept {
    return s.rfind(prefix, 0) == 0;
}

bool is_multimodal_tensor(const std::string& tname) noexcept {
    return starts_with(tname, "v.") ||
           starts_with(tname, "a.") ||
           starts_with(tname, "mm.") ||
           starts_with(tname, "vision.") ||
           starts_with(tname, "audio.");
}

struct GgmlTypeSpec {
    std::uint32_t block_size;
    std::uint32_t type_size;
    const char* name;
};

bool lookup_ggml_type(std::uint32_t type_id, GgmlTypeSpec& out) noexcept {
    switch (type_id) {
        case 0:  out = {1, 4, "F32"}; return true;
        case 1:  out = {1, 2, "F16"}; return true;
        case 2:  out = {32, 18, "Q4_0"}; return true;
        case 3:  out = {32, 20, "Q4_1"}; return true;
        case 6:  out = {32, 22, "Q5_0"}; return true;
        case 7:  out = {32, 24, "Q5_1"}; return true;
        case 8:  out = {32, 34, "Q8_0"}; return true;
        case 9:  out = {32, 36, "Q8_1"}; return true;
        case 10: out = {256, 84, "Q2_K"}; return true;
        case 11: out = {256, 110, "Q3_K"}; return true;
        case 12: out = {256, 144, "Q4_K"}; return true;
        case 13: out = {256, 176, "Q5_K"}; return true;
        case 14: out = {256, 210, "Q6_K"}; return true;
        case 15: out = {256, 292, "Q8_K"}; return true;
        case 16: out = {256, 66, "IQ2_XXS"}; return true;
        case 17: out = {256, 74, "IQ2_XS"}; return true;
        case 18: out = {256, 98, "IQ3_XXS"}; return true;
        case 19: out = {256, 50, "IQ1_S"}; return true;
        case 20: out = {32, 18, "IQ4_NL"}; return true;
        case 21: out = {256, 110, "IQ3_S"}; return true;
        case 22: out = {256, 82, "IQ2_S"}; return true;
        case 23: out = {256, 136, "IQ4_XS"}; return true;
        case 24: out = {1, 1, "I8"}; return true;
        case 25: out = {1, 2, "I16"}; return true;
        case 26: out = {1, 4, "I32"}; return true;
        case 27: out = {1, 8, "I64"}; return true;
        case 28: out = {1, 8, "F64"}; return true;
        case 29: out = {256, 56, "IQ1_M"}; return true;
        case 30: out = {1, 2, "BF16"}; return true;
        case 34: out = {256, 54, "TQ1_0"}; return true;
        case 35: out = {256, 66, "TQ2_0"}; return true;
        case 36: out = {4, 1, "I2_S"}; return true;
        case 39: out = {32, 17, "MXFP4"}; return true;
        default: return false;
    }
}

const char* map_llama_file_type(std::uint32_t ftype) noexcept {
    switch (ftype) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 7:  return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        case 36: return "TQ1_0";
        case 37: return "TQ2_0";
        case 38: return "MXFP4";
        case 40: return "I2_S";
        default: return nullptr;
    }
}

std::uint64_t gguf_scalar_size(std::uint32_t vtype) noexcept {
    switch (vtype) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

class BufferedWinFile {
public:
    BufferedWinFile() = default;
    ~BufferedWinFile() { close(); }
    BufferedWinFile(const BufferedWinFile&) = delete;
    BufferedWinFile& operator=(const BufferedWinFile&) = delete;

    bool open(const std::wstring& path) {
        close();
        HANDLE h = CreateFileW(
            path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
            CloseHandle(h);
            return false;
        }
        h_ = h;
        size_ = static_cast<std::uint64_t>(sz.QuadPart);
        pos_ = 0;
        buf_off_ = 0;
        buf_len_ = 0;
        return true;
    }

    void close() noexcept {
        if (h_ != INVALID_HANDLE_VALUE) {
            CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
    }

    std::uint64_t size() const noexcept { return size_; }
    std::uint64_t pos() const noexcept { return pos_; }
    std::uint64_t remaining() const noexcept { return size_ > pos_ ? (size_ - pos_) : 0ULL; }

    bool read_exact(void* dst, std::size_t n) {
        if (n == 0) return true;
        if (n > remaining()) return false;
        auto* out = static_cast<std::uint8_t*>(dst);
        std::size_t left = n;

        while (left > 0) {
            const std::size_t avail = buf_len_ - buf_off_;
            if (avail > 0) {
                const std::size_t take = std::min(avail, left);
                std::memcpy(out, buf_.data() + buf_off_, take);
                buf_off_ += take;
                out += take;
                left -= take;
                pos_ += take;
            } else if (left >= buf_.size()) {
                DWORD got = 0;
                const DWORD to_read = static_cast<DWORD>(std::min<std::size_t>(left, 1024u * 1024u));
                if (!ReadFile(h_, out, to_read, &got, nullptr) || got == 0) {
                    return false;
                }
                out += got;
                left -= got;
                pos_ += got;
            } else {
                DWORD got = 0;
                if (!ReadFile(h_, buf_.data(), static_cast<DWORD>(buf_.size()), &got, nullptr) || got == 0) {
                    return false;
                }
                buf_off_ = 0;
                buf_len_ = got;
            }
        }
        return true;
    }

    bool skip_exact(std::uint64_t n) {
        if (n == 0) return true;
        if (n > remaining()) return false;
        const std::size_t avail = buf_len_ - buf_off_;
        if (n <= avail) {
            buf_off_ += static_cast<std::size_t>(n);
            pos_ += n;
            return true;
        }
        const std::uint64_t target = pos_ + n;
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(target);
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) {
            return false;
        }
        pos_ = target;
        buf_off_ = 0;
        buf_len_ = 0;
        return true;
    }

    template <typename T>
    bool read_pod(T& out) {
        return read_exact(&out, sizeof(T));
    }

    bool read_string(std::string& out, std::uint64_t max_len) {
        std::uint64_t len = 0;
        if (!read_pod(len)) return false;
        if (len > max_len || len > remaining()) return false;
        out.resize(static_cast<std::size_t>(len));
        if (len > 0 && !read_exact(out.data(), static_cast<std::size_t>(len))) {
            return false;
        }
        return true;
    }

    bool skip_string() {
        std::uint64_t len = 0;
        if (!read_pod(len)) return false;
        return skip_exact(len);
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    std::uint64_t size_ = 0;
    std::uint64_t pos_ = 0;
    std::array<std::uint8_t, 65536> buf_{};
    std::size_t buf_off_ = 0;
    std::size_t buf_len_ = 0;
};

bool skip_gguf_value(BufferedWinFile& f, std::uint32_t vtype, int depth = 0) {
    if (depth > 4) return false;
    if (vtype == 8u) {
        return f.skip_string();
    }
    if (vtype == 9u) {
        std::uint32_t elem_type = 0;
        std::uint64_t count = 0;
        if (!f.read_pod(elem_type) || !f.read_pod(count)) return false;
        if (count > kMaxArrayCount) return false;
        const std::uint64_t fixed = gguf_scalar_size(elem_type);
        if (fixed > 0) {
            std::uint64_t total_skip = 0;
            if (!checked_mul_u64(count, fixed, total_skip)) return false;
            return f.skip_exact(total_skip);
        }
        for (std::uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(f, elem_type, depth + 1)) return false;
        }
        return true;
    }
    const std::uint64_t fixed = gguf_scalar_size(vtype);
    if (fixed == 0) return false;
    return f.skip_exact(fixed);
}

bool read_uint_scalar(BufferedWinFile& f, std::uint32_t vtype, std::uint32_t& out) {
    switch (vtype) {
        case 0: { std::uint8_t v = 0; if (!f.read_pod(v)) return false; out = v; return true; }
        case 1: { std::int8_t v = 0; if (!f.read_pod(v)) return false; out = v > 0 ? static_cast<std::uint32_t>(v) : 0u; return true; }
        case 2: { std::uint16_t v = 0; if (!f.read_pod(v)) return false; out = v; return true; }
        case 3: { std::int16_t v = 0; if (!f.read_pod(v)) return false; out = v > 0 ? static_cast<std::uint32_t>(v) : 0u; return true; }
        case 4: { std::uint32_t v = 0; if (!f.read_pod(v)) return false; out = v; return true; }
        case 5: { std::int32_t v = 0; if (!f.read_pod(v)) return false; out = v > 0 ? static_cast<std::uint32_t>(v) : 0u; return true; }
        case 7: { std::uint8_t v = 0; if (!f.read_pod(v)) return false; out = v ? 1u : 0u; return true; }
        case 10: { std::uint64_t v = 0; if (!f.read_pod(v)) return false; out = static_cast<std::uint32_t>(std::min<std::uint64_t>(v, 0xFFFFFFFFULL)); return true; }
        case 11: { std::int64_t v = 0; if (!f.read_pod(v)) return false; out = v > 0 ? static_cast<std::uint32_t>(std::min<std::int64_t>(v, 0xFFFFFFFFLL)) : 0u; return true; }
        default: return false;
    }
}

bool parse_blk_index(const std::string& name, std::uint32_t& out_layer) {
    if (name.rfind("blk.", 0) != 0) {
        return false;
    }
    std::size_t i = 4;
    if (i >= name.size() || !std::isdigit(static_cast<unsigned char>(name[i]))) {
        return false;
    }
    std::uint32_t val = 0;
    while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
        val = val * 10u + static_cast<std::uint32_t>(name[i] - '0');
        if (val > 4096u) return false;
        ++i;
    }
    if (i >= name.size() || name[i] != '.') {
        return false;
    }
    out_layer = val;
    return true;
}

struct SplitShardInfo {
    bool is_split = false;
    std::uint32_t index = 1;
    std::uint32_t count = 1;
    std::wstring prefix;
};

SplitShardInfo detect_split_shard(const std::wstring& path_w) {
    SplitShardInfo info;
    if (path_w.size() <= 20 || !ends_with_ci(path_w, L".gguf")) {
        return info;
    }
    const std::wstring tail = path_w.substr(path_w.size() - 20);
    unsigned int idx = 0;
    unsigned int cnt = 0;
    if (swscanf_s(tail.c_str(), L"-%5u-of-%5u.", &idx, &cnt) == 2 &&
        idx >= 1u && cnt >= 2u && cnt <= 256u && idx <= cnt) {
        info.is_split = true;
        info.index = idx;
        info.count = cnt;
        info.prefix = path_w.substr(0, path_w.size() - 20);
    }
    return info;
}

struct RawShardResult {
    bool ok = false;
    bool is_non_llm_artifact = false;
    std::string error;
    std::uint32_t version = 0;
    std::uint32_t alignment = 32;
    std::uint32_t split_count_kv = 0;
    std::uint64_t n_tensors = 0;
    std::uint64_t file_size = 0;
    std::uint64_t data_offset = 0;
    bool has_unknown_type = false;

    std::string architecture;
    std::string general_type;
    std::string general_name;
    std::string general_base_model_name;
    std::string general_basename;
    std::string general_size_label;
    std::optional<std::uint32_t> general_file_type;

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
    std::uint32_t ssm_inner_size = 0;
    std::uint32_t ssm_state_size = 0;
    std::uint32_t ssm_conv_kernel = 0;
    std::uint32_t kv_lora_rank = 0;
    std::uint32_t qk_rope_head_dim = 0;
    std::uint32_t expert_count = 0;
    std::uint32_t expert_used_count = 0;

    std::uint64_t known_tensor_bytes = 0;
    std::uint64_t non_block_bytes = 0;
    std::uint64_t multimodal_tower_bytes = 0;
    std::uint64_t routed_expert_bytes = 0;
    std::map<std::uint32_t, std::uint64_t> layer_bytes;
    std::map<std::uint32_t, std::uint64_t> layer_expert_bytes;
    std::set<std::uint32_t> attn_k_layers;
    std::set<std::uint32_t> recurrent_layers;
    std::map<std::string, std::uint64_t> quant_bytes;
    std::map<std::string, std::uint64_t> blk_quant_bytes;
};

RawShardResult parse_single_shard(const std::wstring& path_w, bool parse_kv_metadata) {
    RawShardResult r;
    BufferedWinFile f;
    if (!f.open(path_w)) {
        r.error = "Unable to open GGUF file";
        return r;
    }
    r.file_size = f.size();
    if (r.file_size < 24ULL) {
        r.error = "File too small to be valid GGUF";
        return r;
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    std::uint64_t n_tensors = 0;
    std::uint64_t n_kv = 0;
    if (!f.read_pod(magic) || !f.read_pod(version) || !f.read_pod(n_tensors) || !f.read_pod(n_kv)) {
        r.error = "Truncated GGUF header";
        return r;
    }
    if (magic != kGgufMagic) {
        r.error = "Invalid GGUF magic bytes";
        return r;
    }
    if (version != 2u && version != 3u) {
        r.error = "Unsupported GGUF version " + std::to_string(version);
        return r;
    }
    if (n_tensors > kMaxTensors || n_kv > kMaxKvEntries) {
        r.error = "GGUF header counts exceed safety bounds";
        return r;
    }
    r.version = version;
    r.n_tensors = n_tensors;

    std::map<std::string, std::uint32_t> scalar_kvs;
    std::map<std::string, std::vector<std::uint32_t>> array_kvs;
    std::map<std::string, std::vector<std::uint8_t>> bool_array_kvs;

    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        std::uint32_t vtype = 0;
        if (!f.read_string(key, kMaxKeyLen) || !f.read_pod(vtype)) {
            r.error = "Corrupt GGUF metadata key/value header";
            return r;
        }

        if (!parse_kv_metadata) {
            if (key == "general.alignment") {
                std::uint32_t al = 32;
                if (read_uint_scalar(f, vtype, al) && al > 0 && al <= 65536u) {
                    r.alignment = al;
                    continue;
                }
                r.error = "Corrupt general.alignment value";
                return r;
            }
            if (!skip_gguf_value(f, vtype)) {
                r.error = "Corrupt GGUF metadata value";
                return r;
            }
            continue;
        }

        if (key == "general.architecture" && vtype == 8u) {
            if (!f.read_string(r.architecture, 256)) { r.error = "Corrupt general.architecture"; return r; }
        } else if (key == "general.type" && vtype == 8u) {
            if (!f.read_string(r.general_type, 128)) { r.error = "Corrupt general.type"; return r; }
        } else if (key == "general.name" && vtype == 8u) {
            if (!f.read_string(r.general_name, 512)) { r.error = "Corrupt general.name"; return r; }
        } else if (key == "general.base_model.0.name" && vtype == 8u) {
            if (!f.read_string(r.general_base_model_name, 512)) { r.error = "Corrupt general.base_model.0.name"; return r; }
        } else if (key == "general.basename" && vtype == 8u) {
            if (!f.read_string(r.general_basename, 256)) { r.error = "Corrupt general.basename"; return r; }
        } else if (key == "general.size_label" && vtype == 8u) {
            if (!f.read_string(r.general_size_label, 64)) { r.error = "Corrupt general.size_label"; return r; }
        } else if (key == "general.file_type") {
            std::uint32_t ft = 0;
            if (!read_uint_scalar(f, vtype, ft)) { r.error = "Corrupt general.file_type"; return r; }
            r.general_file_type = ft;
        } else if (key == "general.alignment") {
            std::uint32_t al = 32;
            if (!read_uint_scalar(f, vtype, al)) { r.error = "Corrupt general.alignment"; return r; }
            if (al > 0 && al <= 65536u) r.alignment = al;
        } else if (key == "split.count") {
            std::uint32_t sc = 0;
            if (!read_uint_scalar(f, vtype, sc)) { r.error = "Corrupt split.count"; return r; }
            r.split_count_kv = sc;
        } else if (key.find(".vision.") == std::string::npos &&
                   key.find(".audio.") == std::string::npos &&
                   (key.find(".block_count") != std::string::npos ||
                    key.find(".embedding_length") != std::string::npos ||
                    key.find(".attention.head_count") != std::string::npos ||
                    key.find(".attention.key_length") != std::string::npos ||
                    key.find(".attention.value_length") != std::string::npos ||
                    key.find(".attention.shared_kv_layers") != std::string::npos ||
                    key.find(".attention.sliding_window") != std::string::npos ||
                    key.find(".attention.kv_lora_rank") != std::string::npos ||
                    key.find(".attention.qk_rope_head_dim") != std::string::npos ||
                    key.find(".context_length") != std::string::npos ||
                    key.find(".full_attention_interval") != std::string::npos ||
                    key.find(".ssm.inner_size") != std::string::npos ||
                    key.find(".ssm.state_size") != std::string::npos ||
                    key.find(".ssm.conv_kernel") != std::string::npos ||
                    key.find(".expert_count") != std::string::npos ||
                    key.find(".expert_used_count") != std::string::npos)) {
            if (vtype == 9u && key.find(".attention.head_count_kv") != std::string::npos) {
                std::uint32_t elem_type = 0;
                std::uint64_t count = 0;
                if (!f.read_pod(elem_type) || !f.read_pod(count) || count > 4096ULL) {
                    r.error = "Corrupt head_count_kv array";
                    return r;
                }
                std::vector<std::uint32_t> vals;
                vals.reserve(static_cast<std::size_t>(count));
                for (std::uint64_t k = 0; k < count; ++k) {
                    std::uint32_t v = 0;
                    if (!read_uint_scalar(f, elem_type, v)) {
                        r.error = "Corrupt head_count_kv array element";
                        return r;
                    }
                    vals.push_back(v);
                }
                array_kvs[key] = std::move(vals);
            } else if (vtype == 9u && key.find(".attention.sliding_window_pattern") != std::string::npos) {
                std::uint32_t elem_type = 0;
                std::uint64_t count = 0;
                if (!f.read_pod(elem_type) || !f.read_pod(count) || count > 4096ULL) {
                    r.error = "Corrupt sliding_window_pattern array";
                    return r;
                }
                std::vector<std::uint8_t> vals;
                vals.reserve(static_cast<std::size_t>(count));
                for (std::uint64_t k = 0; k < count; ++k) {
                    std::uint32_t v = 0;
                    if (!read_uint_scalar(f, elem_type, v)) {
                        r.error = "Corrupt sliding_window_pattern element";
                        return r;
                    }
                    vals.push_back(v != 0u ? 1u : 0u);
                }
                bool_array_kvs[key] = std::move(vals);
            } else {
                std::uint32_t v = 0;
                if (read_uint_scalar(f, vtype, v)) {
                    scalar_kvs[key] = v;
                } else {
                    if (!skip_gguf_value(f, vtype)) {
                        r.error = "Corrupt metadata value for " + key;
                        return r;
                    }
                }
            }
        } else {
            if (!skip_gguf_value(f, vtype)) {
                r.error = "Corrupt GGUF metadata value";
                return r;
            }
        }
    }

    if (parse_kv_metadata) {
        const std::string gt = to_lower_ascii(r.general_type);
        if (n_tensors == 0ULL || gt == "vocab" || gt == "adapter") {
            r.is_non_llm_artifact = true;
            r.error = "Non-runnable GGUF artifact (vocabulary-only or LoRA adapter)";
            return r;
        }

        const std::string pfx = r.architecture.empty() ? std::string() : (r.architecture + ".");
        auto get_u32 = [&](const std::string& suffix) -> std::uint32_t {
            if (!pfx.empty()) {
                auto it = scalar_kvs.find(pfx + suffix);
                if (it != scalar_kvs.end()) return it->second;
            }
            for (const auto& [k, v] : scalar_kvs) {
                if (k.find(".vision.") != std::string::npos || k.find(".audio.") != std::string::npos) {
                    continue;
                }
                if (k.size() >= suffix.size() &&
                    k.compare(k.size() - suffix.size(), suffix.size(), suffix) == 0 &&
                    (k.size() == suffix.size() || k[k.size() - suffix.size() - 1] == '.')) {
                    return v;
                }
            }
            return 0u;
        };

        r.block_count = get_u32("block_count");
        r.embedding_length = get_u32("embedding_length");
        r.head_count = get_u32("attention.head_count");
        r.head_count_kv_default = get_u32("attention.head_count_kv");
        r.key_length = get_u32("attention.key_length");
        r.value_length = get_u32("attention.value_length");
        r.key_length_swa = get_u32("attention.key_length_swa");
        r.value_length_swa = get_u32("attention.value_length_swa");
        r.context_length_max = get_u32("context_length");
        r.sliding_window = get_u32("attention.sliding_window");
        r.shared_kv_layers = get_u32("attention.shared_kv_layers");
        r.full_attention_interval = get_u32("full_attention_interval");
        r.ssm_inner_size = get_u32("ssm.inner_size");
        r.ssm_state_size = get_u32("ssm.state_size");
        r.ssm_conv_kernel = get_u32("ssm.conv_kernel");
        r.kv_lora_rank = get_u32("attention.kv_lora_rank");
        r.qk_rope_head_dim = get_u32("attention.qk_rope_head_dim");
        r.expert_count = get_u32("expert_count");
        r.expert_used_count = get_u32("expert_used_count");

        const std::string arr_key = pfx + "attention.head_count_kv";
        auto ait = array_kvs.find(arr_key);
        if (ait != array_kvs.end()) {
            r.head_count_kv_per_layer = ait->second;
        } else {
            for (const auto& [k, vec] : array_kvs) {
                if (k.find(".attention.head_count_kv") != std::string::npos) {
                    r.head_count_kv_per_layer = vec;
                    break;
                }
            }
        }

        const std::string swa_key = pfx + "attention.sliding_window_pattern";
        auto sit = bool_array_kvs.find(swa_key);
        if (sit != bool_array_kvs.end()) {
            r.sliding_window_pattern = sit->second;
        } else {
            for (const auto& [k, vec] : bool_array_kvs) {
                if (k.find(".attention.sliding_window_pattern") != std::string::npos) {
                    r.sliding_window_pattern = vec;
                    break;
                }
            }
        }
    }

    // Parse tensor descriptors.
    for (std::uint64_t t = 0; t < n_tensors; ++t) {
        std::string tname;
        std::uint32_t n_dims = 0;
        if (!f.read_string(tname, kMaxKeyLen) || !f.read_pod(n_dims)) {
            r.error = "Corrupt tensor descriptor header";
            return r;
        }
        if (n_dims == 0u || n_dims > 8u) {
            r.error = "Invalid tensor dimension count";
            return r;
        }
        std::uint64_t n_elems = 1;
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            std::uint64_t dim = 0;
            if (!f.read_pod(dim) || dim == 0) {
                r.error = "Corrupt tensor dimension";
                return r;
            }
            if (!checked_mul_u64(n_elems, dim, n_elems)) {
                r.error = "Tensor element count 64-bit overflow";
                return r;
            }
        }
        std::uint32_t ggml_type = 0;
        std::uint64_t rel_offset = 0;
        if (!f.read_pod(ggml_type) || !f.read_pod(rel_offset)) {
            r.error = "Corrupt tensor type/offset";
            return r;
        }

        GgmlTypeSpec spec{};
        std::uint64_t t_bytes = 0;
        std::string qname;
        if (lookup_ggml_type(ggml_type, spec)) {
            const std::uint64_t blocks = (n_elems + spec.block_size - 1ULL) / spec.block_size;
            if (!checked_mul_u64(blocks, spec.type_size, t_bytes)) {
                r.error = "Tensor byte size 64-bit overflow";
                return r;
            }
            if (!checked_add_u64(r.known_tensor_bytes, t_bytes, r.known_tensor_bytes)) {
                r.error = "Total tensor bytes 64-bit overflow";
                return r;
            }
            qname = spec.name;
            r.quant_bytes[qname] += t_bytes;
        } else {
            r.has_unknown_type = true;
            qname = "TYPE_" + std::to_string(ggml_type);
            r.quant_bytes[qname] += 1ULL;
        }

        std::uint32_t layer_idx = 0;
        if (parse_blk_index(tname, layer_idx)) {
            r.layer_bytes[layer_idx] += t_bytes;
            if (n_dims >= 2u && !qname.empty()) {
                r.blk_quant_bytes[qname] += t_bytes;
            }
            if (tname.find("_exps") != std::string::npos) {
                r.layer_expert_bytes[layer_idx] += t_bytes;
                r.routed_expert_bytes += t_bytes;
            }
            // Note: DO NOT put attn_qkv into attn_k_layers — Gated-DeltaNet recurrent layers
            // store both attn_qkv and ssm_* tensors!
            if (tname.find("attn_k.") != std::string::npos ||
                tname.find("attn_kv_a_mqa") != std::string::npos) {
                r.attn_k_layers.insert(layer_idx);
            }
            if (tname.find("ssm_") != std::string::npos ||
                tname.find("time_mix_") != std::string::npos ||
                tname.find("mamba_") != std::string::npos ||
                tname.find("shortconv_") != std::string::npos) {
                r.recurrent_layers.insert(layer_idx);
            }
        } else {
            r.non_block_bytes += t_bytes;
            if (is_multimodal_tensor(tname)) {
                r.multimodal_tower_bytes += t_bytes;
            }
        }
    }

    const std::uint64_t align = std::max<std::uint64_t>(r.alignment, 1ULL);
    r.data_offset = ((f.pos() + align - 1ULL) / align) * align;
    if (r.data_offset > r.file_size) {
        r.data_offset = f.pos();
    }
    r.ok = true;
    return r;
}

double kv_bytes_per_elem(const std::string& kv_type) noexcept {
    if (kv_type == "q8_0") return 34.0 / 32.0; // 1.0625
    if (kv_type == "q4_0") return 18.0 / 32.0; // 0.5625
    return 2.0; // f16 / bf16
}

std::uint64_t compute_scratch_bytes(const GgufModelMetadata& m) noexcept {
    const std::uint64_t raw = 160ULL * kMiB + static_cast<std::uint64_t>(m.embedding_length) * 64ULL * kKiB;
    return std::clamp(raw, 192ULL * kMiB, 512ULL * kMiB);
}

std::uint64_t compute_per_recurrent_layer_state_bytes(const GgufModelMetadata& m) noexcept {
    if (m.ssm_inner_size > 0u && m.ssm_state_size > 0u) {
        const std::uint64_t conv = std::max<std::uint64_t>(m.ssm_conv_kernel, 4u);
        const std::uint64_t raw =
            static_cast<std::uint64_t>(m.ssm_inner_size) *
            (static_cast<std::uint64_t>(m.ssm_state_size) + conv) * 4ULL;
        return std::clamp(raw, 256ULL * kKiB, 32ULL * kMiB);
    }
    return 4ULL * kMiB;
}

std::uint32_t compute_max_ngl_for_budget(const GgufModelMetadata& m,
                                         std::uint64_t kv_bytes,
                                         std::uint64_t rec_bytes,
                                         std::uint64_t scratch_bytes,
                                         std::uint64_t ceiling_bytes) noexcept {
    if (m.block_count == 0) return 0;
    const std::uint64_t full_total = m.total_weight_bytes + kv_bytes + rec_bytes + scratch_bytes;
    if (full_total <= ceiling_bytes) {
        return m.block_count;
    }
    const std::uint64_t fixed_gpu = kv_bytes + rec_bytes + scratch_bytes + (m.non_block_bytes / 2ULL);
    if (fixed_gpu >= ceiling_bytes) {
        return 0;
    }
    std::uint64_t used = fixed_gpu;
    std::uint32_t fit_layers = 0;
    const std::size_t n_layers = m.layer_bytes.size();
    for (std::size_t idx = n_layers; idx > 0; --idx) {
        const std::uint64_t lb = m.layer_bytes[idx - 1];
        if (used + lb <= ceiling_bytes) {
            used += lb;
            ++fit_layers;
        } else {
            break;
        }
    }
    if (fit_layers >= m.block_count && m.block_count > 0u) {
        fit_layers = m.block_count - 1u;
    }
    return fit_layers;
}

std::uint32_t compute_max_safe_ctx(const GgufModelMetadata& m,
                                   const std::string& kv_type,
                                   std::uint32_t parallel_slots,
                                   std::uint64_t scratch_bytes,
                                   std::uint64_t ceiling_bytes) noexcept {
    if (m.is_vision_mmproj) return 0u;
    const std::uint32_t upper_cap =
        (m.context_length_max > 0) ? std::min<std::uint32_t>(m.context_length_max, 262144u) : 131072u;
    auto fits = [&](std::uint32_t ctx) -> bool {
        std::uint64_t rec = 0;
        const std::uint64_t kv = compute_gguf_kv_bytes(m, ctx, kv_type, parallel_slots, &rec);
        return (m.total_weight_bytes + kv + rec + scratch_bytes) <= ceiling_bytes;
    };
    if (!fits(128u)) {
        return 0u;
    }
    if (fits(upper_cap)) {
        return upper_cap;
    }
    std::uint32_t lo = 128u;
    std::uint32_t hi = upper_cap;
    while (lo + 128u < hi) {
        const std::uint32_t mid = lo + ((hi - lo) / 2u);
        if (fits(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return (lo / 128u) * 128u;
}

bool has_gguf_magic_quick(const std::wstring& path_w) {
    BufferedWinFile f;
    if (!f.open(path_w) || f.size() < 24ULL) {
        return false;
    }
    std::uint32_t magic = 0;
    return f.read_pod(magic) && magic == kGgufMagic;
}

bool get_file_unique_id(const std::wstring& path_w, std::tuple<DWORD, DWORD, DWORD>& out_id) {
    HANDLE h = CreateFileW(
        path_w.c_str(),
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    BY_HANDLE_FILE_INFORMATION fi{};
    const BOOL ok = GetFileInformationByHandle(h, &fi);
    CloseHandle(h);
    if (!ok) return false;
    out_id = std::make_tuple(fi.dwVolumeSerialNumber, fi.nFileIndexHigh, fi.nFileIndexLow);
    return true;
}

void scan_dir_recursive(const std::wstring& dir_w,
                        int depth,
                        std::set<std::tuple<DWORD, DWORD, DWORD>>& seen_ids,
                        std::vector<std::wstring>& out_files) {
    if (depth > 4) return;
    std::wstring pattern = dir_w;
    if (!pattern.empty() && pattern.back() != L'\\' && pattern.back() != L'/') {
        pattern.push_back(L'\\');
    }
    const std::wstring base_dir = pattern;
    pattern.push_back(L'*');

    WIN32_FIND_DATAW fd{};
    HANDLE hFind = FindFirstFileW(pattern.c_str(), &fd);
    if (hFind == INVALID_HANDLE_VALUE) {
        return;
    }

    do {
        const std::wstring name = fd.cFileName;
        if (name == L"." || name == L"..") continue;

        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            if (name == L".git" || name == L"$RECYCLE.BIN" || name == L"System Volume Information") {
                continue;
            }
            scan_dir_recursive(base_dir + name, depth + 1, seen_ids, out_files);
            continue;
        }

        const std::wstring full = base_dir + name;
        const bool is_gguf_ext = ends_with_ci(name, L".gguf");
        const std::uint64_t fsize =
            (static_cast<std::uint64_t>(fd.nFileSizeHigh) << 32ULL) | fd.nFileSizeLow;

        if (is_gguf_ext) {
            const SplitShardInfo sp = detect_split_shard(full);
            if (sp.is_split && sp.index > 1u) {
                continue;
            }
        } else {
            const bool has_dot = (name.find(L'.') != std::wstring::npos);
            if (has_dot || fsize < kMiB || !has_gguf_magic_quick(full)) {
                continue;
            }
        }

        std::tuple<DWORD, DWORD, DWORD> fid{};
        if (get_file_unique_id(full, fid)) {
            if (!seen_ids.insert(fid).second) {
                continue;
            }
        }
        out_files.push_back(full);
    } while (FindNextFileW(hFind, &fd));

    FindClose(hFind);
}

} // namespace

GgufModelMetadata parse_gguf_file(const std::wstring& path_w) {
    GgufModelMetadata m;
    m.file_name = extract_basename_utf8(path_w);

    RawShardResult first = parse_single_shard(path_w, true);
    if (!first.ok) {
        m.is_non_llm_artifact = first.is_non_llm_artifact;
        m.error = first.error;
        return m;
    }

    m.gguf_version = first.version;
    m.architecture = first.architecture.empty() ? "unknown" : first.architecture;
    m.block_count = first.block_count;
    m.embedding_length = first.embedding_length;
    m.head_count = first.head_count;
    m.head_count_kv_default = first.head_count_kv_default > 0 ? first.head_count_kv_default : first.head_count;
    m.head_count_kv_per_layer = first.head_count_kv_per_layer;
    m.key_length = first.key_length;
    m.value_length = first.value_length;
    m.key_length_swa = first.key_length_swa;
    m.value_length_swa = first.value_length_swa;
    m.context_length_max = first.context_length_max;
    m.sliding_window = first.sliding_window;
    m.shared_kv_layers = first.shared_kv_layers;
    m.full_attention_interval = first.full_attention_interval;
    m.sliding_window_pattern = first.sliding_window_pattern;
    m.ssm_inner_size = first.ssm_inner_size;
    m.ssm_state_size = first.ssm_state_size;
    m.ssm_conv_kernel = first.ssm_conv_kernel;
    m.kv_lora_rank = first.kv_lora_rank;
    m.qk_rope_head_dim = first.qk_rope_head_dim;
    m.expert_count = first.expert_count;
    m.expert_used_count = first.expert_used_count;

    if (m.key_length == 0 && m.head_count > 0 && m.embedding_length > 0) {
        m.key_length = m.embedding_length / m.head_count;
    }
    if (m.value_length == 0) {
        m.value_length = m.key_length;
    }

    std::uint64_t total_file_bytes = first.file_size;
    std::uint64_t total_data_bytes = first.file_size > first.data_offset ? (first.file_size - first.data_offset) : 0ULL;
    bool any_unknown_type = first.has_unknown_type;

    const SplitShardInfo sp = detect_split_shard(path_w);
    const std::uint32_t expected_shards =
        sp.is_split ? sp.count : (first.split_count_kv > 1u ? first.split_count_kv : 1u);

    if (sp.is_split && sp.index == 1u && expected_shards > 1u) {
        m.shard_count = 1;
        for (std::uint32_t s = 2u; s <= expected_shards; ++s) {
            wchar_t suffix[32]{};
            swprintf_s(suffix, L"-%05u-of-%05u.gguf", s, expected_shards);
            const std::wstring sibling_path = sp.prefix + suffix;
            RawShardResult sib = parse_single_shard(sibling_path, false);
            if (!sib.ok) {
                continue;
            }
            ++m.shard_count;
            total_file_bytes += sib.file_size;
            total_data_bytes += sib.file_size > sib.data_offset ? (sib.file_size - sib.data_offset) : 0ULL;
            any_unknown_type = any_unknown_type || sib.has_unknown_type;
            first.known_tensor_bytes += sib.known_tensor_bytes;
            first.non_block_bytes += sib.non_block_bytes;
            first.multimodal_tower_bytes += sib.multimodal_tower_bytes;
            first.routed_expert_bytes += sib.routed_expert_bytes;
            for (const auto& [l, b] : sib.layer_bytes) first.layer_bytes[l] += b;
            for (const auto& [l, b] : sib.layer_expert_bytes) first.layer_expert_bytes[l] += b;
            for (auto l : sib.attn_k_layers) first.attn_k_layers.insert(l);
            for (auto l : sib.recurrent_layers) first.recurrent_layers.insert(l);
            for (const auto& [q, b] : sib.quant_bytes) first.quant_bytes[q] += b;
            for (const auto& [q, b] : sib.blk_quant_bytes) first.blk_quant_bytes[q] += b;
        }
    }

    if (m.block_count == 0 && !first.layer_bytes.empty()) {
        m.block_count = first.layer_bytes.rbegin()->first + 1u;
    }

    m.total_file_bytes = total_file_bytes;
    m.layer_bytes.assign(m.block_count, 0ULL);
    m.layer_routed_expert_bytes.assign(m.block_count, 0ULL);
    for (const auto& [l, b] : first.layer_bytes) {
        if (l < m.block_count) m.layer_bytes[l] = b;
    }
    for (const auto& [l, b] : first.layer_expert_bytes) {
        if (l < m.block_count) m.layer_routed_expert_bytes[l] = b;
    }
    m.non_block_bytes = first.non_block_bytes;
    m.multimodal_tower_bytes = first.multimodal_tower_bytes;
    m.total_routed_expert_bytes = first.routed_expert_bytes;

    if (any_unknown_type || first.known_tensor_bytes == 0) {
        m.used_file_size_fallback = true;
        m.total_weight_bytes = total_data_bytes > 0 ? total_data_bytes : total_file_bytes;
        if (m.block_count > 0) {
            std::uint64_t known_layer_sum = 0;
            for (auto v : m.layer_bytes) known_layer_sum += v;
            if (known_layer_sum == 0) {
                const std::uint64_t non_blk = m.total_weight_bytes / 12ULL;
                const std::uint64_t per_l = (m.total_weight_bytes - non_blk) / m.block_count;
                m.non_block_bytes = non_blk;
                std::fill(m.layer_bytes.begin(), m.layer_bytes.end(), per_l);
            }
        }
    } else {
        m.total_weight_bytes = first.known_tensor_bytes;
    }

    // Determine quant_label: prefer general.file_type, else dominant blk.* 2D+ weight tensor quant.
    if (first.general_file_type.has_value()) {
        if (const char* mapped = map_llama_file_type(*first.general_file_type)) {
            m.quant_label = mapped;
        }
    }
    if (m.quant_label.empty()) {
        const auto& qmap = !first.blk_quant_bytes.empty() ? first.blk_quant_bytes : first.quant_bytes;
        std::uint64_t best_q_bytes = 0;
        for (const auto& [q, b] : qmap) {
            if (b > best_q_bytes) {
                best_q_bytes = b;
                m.quant_label = q;
            }
        }
    }
    if (m.quant_label.empty()) {
        m.quant_label = "UNKNOWN";
    }

    // Resolve clean display_name (handling Ollama sha256-* blobs without general.name).
    std::string chosen_name;
    if (!first.general_name.empty()) {
        chosen_name = first.general_name;
    } else if (!first.general_base_model_name.empty()) {
        chosen_name = first.general_base_model_name;
    } else if (!first.general_basename.empty()) {
        chosen_name = first.general_basename;
        if (!first.general_size_label.empty()) {
            chosen_name += " " + first.general_size_label;
        }
    } else {
        chosen_name = m.file_name;
    }
    if (m.file_name.rfind("sha256-", 0) == 0 && chosen_name != m.file_name) {
        m.display_name = chosen_name + " (" + m.quant_label + ")";
    } else {
        m.display_name = chosen_name;
    }

    // Detect vision mmproj projectors.
    const std::string arch_lo = to_lower_ascii(m.architecture);
    const std::string fn_lo = to_lower_ascii(m.file_name);
    if (arch_lo == "clip" || arch_lo == "mllama_vision" || fn_lo.find("mmproj") != std::string::npos) {
        m.is_vision_mmproj = true;
    }

    // Classify attention vs recurrent layers (Bug 1 fix: never let attn_qkv override ssm_*!).
    m.is_mla = (m.kv_lora_rank > 0u);
    m.is_moe = (m.expert_count > 1u && m.expert_used_count > 0u);
    m.is_recurrent_layer.assign(m.block_count, 0u);

    std::uint32_t attn_layers = 0;
    std::uint32_t rec_layers = 0;
    for (std::uint32_t l = 0; l < m.block_count; ++l) {
        const bool array_zero = (l < m.head_count_kv_per_layer.size() && m.head_count_kv_per_layer[l] == 0u);
        const bool has_rec_tensor = (first.recurrent_layers.count(l) > 0);
        const bool has_attn_k = (first.attn_k_layers.count(l) > 0);
        const bool interval_recurrent =
            (m.full_attention_interval > 1u && ((l + 1u) % m.full_attention_interval != 0u) && !has_attn_k);
        if (has_rec_tensor || array_zero || interval_recurrent) {
            m.is_recurrent_layer[l] = 1u;
            ++rec_layers;
        } else {
            ++attn_layers;
        }
    }
    m.attention_layer_count = attn_layers;
    m.recurrent_layer_count = rec_layers;
    m.is_hybrid_recurrent = (rec_layers > 0u);

    // Active bytes per token for text decode: exclude multimodal vision/audio towers!
    const std::uint64_t text_weight_bytes =
        m.total_weight_bytes > m.multimodal_tower_bytes
            ? (m.total_weight_bytes - m.multimodal_tower_bytes)
            : m.total_weight_bytes;

    if (m.is_moe && m.total_routed_expert_bytes > 0) {
        const double frac = std::clamp(
            static_cast<double>(m.expert_used_count) / static_cast<double>(m.expert_count), 0.0, 1.0);
        const std::uint64_t shared_w =
            text_weight_bytes > m.total_routed_expert_bytes
                ? (text_weight_bytes - m.total_routed_expert_bytes)
                : 0ULL;
        m.active_bytes_per_token =
            shared_w + static_cast<std::uint64_t>(static_cast<double>(m.total_routed_expert_bytes) * frac);
    } else {
        m.active_bytes_per_token = text_weight_bytes;
    }

    m.ok = true;
    return m;
}

std::uint64_t compute_gguf_kv_bytes(const GgufModelMetadata& m,
                                    std::uint32_t ctx,
                                    const std::string& kv_type,
                                    std::uint32_t parallel_slots,
                                    std::uint64_t* out_recurrent_bytes) noexcept {
    if (m.is_vision_mmproj) {
        if (out_recurrent_bytes) *out_recurrent_bytes = 0ULL;
        return 0ULL;
    }

    const std::uint32_t par = std::max(1u, parallel_slots);
    const std::uint64_t per_rec_layer = compute_per_recurrent_layer_state_bytes(m);
    const std::uint64_t rec_bytes =
        static_cast<std::uint64_t>(m.recurrent_layer_count) * per_rec_layer * static_cast<std::uint64_t>(par);
    if (out_recurrent_bytes) {
        *out_recurrent_bytes = rec_bytes;
    }

    if (m.attention_layer_count == 0u || m.block_count == 0u) {
        return 0ULL;
    }

    const double elem_b = kv_bytes_per_elem(kv_type);
    const std::uint32_t kv_alloc_limit =
        (m.shared_kv_layers > 0u && m.shared_kv_layers < m.block_count)
            ? (m.block_count - m.shared_kv_layers)
            : m.block_count;

    const std::string arch_lo = to_lower_ascii(m.architecture);
    double total_kv_bytes = 0.0;

    for (std::uint32_t l = 0; l < kv_alloc_limit; ++l) {
        if (l < m.is_recurrent_layer.size() && m.is_recurrent_layer[l] != 0u) {
            continue;
        }
        const std::uint32_t hkv =
            (l < m.head_count_kv_per_layer.size())
                ? m.head_count_kv_per_layer[l]
                : m.head_count_kv_default;
        if (!m.is_mla && hkv == 0u) {
            continue;
        }

        bool is_swa = false;
        if (l < m.sliding_window_pattern.size()) {
            is_swa = (m.sliding_window_pattern[l] != 0u);
        } else if (m.sliding_window > 0u) {
            if (arch_lo == "gemma3") {
                is_swa = (((l + 1u) % 6u) != 0u);
            } else if (arch_lo == "gemma2") {
                is_swa = ((l % 2u) == 0u);
            }
        }

        const std::uint32_t layer_ctx =
            (is_swa && m.sliding_window > 0u)
                ? std::min<std::uint32_t>(ctx, m.sliding_window + 256u)
                : ctx;
        const double eff_tokens = static_cast<double>(layer_ctx) * static_cast<double>(par);

        if (m.is_mla) {
            total_kv_bytes += static_cast<double>(m.kv_lora_rank + m.qk_rope_head_dim) * elem_b * eff_tokens;
        } else {
            const std::uint32_t k_dim = (is_swa && m.key_length_swa > 0u) ? m.key_length_swa : m.key_length;
            const std::uint32_t v_dim = (is_swa && m.value_length_swa > 0u) ? m.value_length_swa : m.value_length;
            total_kv_bytes += static_cast<double>(hkv) * static_cast<double>(k_dim + v_dim) * elem_b * eff_tokens;
        }
    }

    return static_cast<std::uint64_t>(total_kv_bytes);
}

GgufPlanReport plan_gguf_for_adapter(const GgufModelMetadata& model,
                                     const AdapterReport& adapter,
                                     std::uint32_t target_ctx,
                                     const std::string& target_kv,
                                     std::uint32_t parallel_slots) {
    GgufPlanReport p;
    p.model = model;
    p.target_ctx = target_ctx;
    p.target_kv = target_kv;
    p.parallel_slots = std::max(1u, parallel_slots);

    p.instant_safe_bytes = adapter.budget.safe_alloc_bytes;
    p.max_reclaimable_safe_bytes = adapter.budget.max_reclaimable_safe_bytes;

    if (model.is_vision_mmproj) {
        p.kv_cache_bytes = 0;
        p.recurrent_state_bytes = 0;
        p.compute_scratch_bytes = 0;
        p.total_needed_bytes = model.total_weight_bytes;
        p.fits_instant_safe = (p.total_needed_bytes <= p.instant_safe_bytes);
        p.fits_if_reclaimed = (p.total_needed_bytes <= p.max_reclaimable_safe_bytes);
        p.fit_status = "VISION_MMPROJ";
        p.llama_server_cmd = "Pair with main VLM via: --mmproj \"" + model.file_name + "\"";
        p.ollama_hint = "Vision projector (mmproj) — load alongside its matching VLM base model";
        return p;
    }

    p.compute_scratch_bytes = compute_scratch_bytes(model);
    p.kv_cache_bytes = compute_gguf_kv_bytes(model, target_ctx, target_kv, p.parallel_slots, &p.recurrent_state_bytes);
    p.total_needed_bytes = model.total_weight_bytes + p.kv_cache_bytes + p.recurrent_state_bytes + p.compute_scratch_bytes;

    p.fits_instant_safe = (p.total_needed_bytes <= p.instant_safe_bytes);
    p.fits_if_reclaimed = (p.total_needed_bytes <= p.max_reclaimable_safe_bytes);

    std::uint64_t rec_q8 = 0, rec_q4 = 0;
    const std::uint64_t kv_q8 = compute_gguf_kv_bytes(model, target_ctx, "q8_0", p.parallel_slots, &rec_q8);
    const std::uint64_t kv_q4 = compute_gguf_kv_bytes(model, target_ctx, "q4_0", p.parallel_slots, &rec_q4);
    p.fits_with_q8_kv = (model.total_weight_bytes + kv_q8 + rec_q8 + p.compute_scratch_bytes) <= p.instant_safe_bytes;
    p.fits_with_q4_kv = (model.total_weight_bytes + kv_q4 + rec_q4 + p.compute_scratch_bytes) <= p.instant_safe_bytes;

    p.max_safe_ctx = compute_max_safe_ctx(model, target_kv, p.parallel_slots, p.compute_scratch_bytes, p.instant_safe_bytes);

    const std::uint64_t non_expert_w =
        model.total_weight_bytes > model.total_routed_expert_bytes
            ? (model.total_weight_bytes - model.total_routed_expert_bytes)
            : 0ULL;
    p.moe_non_expert_gpu_bytes = non_expert_w + p.kv_cache_bytes + p.recurrent_state_bytes + p.compute_scratch_bytes;

    if (p.fits_instant_safe) {
        p.recommended_ngl = model.block_count;
        p.fit_status = "FITS_100_GPU";
    } else if (p.fits_with_q8_kv && target_kv == "f16") {
        p.recommended_ngl = model.block_count;
        p.fit_status = "NEEDS_Q8_KV";
    } else if (p.fits_if_reclaimed) {
        p.recommended_ngl = model.block_count;
        p.fit_status = "FITS_IF_RECLAIMED";
    } else if (model.is_moe && model.total_routed_expert_bytes > 0 && p.moe_non_expert_gpu_bytes <= p.instant_safe_bytes) {
        p.recommend_moe_cpu_experts = true;
        p.recommended_ngl = model.block_count;
        p.fit_status = "MOE_CPU_EXPERTS";
    } else {
        p.recommended_ngl = compute_max_ngl_for_budget(
            model, p.kv_cache_bytes, p.recurrent_state_bytes, p.compute_scratch_bytes, p.instant_safe_bytes);
        p.fit_status = "PARTIAL_NGL";
    }

    // Bug 5 fix: use multi-threaded Host System RAM bandwidth for CPU execution (-ot exps=CPU / partial -ngl),
    // and demand-paged PCIe bandwidth (< cpu_ram_eff) for WDDM spilled throughput!
    const double dram_eff = adapter.bandwidth.dram_read_gbps > 0.0 ? (adapter.bandwidth.dram_read_gbps * 0.88) : 0.0;
    const double pcie_gbps = adapter.bandwidth.pcie_htod_gbps > 0.0 ? adapter.bandwidth.pcie_htod_gbps : 12.0;
    const double cpu_ram_eff =
        adapter.bandwidth.host_dram_read_gbps > 0.0 ? (adapter.bandwidth.host_dram_read_gbps * 0.78) : 22.0;
    double spilled_eff =
        std::min(pcie_gbps, adapter.bandwidth.pageable_htod_gbps > 0.0 ? adapter.bandwidth.pageable_htod_gbps * 1.5 : pcie_gbps) * 0.85;
    if (spilled_eff >= cpu_ram_eff) {
        spilled_eff = cpu_ram_eff * 0.5;
    }

    const double active_gb = static_cast<double>(std::max<std::uint64_t>(model.active_bytes_per_token, 1ULL)) / 1e9;

    if (dram_eff > 0.0) {
        p.est_tok_s_gpu = dram_eff / active_gb;
        p.est_tok_s_spilled = spilled_eff / active_gb;

        if (p.fit_status == "FITS_100_GPU" || p.fit_status == "NEEDS_Q8_KV" || p.fit_status == "FITS_IF_RECLAIMED") {
            p.est_tok_s_recommended = p.est_tok_s_gpu;
        } else if (p.recommend_moe_cpu_experts) {
            const double expert_active_gb =
                static_cast<double>(model.total_routed_expert_bytes) *
                (static_cast<double>(model.expert_used_count) / static_cast<double>(std::max(1u, model.expert_count))) / 1e9;
            const double gpu_part_gb = std::max(0.0, active_gb - expert_active_gb);
            const double t_tok = (gpu_part_gb / dram_eff) + (expert_active_gb / cpu_ram_eff);
            p.est_tok_s_recommended = t_tok > 0.0 ? (1.0 / t_tok) : 0.0;
        } else if (model.block_count > 0) {
            const double gpu_frac = static_cast<double>(p.recommended_ngl) / static_cast<double>(model.block_count);
            const double cpu_frac = 1.0 - gpu_frac;
            const double t_tok = (active_gb * gpu_frac / dram_eff) + (active_gb * cpu_frac / cpu_ram_eff);
            p.est_tok_s_recommended = t_tok > 0.0 ? (1.0 / t_tok) : 0.0;
        }
    }

    for (std::uint32_t c : {4096u, 8192u, 16384u, 32768u}) {
        GgufContextMatrixRow row;
        row.ctx = c;
        std::uint64_t r16 = 0, r8 = 0;
        row.kv_f16_bytes = compute_gguf_kv_bytes(model, c, "f16", p.parallel_slots, &r16);
        row.total_f16_bytes = model.total_weight_bytes + row.kv_f16_bytes + r16 + p.compute_scratch_bytes;
        row.fits_f16 = (row.total_f16_bytes <= p.instant_safe_bytes);
        row.kv_q8_bytes = compute_gguf_kv_bytes(model, c, "q8_0", p.parallel_slots, &r8);
        row.total_q8_bytes = model.total_weight_bytes + row.kv_q8_bytes + r8 + p.compute_scratch_bytes;
        row.fits_q8 = (row.total_q8_bytes <= p.instant_safe_bytes);
        row.ngl_if_partial_f16 = compute_max_ngl_for_budget(model, row.kv_f16_bytes, r16, p.compute_scratch_bytes, p.instant_safe_bytes);
        p.ctx_matrix.push_back(row);
    }

    const std::string kv_flag =
        (p.fit_status == "NEEDS_Q8_KV") ? " -ctk q8_0 -ctv q8_0"
        : (target_kv != "f16" ? (" -ctk " + target_kv + " -ctv " + target_kv) : "");
    const std::string par_flag =
        (p.parallel_slots > 1u) ? (" -np " + std::to_string(p.parallel_slots)) : "";

    if (p.recommend_moe_cpu_experts) {
        p.llama_server_cmd =
            "llama-server -m \"" + model.file_name + "\" -c " + std::to_string(target_ctx) +
            " -ngl 99 -ot \".ffn_.*_exps.=CPU\"" + kv_flag + par_flag;
    } else {
        const std::string ngl_str =
            (p.recommended_ngl >= model.block_count) ? "99" : std::to_string(p.recommended_ngl);
        p.llama_server_cmd =
            "llama-server -m \"" + model.file_name + "\" -c " + std::to_string(target_ctx) +
            " -ngl " + ngl_str + kv_flag + par_flag;
    }

    p.ollama_hint =
        "num_ctx=" + std::to_string(target_ctx) +
        ", num_gpu=" + std::to_string(p.recommended_ngl >= model.block_count ? 99u : p.recommended_ngl) +
        (p.fit_status == "NEEDS_Q8_KV" ? ", OLLAMA_KV_CACHE_TYPE=q8_0" : "");

    return p;
}

std::vector<GgufPlanReport> plan_gguf_path(const std::wstring& path_w,
                                           const AdapterReport& adapter,
                                           std::uint32_t target_ctx,
                                           const std::string& target_kv,
                                           std::uint32_t parallel_slots,
                                           bool& out_is_directory,
                                           std::string& out_error,
                                           std::uint32_t* out_skipped_artifacts) {
    std::vector<GgufPlanReport> plans;
    out_is_directory = false;
    out_error.clear();
    if (out_skipped_artifacts) *out_skipped_artifacts = 0u;

    const DWORD attrs = GetFileAttributesW(path_w.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        out_error = "GGUF path does not exist or is inaccessible";
        return plans;
    }

    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        out_is_directory = true;
        std::set<std::tuple<DWORD, DWORD, DWORD>> seen_ids;
        std::vector<std::wstring> files;
        scan_dir_recursive(path_w, 0, seen_ids, files);
        std::uint32_t skipped = 0u;
        for (const auto& fpath : files) {
            GgufModelMetadata m = parse_gguf_file(fpath);
            if (!m.ok) {
                if (m.is_non_llm_artifact) ++skipped;
                continue;
            }
            if (m.is_vision_mmproj) {
                ++skipped;
                continue;
            }
            plans.push_back(plan_gguf_for_adapter(m, adapter, target_ctx, target_kv, parallel_slots));
        }
        if (out_skipped_artifacts) *out_skipped_artifacts = skipped;
        std::sort(plans.begin(), plans.end(), [](const GgufPlanReport& a, const GgufPlanReport& b) {
            if (a.fits_instant_safe != b.fits_instant_safe) return a.fits_instant_safe;
            return a.model.total_weight_bytes > b.model.total_weight_bytes;
        });
        if (plans.empty()) {
            out_error = "No runnable GGUF LLM models found in directory";
        }
        return plans;
    }

    GgufModelMetadata m = parse_gguf_file(path_w);
    if (!m.ok) {
        out_error = m.error;
        return plans;
    }
    plans.push_back(plan_gguf_for_adapter(m, adapter, target_ctx, target_kv, parallel_slots));
    return plans;
}

} // namespace wddm_probe
