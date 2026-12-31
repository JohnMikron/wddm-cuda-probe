#include <windows.h>

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef WDDM_PROBE_EXE_PATH
#error "WDDM_PROBE_EXE_PATH must be defined by CMake"
#endif

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

struct ProcessResult {
    bool launched = false;
    DWORD exit_code = 0;
    std::string stdout_text;
};

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

ProcessResult run_exe(const std::string& args) {
    ProcessResult res;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE read_pipe = nullptr;
    HANDLE write_pipe = nullptr;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0)) {
        return res;
    }
    SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = write_pipe;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = nullptr;

    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + utf8_to_wide(WDDM_PROBE_EXE_PATH) + L"\"";
    if (!args.empty()) {
        cmd += L" " + utf8_to_wide(args);
    }

    const BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(write_pipe);
    if (!ok) {
        CloseHandle(read_pipe);
        return res;
    }

    res.launched = true;
    char buf[4096];
    DWORD bytes_read = 0;
    while (ReadFile(read_pipe, buf, sizeof(buf), &bytes_read, nullptr) && bytes_read > 0) {
        res.stdout_text.append(buf, bytes_read);
    }
    CloseHandle(read_pipe);

    WaitForSingleObject(pi.hProcess, 30000);
    GetExitCodeProcess(pi.hProcess, &res.exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return res;
}

// Strict recursive-descent RFC 8259 JSON validator.
class JsonValidator {
public:
    explicit JsonValidator(const std::string& s) : s_(s) {}

    bool validate() {
        skip_ws();
        if (!parse_value()) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value() {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string();
        if (c == 't') return parse_literal("true");
        if (c == 'f') return parse_literal("false");
        if (c == 'n') return parse_literal("null");
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        return false;
    }

    bool parse_literal(const char* lit) {
        for (const char* p = lit; *p; ++p) {
            if (pos_ >= s_.size() || s_[pos_] != *p) return false;
            ++pos_;
        }
        return true;
    }

    bool parse_string() {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) return false;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                    case '"': case '\\': case '/': case 'b':
                    case 'f': case 'n': case 'r': case 't':
                        break;
                    case 'u':
                        for (int i = 0; i < 4; ++i) {
                            if (pos_ >= s_.size() || !std::isxdigit(static_cast<unsigned char>(s_[pos_++]))) {
                                return false;
                            }
                        }
                        break;
                    default:
                        return false;
                }
            }
        }
        return false;
    }

    bool parse_number() {
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return false;
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        } else {
            return false;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        return true;
    }

    bool parse_array() {
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            if (!parse_value()) return false;
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }

    bool parse_object() {
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            if (!parse_string()) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            if (!parse_value()) return false;
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }

    const std::string& s_;
    std::size_t pos_ = 0;
};

} // namespace

int main() {
    {
        const auto r = run_exe("--help");
        check(r.launched, "--help launched");
        check(r.exit_code == 0, "--help exit code 0");
        check(r.stdout_text.find("--probe-cliff") != std::string::npos, "--help lists --probe-cliff");
        check(r.stdout_text.find("--redact-procs") != std::string::npos, "--help lists --redact-procs");
    }

    {
        const auto r = run_exe("--version");
        check(r.launched, "--version launched");
        check(r.exit_code == 0, "--version exit code 0");
        check(r.stdout_text.find("wddm-cuda-probe 1.0.0") != std::string::npos, "--version prints 1.0.0");
    }

    {
        const auto r = run_exe("--definitely-invalid-flag");
        check(r.launched, "invalid flag launched");
        check(r.exit_code == 1, "invalid flag returns exit code 1");
    }

    {
        const auto r = run_exe("--no-color --redact-procs");
        check(r.launched, "CLI report launched");
        check(r.exit_code == 0 || r.exit_code == 2 || r.exit_code == 3, "CLI exit code in {0,2,3}");
        check(r.stdout_text.find("\x1b[") == std::string::npos, "--no-color emits zero ANSI escapes");
    }

    {
        const auto r = run_exe("--json --redact-procs --include-software");
        check(r.launched, "--json launched");
        check(r.exit_code == 0 || r.exit_code == 2 || r.exit_code == 3, "--json exit code in {0,2,3}");
        JsonValidator validator(r.stdout_text);
        check(validator.validate(), "--json output is strict valid RFC 8259 JSON");
        check(r.stdout_text.find("\"schema_version\": \"1.0\"") != std::string::npos, "schema_version == 1.0");
        check(r.stdout_text.find("\"dxgi_only_mode\"") != std::string::npos, "dxgi_only_mode key present");
        check(r.stdout_text.find("\"environment\"") != std::string::npos, "environment key present");
        check(r.stdout_text.find("\"adapters\"") != std::string::npos, "adapters key present");
    }

    {
        const auto r = run_exe("--watch 150 --count 2 --json --redact-procs --include-software");
        check(r.launched, "--watch --json launched");
        check(r.exit_code == 0 || r.exit_code == 2 || r.exit_code == 3, "--watch --json exit code in {0,2,3}");
        if (r.exit_code == 0 || r.exit_code == 3) {
            std::size_t line_count = 0;
            std::size_t start = 0;
            while (start < r.stdout_text.size()) {
                std::size_t end = r.stdout_text.find('\n', start);
                if (end == std::string::npos) end = r.stdout_text.size();
                std::string line = r.stdout_text.substr(start, end - start);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty()) {
                    JsonValidator v(line);
                    check(v.validate(), "--watch NDJSON line is strict RFC 8259 JSON");
                    check(line.find("\"mode\":\"watch\"") != std::string::npos, "--watch NDJSON has mode=watch");
                    check(line.find("\"safe_free_bytes\":") != std::string::npos, "--watch NDJSON has safe_free_bytes");
                    ++line_count;
                }
                start = end + 1;
            }
            check(line_count == 2, "--watch --count 2 emitted exactly 2 NDJSON lines");
        }
    }

    // End-to-end --gguf <file> --json and --gguf <dir> --json validation.
    {
        wchar_t tmp_root[MAX_PATH]{};
        GetTempPathW(MAX_PATH, tmp_root);
        const std::filesystem::path fdir =
            std::filesystem::path(tmp_root) / (L"wddm_probe_cli_gguf_" + std::to_wstring(GetCurrentProcessId()));
        std::filesystem::create_directories(fdir);
        const std::filesystem::path fpath = fdir / "mini_fixture.gguf";

        std::vector<std::uint8_t> buf;
        auto push_u32 = [&](std::uint32_t v) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
            buf.insert(buf.end(), p, p + 4);
        };
        auto push_u64 = [&](std::uint64_t v) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
            buf.insert(buf.end(), p, p + 8);
        };
        auto push_str = [&](const std::string& s) {
            push_u64(static_cast<std::uint64_t>(s.size()));
            buf.insert(buf.end(), s.begin(), s.end());
        };
        push_u32(0x46554747u); // GGUF
        push_u32(3u);
        push_u64(1u); // 1 tensor
        push_u64(4u); // 4 kvs
        push_str("general.architecture"); push_u32(8u); push_str("llama");
        push_str("llama.block_count"); push_u32(4u); push_u32(1u);
        push_str("llama.embedding_length"); push_u32(4u); push_u32(1024u);
        push_str("llama.attention.head_count"); push_u32(4u); push_u32(8u);
        push_str("blk.0.attn_k.weight"); push_u32(2u); push_u64(256u); push_u64(256u); push_u32(12u); push_u64(0u);

        {
            std::ofstream out(fpath, std::ios::binary);
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }

        const auto rf = run_exe("--gguf \"" + fpath.string() + "\" --ctx 4096 --kv q8_0 --json --redact-procs --include-software");
        check(rf.launched, "--gguf <file> --json launched");
        check(rf.exit_code == 0 || rf.exit_code == 2 || rf.exit_code == 3, "--gguf <file> exit code valid");
        JsonValidator vf(rf.stdout_text);
        check(vf.validate(), "--gguf <file> --json is strict valid RFC 8259 JSON");
        check(rf.stdout_text.find("\"gguf_models\"") != std::string::npos, "--gguf <file> emits gguf_models");
        check(rf.stdout_text.find("\"mini_fixture.gguf\"") != std::string::npos, "--gguf <file> includes basename");

        const auto rd = run_exe("--gguf \"" + fdir.string() + "\" --json --redact-procs --include-software");
        check(rd.launched, "--gguf <dir> --json launched");
        JsonValidator vd(rd.stdout_text);
        check(vd.validate(), "--gguf <dir> --json is strict valid RFC 8259 JSON");
        check(rd.stdout_text.find("\"gguf_is_directory\": true") != std::string::npos, "--gguf <dir> flags directory mode");

        std::error_code ec;
        std::filesystem::remove_all(fdir, ec);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " test check(s) failed.\n";
        return 1;
    }
    std::cout << "test_json_and_cli: ALL PASSED\n";
    return 0;
}
