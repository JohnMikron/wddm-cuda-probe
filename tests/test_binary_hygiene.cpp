#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef WDDM_PROBE_EXE_PATH
#error "WDDM_PROBE_EXE_PATH must be defined by CMake"
#endif

namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string to_utf16le_bytes(const std::string& ascii) {
    std::string out;
    out.reserve(ascii.size() * 2);
    for (unsigned char c : ascii) {
        out.push_back(static_cast<char>(c));
        out.push_back('\0');
    }
    return out;
}

void add_env_token(std::vector<std::string>& tokens, const char* var_name) {
    char* val = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&val, &len, var_name) == 0 && val != nullptr) {
        std::string s(val);
        std::free(val);
        // Require >= 5 chars to avoid accidental matches against short generic substrings.
        if (s.size() >= 5) {
            tokens.push_back(s);
        }
    }
}

void add_extra_tokens(std::vector<std::string>& tokens) {
    char* val = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&val, &len, "WDDM_PROBE_FORBIDDEN_TOKENS") == 0 && val != nullptr) {
        std::string s(val);
        std::free(val);
        std::size_t start = 0;
        while (start < s.size()) {
            const std::size_t sep = s.find(';', start);
            const std::string part = s.substr(start, sep == std::string::npos ? std::string::npos : sep - start);
            if (part.size() >= 3) {
                tokens.push_back(part);
            }
            if (sep == std::string::npos) break;
            start = sep + 1;
        }
    }
}

bool contains_bytes(const std::string& haystack, const std::string& needle) {
    return !needle.empty() && haystack.find(needle) != std::string::npos;
}

} // namespace

int main() {
    std::ifstream f(WDDM_PROBE_EXE_PATH, std::ios::binary);
    if (!f) {
        std::cerr << "[FAIL] Unable to open binary: " << WDDM_PROBE_EXE_PATH << "\n";
        return 1;
    }

    const std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (raw.size() < 4096) {
        std::cerr << "[FAIL] Binary unexpectedly small: " << raw.size() << " bytes\n";
        return 1;
    }

    const std::string raw_lower = to_lower_ascii(raw);

    // Static generic hygiene checks (zero PII hardcoded in repository source).
    std::vector<std::string> forbidden_ci = {
        "c:\\users\\",
        "c:/users/",
        "desktop-"
    };
    add_env_token(forbidden_ci, "USERNAME");
    add_env_token(forbidden_ci, "COMPUTERNAME");
    add_extra_tokens(forbidden_ci);

    const std::vector<std::string> forbidden_exact = {
        "UPX!",
        "UPX0",
        "UPX1"
    };

    int failures = 0;
    for (const auto& tok : forbidden_ci) {
        const std::string lo = to_lower_ascii(tok);
        const std::string lo_u16 = to_utf16le_bytes(lo);
        if (contains_bytes(raw_lower, lo) || contains_bytes(raw_lower, lo_u16)) {
            std::cerr << "[FAIL] Forbidden hygiene token found in binary (len=" << tok.size() << ")\n";
            ++failures;
        }
    }

    for (const auto& sig : forbidden_exact) {
        if (contains_bytes(raw, sig)) {
            std::cerr << "[FAIL] Packer signature found in binary: " << sig << "\n";
            ++failures;
        }
    }

    if (failures > 0) {
        std::cerr << failures << " binary hygiene check(s) failed.\n";
        return 1;
    }

    std::cout << "test_binary_hygiene: ALL PASSED (" << raw.size() << " bytes scanned, 0 leaks, 0 packer signatures)\n";
    return 0;
}
