#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace wddm_probe {

// Zero-dependency deterministic RFC 8259 JSON serializer (pretty-printed, 2-space indent).
class JsonWriter {
public:
    JsonWriter() = default;

    std::string str() const { return out_; }

    void begin_object() {
        before_value();
        out_.push_back('{');
        stack_.push_back(Frame{true, true});
    }

    void end_object() {
        Frame f = stack_.back();
        stack_.pop_back();
        if (!f.empty) {
            out_.push_back('\n');
            indent();
        }
        out_.push_back('}');
    }

    void begin_array() {
        before_value();
        out_.push_back('[');
        stack_.push_back(Frame{false, true});
    }

    void end_array() {
        Frame f = stack_.back();
        stack_.pop_back();
        if (!f.empty) {
            out_.push_back('\n');
            indent();
        }
        out_.push_back(']');
    }

    void key(std::string_view k) {
        Frame& f = stack_.back();
        if (!f.empty) {
            out_.push_back(',');
        }
        out_.push_back('\n');
        indent();
        append_escaped_string(k);
        out_.append(": ");
        f.empty = false;
        expect_value_ = true;
    }

    void value_null() {
        before_value();
        out_.append("null");
    }

    void value_bool(bool v) {
        before_value();
        out_.append(v ? "true" : "false");
    }

    void value_int(std::int64_t v) {
        before_value();
        out_.append(std::to_string(v));
    }

    void value_uint(std::uint64_t v) {
        before_value();
        out_.append(std::to_string(v));
    }

    void value_double(double v, int precision = 2) {
        before_value();
        if (!std::isfinite(v)) {
            out_.append("null");
            return;
        }
        char buf[64]{};
        std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
        out_.append(buf);
    }

    void value_string(std::string_view s) {
        before_value();
        append_escaped_string(s);
    }

    void kv_null(std::string_view k) { key(k); value_null(); }
    void kv_bool(std::string_view k, bool v) { key(k); value_bool(v); }
    void kv_int(std::string_view k, std::int64_t v) { key(k); value_int(v); }
    void kv_uint(std::string_view k, std::uint64_t v) { key(k); value_uint(v); }
    void kv_double(std::string_view k, double v, int precision = 2) { key(k); value_double(v, precision); }
    void kv_string(std::string_view k, std::string_view v) { key(k); value_string(v); }

private:
    struct Frame {
        bool is_object;
        bool empty;
    };

    void indent() {
        for (std::size_t i = 0; i < stack_.size(); ++i) {
            out_.append("  ");
        }
    }

    void before_value() {
        if (expect_value_) {
            expect_value_ = false;
            return;
        }
        if (!stack_.empty() && !stack_.back().is_object) {
            Frame& f = stack_.back();
            if (!f.empty) {
                out_.push_back(',');
            }
            out_.push_back('\n');
            indent();
            f.empty = false;
        }
    }

    void append_escaped_string(std::string_view s) {
        out_.push_back('"');
        for (unsigned char ch : s) {
            switch (ch) {
                case '"':  out_.append("\\\""); break;
                case '\\': out_.append("\\\\"); break;
                case '\b': out_.append("\\b"); break;
                case '\f': out_.append("\\f"); break;
                case '\n': out_.append("\\n"); break;
                case '\r': out_.append("\\r"); break;
                case '\t': out_.append("\\t"); break;
                default:
                    if (ch < 0x20u) {
                        char esc[8]{};
                        std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned int>(ch));
                        out_.append(esc);
                    } else {
                        out_.push_back(static_cast<char>(ch));
                    }
                    break;
            }
        }
        out_.push_back('"');
    }

    std::string out_;
    std::vector<Frame> stack_;
    bool expect_value_ = false;
};

} // namespace wddm_probe
