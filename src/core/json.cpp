// Implementation of the minimal ordered JSON value type.
// Shared, platform-independent code: no OS-specific headers here.
#include "core/json.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mj {
namespace {

void append_indent(std::string& out, int indent, int depth) {
    if (indent > 0) {
        out.append(static_cast<size_t>(indent) * static_cast<size_t>(depth), ' ');
    }
}

void append_break(std::string& out, int indent, int depth) {
    if (indent > 0) {
        out.push_back('\n');
        append_indent(out, indent, depth);
    }
}

} // namespace

Value& Value::operator[](const std::string& key) {
    type_ = Type::Object;
    for (auto& kv : object_) {
        if (kv.first == key) return kv.second;
    }
    object_.emplace_back(key, Value());
    return object_.back().second;
}

const Value* Value::find(const std::string& key) const {
    for (const auto& kv : object_) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

void Value::set(const std::string& key, Value value) {
    type_ = Type::Object;
    for (auto& kv : object_) {
        if (kv.first == key) {
            kv.second = std::move(value);
            return;
        }
    }
    object_.emplace_back(key, std::move(value));
}

bool Value::has_key(const std::string& key) const { return find(key) != nullptr; }

void Value::escape_string(const std::string& s, std::string& out) const {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}
void Value::dump_to(std::string& out, int indent, int depth) const {
    switch (type_) {
        case Type::Null:
            out += "null";
            break;
        case Type::Bool:
            out += bool_ ? "true" : "false";
            break;
        case Type::Number: {
            char buf[40];
            if (is_integer_) {
                std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(number_));
            } else {
                std::snprintf(buf, sizeof(buf), "%.17g", number_);
            }
            out += buf;
            break;
        }
        case Type::String:
            escape_string(string_, out);
            break;
        case Type::Array: {
            if (array_.empty()) {
                out += "[]";
                break;
            }
            out.push_back('[');
            for (size_t i = 0; i < array_.size(); ++i) {
                if (i != 0) out.push_back(',');
                append_break(out, indent, depth + 1);
                array_[i].dump_to(out, indent, depth + 1);
            }
            append_break(out, indent, depth);
            out.push_back(']');
            break;
        }
        case Type::Object: {
            if (object_.empty()) {
                out += "{}";
                break;
            }
            out.push_back('{');
            for (size_t i = 0; i < object_.size(); ++i) {
                if (i != 0) out.push_back(',');
                append_break(out, indent, depth + 1);
                escape_string(object_[i].first, out);
                out.push_back(':');
                if (indent > 0) out.push_back(' ');
                object_[i].second.dump_to(out, indent, depth + 1);
            }
            append_break(out, indent, depth);
            out.push_back('}');
            break;
        }
    }
}

std::string Value::dump(int indent) const {
    std::string out;
    dump_to(out, indent, 0);
    if (indent > 0) out.push_back('\n');
    return out;
}

bool Value::equal_repr(const std::string& a, const std::string& b) {
    Value va;
    Value vb;
    std::string ea;
    std::string eb;
    if (!parse(a, va, ea)) return false;
    if (!parse(b, vb, eb)) return false;
    return va.dump(2) == vb.dump(2);
}

namespace {

struct Parser {
    const std::string& s;
    size_t i = 0;
    std::string error;

    explicit Parser(const std::string& text) : s(text) {}

    void skip_ws() {
        while (i < s.size()) {
            const char c = s[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++i;
            } else {
                break;
            }
        }
    }

    bool fail(const std::string& msg) {
        if (error.empty()) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "offset %zu: %s", i, msg.c_str());
            error = buf;
        }
        return false;
    }

    bool expect(char c) {
        skip_ws();
        if (i < s.size() && s[i] == c) {
            ++i;
            return true;
        }
        return fail(std::string("expected '") + c + "'");
    }

    bool literal(const char* lit) {
        const size_t n = std::strlen(lit);
        if (s.compare(i, n, lit) == 0) {
            i += n;
            return true;
        }
        return fail(std::string("expected '") + lit + "'");
    }

    static bool append_utf8(std::string& out, unsigned cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return true;
    }

    unsigned hex4_at(size_t at, bool& ok);
    bool parse_string(std::string& out);
    bool parse_number(Value& out);
    bool parse_array(Value& out);
    bool parse_object(Value& out);
    bool parse_value(Value& out);
};
unsigned Parser::hex4_at(size_t at, bool& ok) {
    ok = false;
    if (at + 4 > s.size()) return 0;
    unsigned cp = 0;
    for (int k = 0; k < 4; ++k) {
        const char h = s[at + static_cast<size_t>(k)];
        unsigned d;
        if (h >= '0' && h <= '9') d = static_cast<unsigned>(h - '0');
        else if (h >= 'a' && h <= 'f') d = static_cast<unsigned>(h - 'a') + 10u;
        else if (h >= 'A' && h <= 'F') d = static_cast<unsigned>(h - 'A') + 10u;
        else return 0;
        cp = cp * 16u + d;
    }
    ok = true;
    return cp;
}

bool Parser::parse_string(std::string& out) {
    if (!expect('"')) return false;
    out.clear();
    for (;;) {
        if (i >= s.size()) return fail("unterminated string");
        const char c = s[i++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i >= s.size()) return fail("unterminated escape sequence");
        const char e = s[i++];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                bool ok = false;
                unsigned cp = hex4_at(i, ok);
                if (!ok) return fail("invalid \\u escape");
                i += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    bool ok2 = false;
                    unsigned lo = 0;
                    if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        lo = hex4_at(i + 2, ok2);
                    }
                    if (ok2 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        i += 6;
                    }
                }
                append_utf8(out, cp);
                break;
            }
            default:
                return fail("invalid escape character");
        }
    }
}

bool Parser::parse_number(Value& out) {
    const size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    bool digits = false;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        ++i;
        digits = true;
    }
    bool is_float = false;
    if (i < s.size() && s[i] == '.') {
        is_float = true;
        ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            ++i;
            digits = true;
        }
    }
    if (digits && i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        is_float = true;
        ++i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (!digits) return fail("invalid number");
    const std::string tok = s.substr(start, i - start);
    char* end = nullptr;
    if (!is_float) {
        errno = 0;
        const long long ll = std::strtoll(tok.c_str(), &end, 10);
        if (end != tok.c_str() + tok.size()) return fail("integer parse error");
        if (errno == ERANGE) {
            out = Value::number(std::strtod(tok.c_str(), &end));
        } else {
            out = Value::integer(ll);
        }
        return true;
    }
    const double d = std::strtod(tok.c_str(), &end);
    if (end != tok.c_str() + tok.size()) return fail("float parse error");
    out = Value::number(d);
    return true;
}
bool Parser::parse_array(Value& out) {
    if (!expect('[')) return false;
    out = Value::array();
    skip_ws();
    if (i < s.size() && s[i] == ']') {
        ++i;
        return true;
    }
    for (;;) {
        Value item;
        if (!parse_value(item)) return false;
        out.push_back(std::move(item));
        skip_ws();
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        if (i < s.size() && s[i] == ']') {
            ++i;
            return true;
        }
        return fail("expected ',' or ']' in array");
    }
}

bool Parser::parse_object(Value& out) {
    if (!expect('{')) return false;
    out = Value::object();
    skip_ws();
    if (i < s.size() && s[i] == '}') {
        ++i;
        return true;
    }
    for (;;) {
        skip_ws();
        std::string key;
        if (!parse_string(key)) return false;
        if (!expect(':')) return false;
        Value val;
        if (!parse_value(val)) return false;
        out.set(key, std::move(val));
        skip_ws();
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        if (i < s.size() && s[i] == '}') {
            ++i;
            return true;
        }
        return fail("expected ',' or '}' in object");
    }
}

bool Parser::parse_value(Value& out) {
    skip_ws();
    if (i >= s.size()) return fail("unexpected end of input");
    const char c = s[i];
    if (c == '{') return parse_object(out);
    if (c == '[') return parse_array(out);
    if (c == '"') {
        std::string str;
        if (!parse_string(str)) return false;
        out = Value::string(std::move(str));
        return true;
    }
    if (c == 't') {
        if (!literal("true")) return false;
        out = Value::boolean(true);
        return true;
    }
    if (c == 'f') {
        if (!literal("false")) return false;
        out = Value::boolean(false);
        return true;
    }
    if (c == 'n') {
        if (!literal("null")) return false;
        out = Value::null();
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
    return fail("unexpected character");
}

} // namespace

bool parse(const std::string& text, Value& out, std::string& error) {
    Parser p(text);
    if (!p.parse_value(out)) {
        error = p.error.empty() ? "parse error" : p.error;
        return false;
    }
    p.skip_ws();
    if (p.i != text.size()) {
        error = "trailing characters after JSON value";
        return false;
    }
    return true;
}

} // namespace mj