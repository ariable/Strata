// src/grammar/vocab_json.cpp - Strict minimal JSON reader for tokenizer vocab.json and token_type.json.
#include "vocab_json_internal.hpp"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>

namespace strata::grammar::detail {
namespace {

void append_utf8(uint32_t cp, std::string& out) {
    if (cp >= 0xD800u && cp <= 0xDFFFu) {
        // Unpaired UTF-16 surrogate: replace with U+FFFD rather than emitting invalid CESU-8.
        cp = 0xFFFDu;
    }
    if (cp <= 0x7Fu) {
        out.push_back((char) cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char) (0xC0u | (cp >> 6)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char) (0xE0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back((char) (0xF0u | (cp >> 18)));
        out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

bool hex_val(char c, uint32_t& v) {
    if (c >= '0' && c <= '9') { v = (uint32_t) (c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { v = (uint32_t) (c - 'a' + 10); return true; }
    if (c >= 'A' && c <= 'F') { v = (uint32_t) (c - 'A' + 10); return true; }
    return false;
}

bool parse_hex4(const std::string& s, size_t& pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t d = 0;
        if (!hex_val(s[pos + (size_t) i], d)) return false;
        v = (v << 4) | d;
    }
    pos += 4;
    out = v;
    return true;
}

void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size()) {
        const unsigned char c = (unsigned char) s[pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
        else break;
    }
}

bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (pos >= s.size()) return false;
        const char esc = s[pos++];
        switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parse_hex4(s, pos, cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                    size_t save = pos;
                    pos += 2;
                    uint32_t low = 0;
                    if (parse_hex4(s, pos, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else {
                        pos = save;
                    }
                }
                append_utf8(cp, out);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

bool parse_json_int(const std::string& s, size_t& pos, int64_t& out) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    bool neg = false;
    if (s[pos] == '-') { neg = true; ++pos; }
    if (pos >= s.size() || !std::isdigit((unsigned char) s[pos])) return false;
    uint64_t v = 0;
    const uint64_t limit = neg ? ((uint64_t) std::numeric_limits<int64_t>::max() + 1ull)
                               : (uint64_t) std::numeric_limits<int64_t>::max();
    while (pos < s.size() && std::isdigit((unsigned char) s[pos])) {
        const uint64_t d = (uint64_t) (s[pos++] - '0');
        if (v > (limit - d) / 10ull) return false;
        v = v * 10ull + d;
    }
    if (neg) {
        out = (v == (uint64_t) std::numeric_limits<int64_t>::max() + 1ull)
                  ? std::numeric_limits<int64_t>::min()
                  : -(int64_t) v;
    } else {
        out = (int64_t) v;
    }
    return true;
}

}  // namespace

bool read_file_bytes(const std::string& path, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    if (ifs.bad()) {
        err = "failed reading " + path;
        return false;
    }
    return true;
}

bool parse_vocab_json(const std::string& json_text, int n_vocab, std::vector<std::string>& out, std::string& err) {
    if (n_vocab <= 0) {
        err = "vocab.json invalid n_vocab";
        return false;
    }
    out.assign((size_t) n_vocab, std::string());
    size_t pos = 0;
    skip_ws(json_text, pos);
    if (pos >= json_text.size() || json_text[pos] != '{') {
        err = "vocab.json must be a JSON object";
        return false;
    }
    ++pos;
    skip_ws(json_text, pos);
    if (pos < json_text.size() && json_text[pos] == '}') {
        err = "vocab.json is empty";
        return false;
    }
    int count = 0;
    std::string key;
    while (pos < json_text.size()) {
        skip_ws(json_text, pos);
        if (!parse_json_string(json_text, pos, key)) {
            err = "vocab.json parse error reading token key";
            return false;
        }
        skip_ws(json_text, pos);
        if (pos >= json_text.size() || json_text[pos] != ':') {
            err = "vocab.json parse error expecting ':'";
            return false;
        }
        ++pos;
        int64_t tid = -1;
        if (!parse_json_int(json_text, pos, tid)) {
            err = "vocab.json parse error reading token id";
            return false;
        }
        if (tid >= 0 && tid < (int64_t) n_vocab) {
            out[(size_t) tid] = std::move(key);
            ++count;
        }
        skip_ws(json_text, pos);
        if (pos < json_text.size() && json_text[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < json_text.size() && json_text[pos] == '}') {
            ++pos;
            skip_ws(json_text, pos);
            if (pos != json_text.size()) {
                err = "vocab.json has trailing non-whitespace characters";
                return false;
            }
            if (count == 0) {
                err = "vocab.json contained no valid token entries";
                return false;
            }
            return true;
        }
        err = "vocab.json parse error expecting ',' or '}'";
        return false;
    }
    err = "vocab.json unexpected EOF";
    return false;
}

bool parse_token_type_json(const std::string& json_text, std::vector<int>& out) {
    out.clear();
    size_t pos = 0;
    skip_ws(json_text, pos);
    if (pos >= json_text.size() || json_text[pos] != '[') return false;
    ++pos;
    skip_ws(json_text, pos);
    if (pos < json_text.size() && json_text[pos] == ']') {
        ++pos;
        skip_ws(json_text, pos);
        return pos == json_text.size();
    }
    while (pos < json_text.size()) {
        int64_t val = 0;
        if (!parse_json_int(json_text, pos, val)) return false;
        out.push_back((int) val);
        skip_ws(json_text, pos);
        if (pos < json_text.size() && json_text[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < json_text.size() && json_text[pos] == ']') {
            ++pos;
            skip_ws(json_text, pos);
            return pos == json_text.size();
        }
        return false;
    }
    return false;
}

}  // namespace strata::grammar::detail
