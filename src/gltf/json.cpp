/**
 * @file
 * @brief json_parse(): recursive descent over the text, the depth limited by JSON_MAX_DEPTH
 */

#include "json.hpp"
#include "../render/c_numbers.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace openrast {

namespace {

const json_t NULL_VALUE{};

struct parser_t {
    const char *begin;
    const char *p;
    const char *end;
    const char *problem = nullptr; // why it failed, at p

    bool fail(const char *why) {
        problem = why;
        return false;
    }

    void skip_space() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool literal(const char *word) {
        const size_t length = std::strlen(word);
        if (static_cast<size_t>(end - p) < length || std::memcmp(p, word, length) != 0) return fail("expected a value");
        p += length;
        return true;
    }

    static int hex_digit(const char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    // the 4 hex digits after \u
    bool code_unit(uint32_t *out) {
        if (end - p < 4) return fail("expected 4 hex digits after \\u");
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const int digit = hex_digit(p[i]);
            if (digit < 0) return fail("expected 4 hex digits after \\u");
            value = value * 16 + static_cast<uint32_t>(digit);
        }
        p += 4;
        *out = value;
        return true;
    }

    static void append_utf8(std::string *out, const uint32_t c) {
        if (c < 0x80) {
            out->push_back(static_cast<char>(c));
        } else if (c < 0x800) {
            out->push_back(static_cast<char>(0xC0 | (c >> 6)));
            out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            out->push_back(static_cast<char>(0xE0 | (c >> 12)));
            out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else {
            out->push_back(static_cast<char>(0xF0 | (c >> 18)));
            out->push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
        }
    }

    // p is at the opening quote
    bool string(std::string *out) {
        ++p;
        while (true) {
            // the plain part in one go
            const char *run = p;
            while (p < end && *p != '"' && *p != '\\' && static_cast<unsigned char>(*p) >= 0x20) ++p;
            out->append(run, static_cast<size_t>(p - run));

            if (p == end) return fail("a string that doesn't end");
            if (*p == '"') {
                ++p;
                return true;
            }
            if (*p != '\\') return fail("a control character in a string, it needs an escape");

            ++p;
            if (p == end) return fail("a string that doesn't end");
            const char escape = *p++;
            switch (escape) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    uint32_t c;
                    if (!code_unit(&c)) return false;
                    if (c >= 0xD800 && c <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        // a surrogate pair is one character beyond 0xFFFF
                        const char *pair = p;
                        p += 2;
                        uint32_t low;
                        if (!code_unit(&low)) return false;
                        if (low >= 0xDC00 && low <= 0xDFFF) {
                            c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
                        } else {
                            p = pair; // the second one is a character of its own
                        }
                    }
                    // a surrogate on its own is no character, JSON still allows it
                    if (c >= 0xD800 && c <= 0xDFFF) c = 0xFFFD;
                    append_utf8(out, c);
                    break;
                }
                default:
                    --p;
                    return fail("an unknown escape in a string");
            }
        }
    }

    static bool is_digit(const char c) { return c >= '0' && c <= '9'; }

    bool number(double *out) {
        const char *start = p;
        if (p < end && *p == '-') ++p;
        if (p == end || !is_digit(*p)) return fail("expected a value");
        if (*p == '0') {
            ++p;
        } else {
            while (p < end && is_digit(*p)) ++p;
        }
        if (p < end && *p == '.') {
            ++p;
            if (p == end || !is_digit(*p)) return fail("expected a digit after the decimal point");
            while (p < end && is_digit(*p)) ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            if (p == end || !is_digit(*p)) return fail("expected a digit in the exponent");
            while (p < end && is_digit(*p)) ++p;
        }

        // strtod() needs the number to end in a '\0', which the text may not have right after it
        const std::string copy(start, static_cast<size_t>(p - start));
        *out = std::strtod(copy.c_str(), nullptr);
        return true;
    }

    bool value(json_t *out, const int depth) {
        if (depth > JSON_MAX_DEPTH) return fail("arrays and objects nested too deep");
        skip_space();
        if (p == end) return fail("expected a value");

        switch (*p) {
            case '{': {
                out->kind = json_t::OBJECT;
                ++p;
                skip_space();
                if (p < end && *p == '}') {
                    ++p;
                    return true;
                }
                while (true) {
                    skip_space();
                    if (p == end || *p != '"') return fail("expected a member name in quotes");
                    out->members.emplace_back();
                    std::pair<std::string, json_t> &member = out->members.back();
                    if (!string(&member.first)) return false;
                    skip_space();
                    if (p == end || *p != ':') return fail("expected ':' after the member name");
                    ++p;
                    if (!value(&member.second, depth + 1)) return false;
                    skip_space();
                    if (p < end && *p == ',') {
                        ++p;
                        continue;
                    }
                    if (p < end && *p == '}') {
                        ++p;
                        // sorted by name, so operator[] finds a member in log n steps also in a huge object
                        std::stable_sort(out->members.begin(), out->members.end(),
                                         [](const std::pair<std::string, json_t> &a, const std::pair<std::string, json_t> &b) {
                                             return a.first < b.first;
                                         });
                        return true;
                    }
                    return fail("expected ',' or '}' after a member");
                }
            }
            case '[': {
                out->kind = json_t::ARRAY;
                ++p;
                skip_space();
                if (p < end && *p == ']') {
                    ++p;
                    return true;
                }
                while (true) {
                    out->items.emplace_back();
                    if (!value(&out->items.back(), depth + 1)) return false;
                    skip_space();
                    if (p < end && *p == ',') {
                        ++p;
                        continue;
                    }
                    if (p < end && *p == ']') {
                        ++p;
                        return true;
                    }
                    return fail("expected ',' or ']' after an item");
                }
            }
            case '"':
                out->kind = json_t::STRING;
                return string(&out->string);
            case 't':
                out->kind = json_t::BOOLEAN;
                out->boolean = true;
                return literal("true");
            case 'f':
                out->kind = json_t::BOOLEAN;
                return literal("false");
            case 'n':
                return literal("null");
            default:
                out->kind = json_t::NUMBER;
                return number(&out->number);
        }
    }
};

} // namespace

const json_t &json_t::operator[](const char *key) const {
    if (kind != OBJECT) return NULL_VALUE;
    // the members are sorted by name, the last of several with this name is right before the first with a later one
    const auto later = std::upper_bound(members.begin(), members.end(), key,
                                        [](const char *k, const std::pair<std::string, json_t> &member) {
                                            return member.first.compare(k) > 0;
                                        });
    if (later == members.begin() || (later - 1)->first != key) return NULL_VALUE;
    return (later - 1)->second;
}

const json_t &json_t::operator[](const size_t i) const {
    return kind == ARRAY && i < items.size() ? items[i] : NULL_VALUE;
}

size_t json_t::size() const {
    return kind == ARRAY ? items.size() : (kind == OBJECT ? members.size() : 0);
}

bool json_parse(const char *text, const size_t size, json_t *out, std::string *error) {
    *out = json_t{};
    const c_numbers_t c_numbers;

    parser_t parser{text, text, text + size};
    if (size >= 3 && std::memcmp(text, "\xEF\xBB\xBF", 3) == 0) parser.p += 3;

    bool ok = parser.value(out, 1);
    if (ok) {
        parser.skip_space();
        if (parser.p != parser.end) ok = parser.fail("more after the end of the JSON value");
    }
    if (ok) return true;

    // where, counted in lines and bytes from 1
    size_t line = 1;
    const char *line_start = text;
    for (const char *c = text; c < parser.p; ++c) {
        if (*c == '\n') {
            ++line;
            line_start = c + 1;
        }
    }
    *error = "line " + std::to_string(line) + ", column " + std::to_string(parser.p - line_start + 1) + ": " + parser.problem;
    *out = json_t{};
    return false;
}

} // namespace openrast
