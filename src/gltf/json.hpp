#pragma once

/**
 * @file
 * @brief a JSON parser (RFC 8259) for the glTF loader: the whole document becomes a tree of json_t
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace openrast {

/**
 * @brief how deep json_parse() lets arrays and objects nest, deeper ones fail instead of using up the stack
 */
constexpr int JSON_MAX_DEPTH = 128;

/**
 * @brief one JSON value. objects keep their members sorted by name (bytewise), members with the same name in the order
 *        of the text
 */
struct json_t {
    enum kind_t : uint8_t { NUL, BOOLEAN, NUMBER, STRING, ARRAY, OBJECT };

    kind_t kind = NUL;
    bool boolean = false;
    double number = 0.0;    // can be inf for numbers like 1e999, which JSON allows
    std::string string;     // UTF-8, escapes resolved
    std::vector<json_t> items;                           // of an array
    std::vector<std::pair<std::string, json_t>> members; // of an object, sorted by name

    /**
     * @return the member called key, the last one when there are several, a null value when there is none or this is
     *         no object. takes log n steps for n members
     */
    const json_t &operator[](const char *key) const;

    /**
     * @return item i of an array, a null value past its end or when this is no array
     */
    const json_t &operator[](size_t i) const;

    /**
     * @brief the same for an int, so that v[0] isn't taken for a null name: a null value for i < 0
     */
    const json_t &operator[](const int i) const { return (*this)[i < 0 ? SIZE_MAX : static_cast<size_t>(i)]; }

    /**
     * @return the number of items of an array or members of an object, 0 for everything else
     */
    size_t size() const;

    bool is_null() const { return kind == NUL; }
    bool is_number() const { return kind == NUMBER; }
    bool is_string() const { return kind == STRING; }
    bool is_array() const { return kind == ARRAY; }
    bool is_object() const { return kind == OBJECT; }

    double number_or(const double fallback) const { return kind == NUMBER ? number : fallback; }
};

/**
 * @brief parses a whole JSON text. a byte order mark at the start is skipped, numbers are read with a '.' as the
 *        decimal point whatever the locale
 * @return false when the text isn't JSON or nests deeper than JSON_MAX_DEPTH, error then says why and where (line
 *         and column)
 */
bool json_parse(const char *text, size_t size, json_t *out, std::string *error);

} // namespace openrast
