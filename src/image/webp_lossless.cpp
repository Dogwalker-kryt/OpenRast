/**
 * @file
 * @brief lossless webp, and the alpha of the lossy one, which is stored the same way
 */

#include "webp.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace openrast::webp {

namespace {

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

// ---- reading ----

/**
 * @brief bits from the lowest of a byte to the highest
 */
struct bit_reader_t {
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t at = 0; // goes on after the end, zeros follow there
    uint64_t bits = 0;
    int count = 0;

    /**
     * @brief at least 56 bits in the buffer
     */
    __attribute__((always_inline)) void refill() {
        if (__builtin_expect(size - at >= 8 && at < size, 1)) {
            uint64_t next;
            std::memcpy(&next, data + at, 8);
            bits |= next << count;
            at += static_cast<size_t>((63 - count) >> 3);
            count |= 56;
            return;
        }
        for (; count <= 56; count += 8, ++at) {
            if (at < size) bits |= uint64_t{data[at]} << count;
        }
    }

    __attribute__((always_inline)) void skip(const int n) {
        bits >>= n;
        count -= n;
    }

    __attribute__((always_inline)) uint32_t take(const int n) {
        const auto v = static_cast<uint32_t>(bits & ((uint64_t{1} << n) - 1));
        skip(n);
        return v;
    }

    /**
     * @param n up to 32
     */
    uint32_t number(const int n) {
        if (count < n) refill();
        return take(n);
    }

    bool past_end() const { return at > size && at * 8 - static_cast<size_t>(count) > size * 8; }
};

// ---- huffman codes ----

constexpr int LONGEST_CODE = 15;
constexpr int FIRST_BITS = 8;

/**
 * @brief looks at up to FIRST_BITS bits at once. codes that are longer have a second table for the rest
 */
struct code_t {
    size_t table = 0;  // where it begins in tables_t. symbol << 8 | length, or where the second table begins << 8 | FIRST_BITS + its bits
    uint32_t mask = 0; // for the bits to look at
};

using tables_t = std::vector<uint32_t>;

/**
 * @brief makes the tables of a code from the lengths of all symbols
 * @return false when not every sequence of bits has exactly one meaning
 */
bool build_code(const uint8_t *lengths, const int symbols, tables_t *tables, code_t *code) {
    int counts[LONGEST_CODE + 1] = {};
    for (int i = 0; i < symbols; ++i) ++counts[lengths[i]];
    const int used = symbols - counts[0];
    if (used == 0) return false;
    code->table = tables->size();
    if (used == 1) {
        // needs no bits at all
        const auto symbol = static_cast<uint32_t>(std::find_if(lengths, lengths + symbols, [](const uint8_t length) { return length != 0; }) - lengths);
        tables->push_back(symbol << 8);
        code->mask = 0;
        return true;
    }

    int longest = LONGEST_CODE;
    while (counts[longest] == 0) --longest;
    int first[LONGEST_CODE + 2] = {}; // code of each length
    int open = 1;
    for (int length = 1, next = 0; length <= longest; ++length) {
        first[length] = next;
        open = 2 * open - counts[length]; // stays below 0 once there are too many
        next = (next + counts[length]) << 1;
    }
    if (open != 0) return false;

    const int first_bits = std::min(longest, FIRST_BITS);
    code->mask = (1u << first_bits) - 1;
    tables->resize(tables->size() + (size_t{1} << first_bits));
    const auto reversed = [](const int value, const int bits) {
        uint32_t r = 0;
        for (int i = 0; i < bits; ++i) r |= static_cast<uint32_t>(value >> i & 1) << (bits - 1 - i);
        return r;
    };
    // the bits of the second tables: the longest code that begins like that. codes get longer one after the other, so the last one counts
    uint8_t more[1 << FIRST_BITS] = {};
    if (longest > FIRST_BITS) {
        int next[LONGEST_CODE + 2];
        std::copy(std::begin(first), std::end(first), next);
        for (int length = FIRST_BITS + 1; length <= longest; ++length) {
            for (int i = 0; i < counts[length]; ++i) {
                more[reversed(next[length]++ >> (length - FIRST_BITS), FIRST_BITS)] = static_cast<uint8_t>(length - FIRST_BITS);
            }
        }
        for (uint32_t i = 0; i < 1u << FIRST_BITS; ++i) {
            if (more[i] == 0) continue;
            (*tables)[code->table + i] = static_cast<uint32_t>(tables->size() - code->table) << 8 | static_cast<uint32_t>(FIRST_BITS + more[i]);
            tables->resize(tables->size() + (size_t{1} << more[i]));
        }
    }
    uint32_t *table = tables->data() + code->table;
    for (int symbol = 0; symbol < symbols; ++symbol) {
        const int length = lengths[symbol];
        if (length == 0) continue;
        const uint32_t bits = reversed(first[length]++, length), entry = static_cast<uint32_t>(symbol) << 8;
        if (length <= FIRST_BITS) {
            for (uint32_t i = bits; i < 1u << first_bits; i += 1u << length) table[i] = entry | static_cast<uint32_t>(length);
        } else {
            const uint32_t begin = bits & ((1u << FIRST_BITS) - 1), rest = bits >> FIRST_BITS;
            uint32_t *second = table + (table[begin] >> 8);
            for (uint32_t i = rest; i < 1u << more[begin]; i += 1u << (length - FIRST_BITS)) second[i] = entry | static_cast<uint32_t>(length - FIRST_BITS);
        }
    }
    return true;
}

/**
 * @brief needs LONGEST_CODE bits in the buffer
 */
__attribute__((always_inline)) inline uint32_t read_symbol(bit_reader_t &r, const uint32_t *table, const uint32_t mask) {
    uint32_t entry = table[r.bits & mask];
    if (__builtin_expect((entry & 0xFF) > FIRST_BITS, 0)) {
        r.skip(FIRST_BITS);
        entry = table[(entry >> 8) + (r.bits & ((1u << ((entry & 0xFF) - FIRST_BITS)) - 1))];
    }
    r.skip(static_cast<int>(entry & 0xFF));
    return entry >> 8;
}

constexpr int LITERALS = 256, LENGTHS = 24, DISTANCES = 40; // symbols: a green, how many pixels to copy, from how far away

/**
 * @brief reads the lengths of the symbols and makes the code from them
 */
bool read_code(bit_reader_t &r, const int symbols, tables_t *tables, code_t *code) {
    uint8_t lengths[LITERALS + LENGTHS + (1 << 11)] = {};
    if (r.number(1)) {
        // one or two symbols
        const bool two = r.number(1), long_first = r.number(1);
        lengths[r.number(long_first ? 8 : 1)] = 1;
        if (two) lengths[r.number(8)] = 1;
        return build_code(lengths, symbols, tables, code);
    }

    // the lengths are in a code of their own, and the lengths of that one are three bits each
    constexpr int LENGTH_SYMBOLS = 19;
    constexpr uint8_t ORDER[LENGTH_SYMBOLS] = {17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    uint8_t length_lengths[LENGTH_SYMBOLS] = {};
    const uint32_t given = 4 + r.number(4);
    for (uint32_t i = 0; i < given; ++i) length_lengths[ORDER[i]] = static_cast<uint8_t>(r.number(3));
    tables_t length_tables;
    code_t length_code;
    if (!build_code(length_lengths, LENGTH_SYMBOLS, &length_tables, &length_code)) return false;

    int left = symbols; // symbols of that code in the file
    if (r.number(1)) {
        const int bits = 2 + 2 * static_cast<int>(r.number(3));
        left = 2 + static_cast<int>(r.number(bits));
        if (left > symbols) return false;
    }
    int at = 0;
    uint8_t last = 8;
    while (at < symbols && left-- > 0) {
        r.refill();
        const uint32_t symbol = read_symbol(r, length_tables.data(), length_code.mask);
        if (symbol < 16) {
            lengths[at++] = static_cast<uint8_t>(symbol);
            if (symbol != 0) last = static_cast<uint8_t>(symbol);
            continue;
        }
        const int count = static_cast<int>(symbol == 16 ? 3 + r.number(2) : symbol == 17 ? 3 + r.number(3) : 11 + r.number(7));
        if (count > symbols - at) return false;
        std::memset(lengths + at, symbol == 16 ? last : 0, static_cast<size_t>(count));
        at += count;
    }
    return !r.past_end() && build_code(lengths, symbols, tables, code);
}

/**
 * @brief codes for one part of the picture
 */
struct group_t {
    enum { GREEN, RED, BLUE, ALPHA, DISTANCE, CODES };
    code_t codes[CODES];
    bool one_color = false; // red, blue and alpha are always the same, this
    uint32_t color = 0;
};

// ---- pixels ----

/**
 * @brief the last colors that were seen, one for each hash
 */
struct color_cache_t {
    std::vector<uint32_t> colors;
    int shift = 0;

    void create(const int bits) {
        colors.assign(size_t{1} << bits, 0);
        shift = 32 - bits;
    }
    __attribute__((always_inline)) void add(const uint32_t color) { colors[color * 0x1E35A7BDu >> shift] = color; }
};

/**
 * @brief how many pixels to copy, or from how far away
 */
__attribute__((always_inline)) inline uint32_t read_amount(bit_reader_t &r, const uint32_t symbol) {
    if (symbol < 4) return symbol + 1;
    const auto bits = static_cast<int>((symbol - 2) >> 1);
    return ((2 + (symbol & 1)) << bits) + r.take(bits) + 1;
}

/**
 * @brief the closest pixels have the smallest numbers, whatever row they are in
 */
uint32_t distance_of(const uint32_t number, const uint32_t width) {
    // rows up << 4 | 8 - pixels to the left
    constexpr uint8_t CLOSE[120] = {
        0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1A, 0x26, 0x2A, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1B, 0x36, 0x3A, 0x25, 0x2B, 0x48, 0x04,
        0x47, 0x49, 0x14, 0x1C, 0x35, 0x3B, 0x46, 0x4A, 0x24, 0x2C, 0x58, 0x45, 0x4B, 0x34, 0x3C, 0x03, 0x57, 0x59, 0x13, 0x1D, 0x56, 0x5A, 0x23, 0x2D,
        0x44, 0x4C, 0x55, 0x5B, 0x33, 0x3D, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1E, 0x66, 0x6A, 0x22, 0x2E, 0x54, 0x5C, 0x43, 0x4D, 0x65, 0x6B, 0x32, 0x3E,
        0x78, 0x01, 0x77, 0x79, 0x53, 0x5D, 0x11, 0x1F, 0x64, 0x6C, 0x42, 0x4E, 0x76, 0x7A, 0x21, 0x2F, 0x75, 0x7B, 0x31, 0x3F, 0x63, 0x6D, 0x52, 0x5E,
        0x00, 0x74, 0x7C, 0x41, 0x4F, 0x10, 0x20, 0x62, 0x6E, 0x30, 0x73, 0x7D, 0x51, 0x5F, 0x40, 0x72, 0x7E, 0x61, 0x6F, 0x50, 0x71, 0x7F, 0x60, 0x70};
    if (number > 120) return number - 120;
    const int64_t distance = int64_t{CLOSE[number - 1] >> 4} * width + 8 - (CLOSE[number - 1] & 15);
    return static_cast<uint32_t>(std::max<int64_t>(distance, 1));
}

uint32_t shrunk(const uint32_t size, const int bits) { return (size + (1u << bits) - 1) >> bits; }

/**
 * @brief a picture inside of the file: the pixels themselves, or what gets done with their tiles
 * @param out width * height pixels
 * @param whole the pixels themselves, only those can have several groups of codes
 */
bool read_picture(bit_reader_t &r, const uint32_t width, const uint32_t height, const bool whole, uint32_t *out, std::string *error) {
    const char *cut_off = "webp image is cut off";
    color_cache_t cache;
    int cache_size = 0;
    if (r.number(1)) {
        const auto bits = static_cast<int>(r.number(4));
        if (bits < 1 || bits > 11) return fail(error, "bad webp color cache");
        cache.create(bits);
        cache_size = 1 << bits;
    }

    // which codes the tiles of the picture have
    std::vector<uint32_t> tiles;
    int tile_bits = 0;
    uint32_t tiles_x = 0;
    size_t groups_in_file = 1;
    std::vector<int32_t> group_numbers(1, 0); // in the file -> in groups, -1 when no tile has it
    std::vector<group_t> groups(1);
    if (whole && r.number(1)) {
        tile_bits = 2 + static_cast<int>(r.number(3));
        tiles_x = shrunk(width, tile_bits);
        tiles.resize(size_t{tiles_x} * shrunk(height, tile_bits));
        if (!read_picture(r, tiles_x, shrunk(height, tile_bits), false, tiles.data(), error)) return false;
        for (uint32_t &tile : tiles) {
            tile = tile >> 8 & 0xFFFF;
            groups_in_file = std::max<size_t>(groups_in_file, tile + 1);
        }
        // a file can count to 65536 and use only a few of them
        group_numbers.assign(groups_in_file, -1);
        int32_t used = 0;
        for (uint32_t &tile : tiles) {
            if (group_numbers[tile] < 0) group_numbers[tile] = used++;
            tile = static_cast<uint32_t>(group_numbers[tile]);
        }
        groups.resize(static_cast<size_t>(used));
    }

    tables_t tables;
    for (size_t i = 0; i < groups_in_file; ++i) {
        const size_t before = tables.size();
        group_t group;
        for (int code = 0; code < group_t::CODES; ++code) {
            const int symbols = code == group_t::GREEN ? LITERALS + LENGTHS + cache_size : code == group_t::DISTANCE ? DISTANCES : LITERALS;
            if (!read_code(r, symbols, &tables, &group.codes[code])) return fail(error, r.past_end() ? cut_off : "bad webp huffman code");
        }
        if (r.past_end()) return fail(error, cut_off);
        if (group_numbers[i] < 0) {
            tables.resize(before);
            continue;
        }
        const auto only = [&](const int code) { return tables[group.codes[code].table] >> 8; };
        group.one_color = group.codes[group_t::RED].mask == 0 && group.codes[group_t::BLUE].mask == 0 && group.codes[group_t::ALPHA].mask == 0;
        if (group.one_color) group.color = only(group_t::ALPHA) << 24 | only(group_t::RED) << 16 | only(group_t::BLUE);
        groups[static_cast<size_t>(group_numbers[i])] = group;
    }

    bit_reader_t reader = r; // in registers
    const uint32_t *all_tables = tables.data();
    const auto symbol_of = [&](const code_t &code) __attribute__((always_inline)) { return read_symbol(reader, all_tables + code.table, code.mask); };
    const uint32_t tile_mask = tiles.empty() ? ~0u : (1u << tile_bits) - 1;
    const group_t *group = groups.data();
    uint32_t *to = out, *const end = out + size_t{width} * height;
    uint32_t x = 0, y = 0;
    const auto find_group = [&] {
        if (!tiles.empty() && y < height) group = &groups[tiles[size_t{y >> tile_bits} * tiles_x + (x >> tile_bits)]];
    };
    while (to < end) {
        if ((x & tile_mask) == 0) find_group();
        reader.refill();
        const uint32_t symbol = symbol_of(group->codes[group_t::GREEN]);
        if (symbol < LITERALS) {
            uint32_t color = group->color | symbol << 8;
            if (!group->one_color) {
                const uint32_t red = symbol_of(group->codes[group_t::RED]);
                reader.refill();
                const uint32_t blue = symbol_of(group->codes[group_t::BLUE]);
                color = symbol_of(group->codes[group_t::ALPHA]) << 24 | red << 16 | symbol << 8 | blue;
            }
            *to++ = color;
            if (cache_size) cache.add(color);
            ++x;
        } else if (symbol < LITERALS + LENGTHS) {
            const uint32_t length = read_amount(reader, symbol - LITERALS);
            const uint32_t distance_symbol = symbol_of(group->codes[group_t::DISTANCE]);
            reader.refill();
            const uint32_t distance = distance_of(read_amount(reader, distance_symbol), width);
            if (distance > static_cast<size_t>(to - out) || length > static_cast<size_t>(end - to)) return fail(error, reader.past_end() ? cut_off : "bad webp distance");
            // it may reach into what it writes
            const uint32_t *from = to - distance;
            for (uint32_t i = 0; i < length; ++i) to[i] = from[i];
            for (uint32_t i = 0; i < length && cache_size; ++i) cache.add(to[i]);
            to += length;
            x += length;
            if (x >= width) {
                y += x / width;
                x %= width;
            }
            if ((x & tile_mask) != 0) find_group();
            continue;
        } else {
            const uint32_t color = cache.colors[symbol - LITERALS - LENGTHS];
            *to++ = color;
            cache.add(color);
            ++x;
        }
        if (x == width) {
            x = 0;
            ++y;
        }
        if (__builtin_expect(reader.at > reader.size, 0) && reader.past_end()) break;
    }
    r = reader;
    return r.past_end() ? fail(error, cut_off) : true;
}

// ---- what was done with the pixels to make them smaller ----

struct transform_t {
    enum { PREDICT, COLORS, SUBTRACT_GREEN, PALETTE } kind;
    uint32_t width; // of the picture before it was done
    int bits;       // the size of its tiles, or 2^bits pixels are in one for a palette
    std::vector<uint32_t> data;
};

__attribute__((always_inline)) inline __m128i as_16(const uint32_t color) { return _mm_cvtepu8_epi16(_mm_cvtsi32_si128(static_cast<int>(color))); }
__attribute__((always_inline)) inline uint32_t as_color(const __m128i v) { return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(v, v))); }

/**
 * @brief the sum of two colors, every channel for itself
 */
__attribute__((always_inline)) inline uint32_t sum_of(const uint32_t a, const uint32_t b) {
    return (((a & 0xFF00FF00u) + (b & 0xFF00FF00u)) & 0xFF00FF00u) | (((a & 0x00FF00FFu) + (b & 0x00FF00FFu)) & 0x00FF00FFu);
}
__attribute__((always_inline)) inline uint32_t average_of(const uint32_t a, const uint32_t b) { return (((a ^ b) & 0xFEFEFEFEu) >> 1) + (a & b); }

/**
 * @brief a guess for a pixel from the ones to the left and above it
 */
template <int MODE>
__attribute__((always_inline)) inline uint32_t guess(const uint32_t left, const uint32_t *above) {
    const uint32_t top = above[0], top_left = above[-1], top_right = above[1];
    switch (MODE) {
        case 1: return left;
        case 2: return top;
        case 3: return top_right;
        case 4: return top_left;
        case 5: return average_of(average_of(left, top_right), top);
        case 6: return average_of(left, top_left);
        case 7: return average_of(left, top);
        case 8: return average_of(top_left, top);
        case 9: return average_of(top, top_right);
        case 10: return average_of(average_of(left, top_left), average_of(top, top_right));
        case 11: {
            // the one that is closer to left + top - top left
            const __m128i l = _mm_cvtsi32_si128(static_cast<int>(left)), t = _mm_cvtsi32_si128(static_cast<int>(top)), c = _mm_cvtsi32_si128(static_cast<int>(top_left));
            return _mm_cvtsi128_si32(_mm_sad_epu8(t, c)) < _mm_cvtsi128_si32(_mm_sad_epu8(l, c)) ? left : top;
        }
        case 12: return as_color(_mm_sub_epi16(_mm_add_epi16(as_16(left), as_16(top)), as_16(top_left)));
        case 13: {
            const __m128i average = as_16(average_of(left, top)), difference = _mm_sub_epi16(average, as_16(top_left));
            // half of it, toward 0
            return as_color(_mm_add_epi16(average, _mm_srai_epi16(_mm_add_epi16(difference, _mm_srli_epi16(difference, 15)), 1)));
        }
        default: return 0xFF000000u;
    }
}

template <int MODE>
void add_guesses(uint32_t *row, const uint32_t *above, uint32_t x, const uint32_t end) {
    constexpr bool NEEDS_LEFT = MODE == 1 || (MODE >= 5 && MODE <= 7) || (MODE >= 10 && MODE <= 13);
    if (!NEEDS_LEFT) {
        const auto load = [](const uint32_t *from) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(from)); };
        const auto average = [](const __m256i a, const __m256i b) {
            return _mm256_sub_epi8(_mm256_avg_epu8(a, b), _mm256_and_si256(_mm256_xor_si256(a, b), _mm256_set1_epi8(1)));
        };
        for (; x + 8 <= end; x += 8) {
            __m256i guesses = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
            if (MODE == 2) guesses = load(above + x);
            if (MODE == 3) guesses = load(above + x + 1);
            if (MODE == 4) guesses = load(above + x - 1);
            if (MODE == 8) guesses = average(load(above + x - 1), load(above + x));
            if (MODE == 9) guesses = average(load(above + x), load(above + x + 1));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(row + x), _mm256_add_epi8(load(row + x), guesses));
        }
    }
    uint32_t left = row[x - 1];
    for (; x < end; ++x) row[x] = left = sum_of(row[x], guess<MODE>(left, above + x));
}

/**
 * @param above the row above it as it is after this. the pixel after its end is the first of this row
 */
void undo_predict(const transform_t &t, const uint32_t y, uint32_t *row, const uint32_t *above) {
    using add_t = void (*)(uint32_t *, const uint32_t *, uint32_t, uint32_t);
    constexpr add_t ADD[16] = {add_guesses<0>, add_guesses<1>, add_guesses<2>,  add_guesses<3>,  add_guesses<4>,  add_guesses<5>,  add_guesses<6>, add_guesses<7>,
                               add_guesses<8>, add_guesses<9>, add_guesses<10>, add_guesses<11>, add_guesses<12>, add_guesses<13>, add_guesses<0>, add_guesses<0>};
    if (y == 0) {
        row[0] = sum_of(row[0], 0xFF000000u);
        for (uint32_t x = 1; x < t.width; ++x) row[x] = sum_of(row[x], row[x - 1]);
        return;
    }
    row[0] = sum_of(row[0], above[0]);
    const uint32_t *modes = &t.data[size_t{y >> t.bits} * shrunk(t.width, t.bits)];
    for (uint32_t x = 1; x < t.width;) {
        const uint32_t tile = x >> t.bits, end = std::min((tile + 1) << t.bits, t.width);
        ADD[modes[tile] >> 8 & 15](row, above, x, end);
        x = end;
    }
}

/**
 * @brief adds parts of the green to red and blue, and of the red to blue
 */
void undo_colors(const transform_t &t, const uint32_t y, uint32_t *row) {
    const uint32_t *factors = &t.data[size_t{y >> t.bits} * shrunk(t.width, t.bits)];
    for (uint32_t x = 0; x < t.width; ++factors) {
        const uint32_t end = std::min(x + (1u << t.bits), t.width);
        // three signed bytes, in 32nds. the products are the upper halves of 16 x 16 bits: 8 bits of the color above 5 more
        const auto factor = [&](const int shift) { return static_cast<int16_t>(static_cast<int8_t>(*factors >> shift) * 8); };
        const __m256i of_green = _mm256_set1_epi32(static_cast<uint16_t>(factor(8)) | static_cast<int>(static_cast<uint32_t>(static_cast<uint16_t>(factor(0))) << 16));
        const __m256i of_red = _mm256_set1_epi32(static_cast<uint16_t>(factor(16)));
        const __m256i greens = _mm256_setr_epi8(-1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13);
        const __m256i low = _mm256_set1_epi32(0x00FF00FF);
        const auto eight = [&](const __m256i colors) __attribute__((always_inline)) {
            // green in the upper byte of both halves
            const __m256i from_green = _mm256_mulhi_epi16(_mm256_shuffle_epi8(colors, greens), of_green);
            const __m256i sums = _mm256_add_epi16(colors, from_green);
            const __m256i red = _mm256_srli_epi32(_mm256_slli_epi32(sums, 8), 16); // in the upper byte of the lower half
            const __m256i from_red = _mm256_mulhi_epi16(_mm256_and_si256(red, _mm256_set1_epi32(0xFF00)), of_red);
            return _mm256_blendv_epi8(colors, _mm256_add_epi16(sums, from_red), low);
        };
        for (; x + 8 <= end; x += 8) {
            __m256i *at = reinterpret_cast<__m256i *>(row + x);
            _mm256_storeu_si256(at, eight(_mm256_loadu_si256(at)));
        }
        if (x < end) {
            alignas(32) uint32_t last[8] = {};
            std::copy(row + x, row + end, last);
            _mm256_store_si256(reinterpret_cast<__m256i *>(last), eight(_mm256_load_si256(reinterpret_cast<const __m256i *>(last))));
            std::copy(last, last + (end - x), row + x);
            x = end;
        }
    }
}

void undo_subtract_green(const uint32_t width, uint32_t *row) {
    uint32_t x = 0;
    const __m256i greens = _mm256_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
    for (; x + 8 <= width; x += 8) {
        __m256i *at = reinterpret_cast<__m256i *>(row + x);
        const __m256i colors = _mm256_loadu_si256(at);
        _mm256_storeu_si256(at, _mm256_add_epi8(colors, _mm256_shuffle_epi8(colors, greens)));
    }
    for (; x < width; ++x) row[x] = sum_of(row[x], (row[x] >> 8 & 0xFF) * 0x00010001u);
}

/**
 * @brief from numbers to the colors of a palette
 * @param from may begin where row does, there are not more of them than pixels
 */
void undo_palette(const transform_t &t, const uint32_t *from, uint32_t *row) {
    const uint32_t *palette = t.data.data();
    const int bits = 8 >> t.bits; // of a number
    const uint32_t first = (1u << t.bits) - 1, mask = (1u << bits) - 1;
    for (uint32_t x = t.width; x-- > 0;) row[x] = palette[from[x >> t.bits] >> (8 + (x & first) * static_cast<uint32_t>(bits)) & mask];
}

/**
 * @brief everything after the header
 * @param out gets width * height pixels
 */
bool read_stream(bit_reader_t &r, const uint32_t width, const uint32_t height, uint32_t *out, std::string *error) {
    std::vector<transform_t> transforms;
    uint32_t packed_width = width;
    uint32_t seen = 0;
    while (r.number(1)) {
        transform_t t{};
        t.kind = static_cast<decltype(t.kind)>(r.number(2));
        t.width = packed_width;
        if (seen >> t.kind & 1) return fail(error, "webp image has the same transform twice");
        seen |= 1u << t.kind;
        if (t.kind == transform_t::PREDICT || t.kind == transform_t::COLORS) {
            t.bits = 2 + static_cast<int>(r.number(3));
            const uint32_t tiles_x = shrunk(packed_width, t.bits), tiles_y = shrunk(height, t.bits);
            t.data.resize(size_t{tiles_x} * tiles_y);
            if (!read_picture(r, tiles_x, tiles_y, false, t.data.data(), error)) return false;
        } else if (t.kind == transform_t::PALETTE) {
            const uint32_t colors = r.number(8) + 1;
            t.bits = colors > 16 ? 0 : colors > 4 ? 1 : colors > 2 ? 2 : 3;
            t.data.resize(size_t{1} << (8 >> t.bits)); // numbers without a color are transparent black
            if (!read_picture(r, colors, 1, false, t.data.data(), error)) return false;
            // each is the difference to the one before
            for (uint32_t i = 1; i < colors; ++i) t.data[i] = sum_of(t.data[i], t.data[i - 1]);
            packed_width = shrunk(packed_width, t.bits);
        }
        transforms.push_back(std::move(t));
    }

    // the last rows of the picture have room for all that is in the file, and the rows get their place from the first to the last
    const size_t size = size_t{width} * height, packed_size = size_t{packed_width} * height;
    uint32_t *packed = out + (size - packed_size);
    if (!read_picture(r, packed_width, height, true, packed, error)) return false;

    std::vector<uint32_t> above; // for the transform with guesses, when others follow
    for (uint32_t y = 0; y < height; ++y) {
        uint32_t *row = out + size_t{y} * width;
        const uint32_t *from = packed + size_t{y} * packed_width;
        if (from != row) std::memmove(row, from, packed_width * sizeof(uint32_t));
        for (size_t i = transforms.size(); i-- > 0;) {
            const transform_t &t = transforms[i];
            switch (t.kind) {
                case transform_t::PREDICT:
                    above.resize(t.width + 1);
                    if (y > 0) above[t.width] = sum_of(row[0], above[0]); // what the first pixel of this row will be
                    undo_predict(t, y, row, above.data());
                    std::memcpy(above.data(), row, t.width * sizeof(uint32_t));
                    break;
                case transform_t::COLORS: undo_colors(t, y, row); break;
                case transform_t::SUBTRACT_GREEN: undo_subtract_green(t.width, row); break;
                case transform_t::PALETTE: undo_palette(t, row, row); break;
            }
        }
    }
    return true;
}

constexpr size_t HEADER_SIZE = 5;

} // namespace

bool lossless_size(const uint8_t *data, const size_t size, uint32_t *width, uint32_t *height) {
    if (size < HEADER_SIZE || data[0] != 0x2F || data[4] >> 5 != 0) return false;
    uint32_t bits;
    std::memcpy(&bits, data + 1, 4);
    *width = (bits & 0x3FFF) + 1;
    *height = (bits >> 14 & 0x3FFF) + 1;
    return true;
}

bool lossless_decode(const uint8_t *data, const size_t size, image_t *out, std::string *error) {
    uint32_t width, height;
    if (!lossless_size(data, size, &width, &height)) return fail(error, "bad webp frame header");
    if (uint64_t{width} * height > IMAGE_MAX_PIXELS) return fail(error, "webp image is too big");
    out->width = width;
    out->height = height;
    out->pixels.resize(size_t{width} * height);
    bit_reader_t r;
    r.data = data + HEADER_SIZE;
    r.size = size - HEADER_SIZE;
    if (!read_stream(r, width, height, out->pixels.data(), error)) return false;
    // the header says whether there is any alpha
    if (!(data[4] & 0x10)) {
        for (uint32_t &pixel : out->pixels) pixel |= 0xFF000000u;
    }
    return true;
}

bool alpha_decode(const uint8_t *data, const size_t size, image_t *image, std::string *error) {
    if (size < 1) return fail(error, "webp image is cut off");
    const int method = data[0] & 3, filter = data[0] >> 2 & 3, prepared = data[0] >> 4 & 3;
    if (method > 1 || prepared > 1 || data[0] >> 6) return fail(error, "bad webp alpha");
    const uint32_t width = image->width, height = image->height;
    const size_t count = size_t{width} * height;
    std::vector<uint32_t> pixels;
    if (method == 0) {
        if (size - 1 < count) return fail(error, "webp image is cut off");
    } else {
        pixels.resize(count);
        bit_reader_t r;
        r.data = data + 1;
        r.size = size - 1;
        if (!read_stream(r, width, height, pixels.data(), error)) return false;
    }

    // what is stored is the difference to a guess: the one to the left, the one above, or left + above - above left
    std::vector<uint8_t> above(width), row(width);
    for (uint32_t y = 0; y < height; ++y) {
        const size_t first = size_t{y} * width;
        for (uint32_t x = 0; x < width; ++x) row[x] = method == 0 ? data[1 + first + x] : static_cast<uint8_t>(pixels[first + x] >> 8);
        if (filter != 0) {
            const bool only_left = filter == 1 || y == 0;
            row[0] = static_cast<uint8_t>(row[0] + (y > 0 ? above[0] : 0));
            for (uint32_t x = 1; x < width; ++x) {
                const int guess = only_left ? row[x - 1] : filter == 2 ? above[x] : std::clamp(row[x - 1] + above[x] - above[x - 1], 0, 255);
                row[x] = static_cast<uint8_t>(row[x] + guess);
            }
            above = row;
        }
        uint32_t *to = &image->pixels[first];
        for (uint32_t x = 0; x < width; ++x) to[x] = (to[x] & 0x00FFFFFFu) | static_cast<uint32_t>(row[x]) << 24;
    }
    return true;
}

} // namespace openrast::webp
