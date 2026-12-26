/**
 * @file
 * @brief writes lossless webp, and the alpha of the lossy one, which is stored the same way
 *
 * every pixel is guessed from the ones to its left and above it, each tile of the picture has the guess that fits it best. what they are
 * off by are mostly small numbers, and those take few bits. pixels that were there before are copied where that takes less
 */

#include "huffman.hpp"
#include "webp.hpp"
#include "webp_lossless.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <vector>

namespace openrast::webp {

namespace {

// ---- what is in a picture ----

constexpr uint32_t LONGEST_COPY = 4096, FARTHEST_COPY = (1u << 20) - 120;

/**
 * @brief one step of writing a picture
 */
struct token_t {
    uint32_t value;  // the pixel, its place in the color cache or the number of the distance
    uint32_t length; // 0 for a pixel, 1 for one from the color cache, or how many to copy
};

/**
 * @brief a number is written as a symbol and more bits
 */
struct amount_t {
    uint32_t symbol, more;
    int bits;
};
__attribute__((always_inline)) inline amount_t amount_of(const uint32_t value) {
    if (value <= 4) return {value - 1, 0, 0};
    const uint32_t v = value - 1;
    const int high = 31 - __builtin_clz(v);
    return {static_cast<uint32_t>(2 * high) + (v >> (high - 1) & 1), v & ((1u << (high - 1)) - 1), high - 1};
}

/**
 * @brief the smallest number of a distance
 */
uint32_t number_of_distance(const uint32_t distance, const uint32_t width) {
    static constexpr auto NUMBERS = [] {
        std::array<uint8_t, 128> all{};
        for (uint32_t i = 0; i < 120; ++i) all[CLOSE[i]] = static_cast<uint8_t>(i + 1);
        return all;
    }();
    uint32_t best = distance + 120;
    for (uint32_t up = 0; up < 8 && up * width <= distance + 7; ++up) {
        const int64_t left = int64_t{distance} - int64_t{up} * width;
        if (left > 8 || (up == 0 && left < 1)) continue;
        const uint32_t number = NUMBERS[up << 4 | static_cast<uint32_t>(8 - left)];
        if (number > 0) best = std::min(best, number);
    }
    return best;
}

// where the symbols of the five codes are in one list
enum { REDS = 0, BLUES = 256, ALPHAS = 512, DISTANCES_AT = 768, GREENS = 808 };
constexpr int GREEN_SYMBOLS = LITERALS + LENGTHS;

struct code_range_t {
    int first, count;
};

/**
 * @brief how often every symbol is there, or how many bits it takes
 */
template <typename number_t>
struct symbols_t {
    std::vector<number_t> of;
    explicit symbols_t(const int cache_bits) : of(static_cast<size_t>(GREENS + GREEN_SYMBOLS + (cache_bits ? 1 << cache_bits : 0))) {}
    // in the order of the file
    std::array<code_range_t, 5> codes() const {
        return {{{GREENS, static_cast<int>(of.size()) - GREENS}, {REDS, 256}, {BLUES, 256}, {ALPHAS, 256}, {DISTANCES_AT, DISTANCES}}};
    }
};
using counts_t = symbols_t<uint32_t>;
using costs_t = symbols_t<float>;

/**
 * @brief calls each for all symbols of a token
 * @return the bits after them
 */
template <typename each_t>
__attribute__((always_inline)) inline int for_each_symbol(const token_t &t, const each_t &each) {
    if (t.length == 0) {
        each(GREENS + static_cast<int>(t.value >> 8 & 0xFF));
        each(REDS + static_cast<int>(t.value >> 16 & 0xFF));
        each(BLUES + static_cast<int>(t.value & 0xFF));
        each(ALPHAS + static_cast<int>(t.value >> 24));
        return 0;
    }
    if (t.length == 1) {
        each(GREENS + GREEN_SYMBOLS + static_cast<int>(t.value));
        return 0;
    }
    const amount_t length = amount_of(t.length), distance = amount_of(t.value);
    each(GREENS + LITERALS + static_cast<int>(length.symbol));
    each(DISTANCES_AT + static_cast<int>(distance.symbol));
    return length.bits + distance.bits;
}

/**
 * @brief how many bits every symbol takes, about
 */
void find_costs(const counts_t &counts, costs_t *costs) {
    for (const code_range_t &code : counts.codes()) {
        uint64_t all = 0;
        int used = 0;
        for (int i = code.first; i < code.first + code.count; ++i) {
            all += counts.of[static_cast<size_t>(i)];
            used += counts.of[static_cast<size_t>(i)] > 0;
        }
        // the ones that aren't there yet would make the code longer
        const float total = std::log2(static_cast<float>(all) + 1.0f), rare = total + 1.0f;
        for (int i = code.first; i < code.first + code.count; ++i) {
            const uint32_t n = counts.of[static_cast<size_t>(i)];
            costs->of[static_cast<size_t>(i)] = n == 0 ? rare : used == 1 ? 0.0f : std::max(1.0f, total - std::log2(static_cast<float>(n)));
        }
    }
}

/**
 * @brief all bits of the symbols, and about how many their codes take
 */
float size_of(const counts_t &counts) {
    float bits = 0.0f;
    for (const code_range_t &code : counts.codes()) {
        uint64_t all = 0;
        int used = 0, gaps = 0;
        float sum = 0.0f;
        bool before = true;
        for (int i = code.first; i < code.first + code.count; ++i) {
            const uint32_t n = counts.of[static_cast<size_t>(i)];
            gaps += before && n == 0;
            before = n > 0;
            if (n == 0) continue;
            all += n;
            ++used;
            sum += static_cast<float>(n) * std::log2(static_cast<float>(n));
        }
        if (used > 1) bits += std::max(static_cast<float>(all), static_cast<float>(all) * std::log2(static_cast<float>(all)) - sum);
        bits += used <= 2 ? 12.0f : 45.0f + 3.0f * static_cast<float>(used) + 6.0f * static_cast<float>(gaps);
    }
    return bits;
}

// ---- finding what was there before ----

/**
 * @brief the longest copy that can start at each pixel
 */
struct copy_t {
    uint32_t length, distance;
};

uint32_t same_pixels(const uint32_t *a, const uint32_t *b, const uint32_t most) {
    uint32_t n = 0;
    for (; n + 8 <= most; n += 8) {
        const __m256i same = _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + n)), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + n)));
        const auto mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(same)));
        if (mask != 0xFF) return n + static_cast<uint32_t>(__builtin_ctz(~mask));
    }
    while (n < most && a[n] == b[n]) ++n;
    return n;
}

std::vector<copy_t> find_copies(const uint32_t *pixels, const uint32_t count, const uint32_t width) {
    constexpr int HASH_BITS = 16, MOST_TRIES = 12;
    constexpr uint32_t LONG_ENOUGH = 256;
    constexpr uint32_t LONGEST_RUN = 1024; // with more every pixel of a big page would be something else to look for
    // the first two pixels, or the color of a run and what is left of it: so the ends of two runs meet
    uint32_t run_end = 0;
    const auto hash = [&](const uint32_t at) {
        if (at >= run_end) {
            run_end = at + 1;
            while (run_end < count && pixels[run_end] == pixels[at]) ++run_end;
        }
        const uint64_t left = std::min(run_end - at - 1, LONGEST_RUN);
        const uint64_t key = left > 0 ? ~(left << 32) ^ pixels[at] : uint64_t{pixels[at + 1]} << 32 | pixels[at];
        return static_cast<uint32_t>((key * 0x9E3779B97F4A7C15u) >> (64 - HASH_BITS));
    };
    std::vector<int32_t> newest(size_t{1} << HASH_BITS, -1), before(count, -1);
    std::vector<copy_t> copies(count, copy_t{0, 0});
    for (uint32_t i = 0; i + 1 < count; ++i) {
        const uint32_t most = std::min(count - i, LONGEST_COPY);
        copy_t best = {0, 0};
        const auto look_at = [&](const uint32_t distance) __attribute__((always_inline)) {
            if (distance > i) return;
            const uint32_t *from = pixels + i - distance;
            if (best.length > 0 && (best.length >= most || from[best.length] != pixels[i + best.length])) return;
            const uint32_t length = same_pixels(pixels + i, from, most);
            if (length > best.length) best = {length, distance};
        };
        const uint32_t h = hash(i);
        if (i > 0 && copies[i - 1].length > 64) {
            // the rest of the one before is long enough
            best = {copies[i - 1].length - 1, copies[i - 1].distance};
        } else {
            look_at(1);
            look_at(width);
            int32_t at = newest[h];
            for (int tries = 0; at >= 0 && tries < MOST_TRIES && best.length < LONG_ENOUGH; ++tries, at = before[static_cast<size_t>(at)]) {
                const uint32_t distance = i - static_cast<uint32_t>(at);
                if (distance > FARTHEST_COPY) break;
                look_at(distance);
            }
        }
        copies[i] = best;
        before[i] = newest[h];
        newest[h] = static_cast<int32_t>(i);
    }
    return copies;
}

/**
 * @brief which pixels are in a color cache when it is their turn
 */
struct cache_hits_t {
    int bits;
    std::vector<int16_t> place; // -1 when it isn't
};
cache_hits_t find_hits(const uint32_t *pixels, const uint32_t count, const int bits) {
    cache_hits_t hits{bits, std::vector<int16_t>(count, -1)};
    if (bits == 0) return hits;
    std::vector<uint32_t> cache(size_t{1} << bits, 0);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = pixels[i] * 0x1E35A7BDu >> (32 - bits);
        if (cache[at] == pixels[i]) hits.place[i] = static_cast<int16_t>(at);
        cache[at] = pixels[i];
    }
    return hits;
}

token_t token_of(const uint32_t *pixels, const cache_hits_t &hits, const uint32_t at) {
    return hits.place[at] >= 0 ? token_t{static_cast<uint32_t>(hits.place[at]), 1} : token_t{pixels[at], 0};
}

/**
 * @brief the closest pixels, which take the fewest bits to say where they are: the 8 before a pixel, and 8 in each of the 4 rows above it. all
 *        in a row get compared at once
 */
struct closest_t {
    static constexpr uint32_t ROWS = 5, ALL = 8 * ROWS;
    alignas(32) std::array<float, ALL> bits; // that their distances take
    // the one with the fewest bits is number 0. which numbers those in a row have, a bit for each
    std::array<std::array<uint64_t, 256>, ROWS> numbers{};
    std::array<uint32_t, ALL> with_number;

    static uint32_t first_of(const uint32_t row, const uint32_t width) { return row == 0 ? 8 : row * width + 4; }
    static uint32_t distance_of(const uint32_t at, const uint32_t width) { return first_of(at / 8, width) - at % 8; }

    /**
     * @param bits_of how many bits a distance takes
     */
    template <typename F>
    closest_t(const uint32_t width, const F &bits_of) {
        for (uint32_t at = 0; at < ALL; ++at) bits[at] = bits_of(distance_of(at, width));
        std::iota(with_number.begin(), with_number.end(), 0u);
        std::stable_sort(with_number.begin(), with_number.end(), [&](const uint32_t a, const uint32_t b) { return bits[a] < bits[b]; });
        for (uint32_t number = 0; number < ALL; ++number) {
            const uint32_t at = with_number[number];
            for (uint32_t some = 0; some < 256; ++some) numbers[at / 8][some] |= uint64_t{some >> at % 8 & 1} << number;
        }
    }
};

/**
 * @brief the way through the picture that takes the least bits. it is found from the end to the beginning
 */
std::vector<token_t> find_tokens(const uint32_t *pixels, const uint32_t count, const uint32_t width, const std::vector<copy_t> &copies, const cache_hits_t &hits, const costs_t &costs) {
    constexpr uint32_t SHORT = 64; // of longer copies only the whole length is looked at
    const auto bits_of = [&](const int symbol) { return costs.of[static_cast<size_t>(symbol)]; };
    const auto bits_of_length = [&](const uint32_t length) {
        const amount_t a = amount_of(length);
        return bits_of(GREENS + LITERALS + static_cast<int>(a.symbol)) + static_cast<float>(a.bits);
    };
    const auto bits_of_distance = [&](const uint32_t distance) {
        const amount_t a = amount_of(number_of_distance(distance, width));
        return bits_of(DISTANCES_AT + static_cast<int>(a.symbol)) + static_cast<float>(a.bits);
    };
    constexpr float NEVER = std::numeric_limits<float>::infinity();
    std::array<float, SHORT + 9> length_bits;
    length_bits.fill(NEVER);
    for (uint32_t length = 2; length <= SHORT; ++length) length_bits[length] = bits_of_length(length);
    float long_bits = NEVER; // no length of a long copy takes less
    for (uint32_t length = SHORT + 1; length <= LONGEST_COPY; length += length / 4) long_bits = std::min(long_bits, bits_of_length(length));

    const closest_t closest(width, bits_of_distance);
    uint32_t rows = width < 12 ? 1 : closest_t::ROWS; // that are there before this pixel
    // for each of the closest: for how many pixels it's the same color from here on, and the bits from the end of those on
    alignas(32) std::array<uint32_t, closest_t::ALL> same{};
    alignas(32) std::array<float, closest_t::ALL> after{};
    const auto eight_of = [](auto &all, const uint32_t row) { return reinterpret_cast<__m256i *>(&all[size_t{8} * row]); };

    // from each pixel on: the least bits, and the copy that begins there or a length of 0
    std::vector<float> bits_from(size_t{count} + SHORT + 9, NEVER);
    std::vector<copy_t> best(count);
    bits_from[count] = 0.0f;
    for (uint32_t i = count; i-- > 0;) {
        float least = bits_from[i + 1];
        for_each_symbol(token_of(pixels, hits, i), [&](const int symbol) { least += bits_of(symbol); });
        copy_t chosen = {0, 0};

        while (rows > 0 && i < closest_t::first_of(rows - 1, width)) --rows;
        const __m256i color = _mm256_set1_epi32(static_cast<int>(pixels[i]));
        const __m256 next = _mm256_set1_ps(bits_from[i + 1]);
        for (uint32_t row = 0; row < rows; ++row) {
            const __m256i before = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pixels + i - closest_t::first_of(row, width))), n = _mm256_load_si256(eight_of(same, row));
            const __m256 begins = _mm256_castsi256_ps(_mm256_cmpeq_epi32(n, _mm256_setzero_si256()));
            _mm256_store_ps(&after[size_t{8} * row], _mm256_blendv_ps(_mm256_load_ps(&after[size_t{8} * row]), next, begins));
            _mm256_store_si256(eight_of(same, row), _mm256_and_si256(_mm256_add_epi32(n, _mm256_set1_epi32(1)), _mm256_cmpeq_epi32(before, color)));
        }

        // a copy can be shorter than possible. the cheapest distances come first, the others only matter when more is the same
        uint32_t covered = 1;
        const auto copy = [&](const uint32_t length, const uint32_t distance, const float distance_bits) __attribute__((always_inline)) {
            for (uint32_t from = covered + 1; from <= length; from += 8) {
                __m256 bits = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(&length_bits[from]), _mm256_loadu_ps(&bits_from[i + from])), _mm256_set1_ps(distance_bits));
                auto better = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(bits, _mm256_set1_ps(least), _CMP_LT_OQ)));
                if (length - from < 7) better &= (2u << (length - from)) - 1;
                if (better == 0) continue;
                alignas(32) float eight[8];
                _mm256_store_ps(eight, bits);
                for (; better; better &= better - 1) {
                    const auto k = static_cast<uint32_t>(__builtin_ctz(better));
                    if (eight[k] >= least) continue;
                    least = eight[k];
                    chosen = {from + k, distance};
                }
            }
            covered = length;
        };
        const auto longer_than = [&](const uint32_t length) __attribute__((always_inline)) {
            uint64_t out = 0;
            for (uint32_t row = 0; row < rows; ++row) {
                const __m256i longer = _mm256_cmpgt_epi32(_mm256_load_si256(eight_of(same, row)), _mm256_set1_epi32(static_cast<int>(length)));
                out |= closest.numbers[row][static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(longer)))];
            }
            return out;
        };
        const auto long_copy = [&](const uint32_t length, const uint32_t distance, const float distance_bits) __attribute__((always_inline)) {
            const float bits = distance_bits + bits_of_length(length) + bits_from[i + length];
            if (bits >= least) return;
            least = bits;
            chosen = {length, distance};
        };
        while (covered < SHORT) {
            const uint64_t longer = longer_than(covered);
            if (longer == 0) break;
            const uint32_t at = closest.with_number[static_cast<size_t>(__builtin_ctzll(longer))];
            copy(std::min(same[at], SHORT), closest_t::distance_of(at, width), closest.bits[at]);
        }
        if (covered == SHORT) {
            // when it goes on for longer than a copy can, the cheapest distance is enough
            if (const uint64_t longest = longer_than(LONGEST_COPY - 1)) {
                const uint32_t at = closest.with_number[static_cast<size_t>(__builtin_ctzll(longest))];
                long_copy(LONGEST_COPY, closest_t::distance_of(at, width), closest.bits[at]);
            }
            for (uint32_t row = 0; row < rows; ++row) {
                const __m256i n = _mm256_load_si256(eight_of(same, row));
                const __m256i can_be = _mm256_andnot_si256(_mm256_cmpgt_epi32(n, _mm256_set1_epi32(LONGEST_COPY - 1)), _mm256_cmpgt_epi32(n, _mm256_set1_epi32(SHORT)));
                const __m256 bits = _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(&closest.bits[size_t{8} * row]), _mm256_load_ps(&after[size_t{8} * row])), _mm256_set1_ps(long_bits));
                auto better = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_and_ps(_mm256_castsi256_ps(can_be), _mm256_cmp_ps(bits, _mm256_set1_ps(least), _CMP_LT_OQ))));
                for (; better; better &= better - 1) {
                    const uint32_t at = 8 * row + static_cast<uint32_t>(__builtin_ctz(better));
                    long_copy(same[at], closest_t::distance_of(at, width), closest.bits[at]);
                }
            }
        }
        const copy_t &c = copies[i];
        if (c.length > covered) {
            const float distance_bits = bits_of_distance(c.distance);
            if (covered < SHORT) copy(std::min(c.length, SHORT), c.distance, distance_bits);
            if (c.length > SHORT) long_copy(c.length, c.distance, distance_bits);
        }
        bits_from[i] = least;
        best[i] = chosen;
    }
    std::vector<token_t> tokens;
    for (uint32_t i = 0; i < count; i += std::max(best[i].length, 1u)) {
        tokens.push_back(best[i].length == 0 ? token_of(pixels, hits, i) : token_t{number_of_distance(best[i].distance, width), best[i].length});
    }
    return tokens;
}

// ---- writing a picture ----

/**
 * @brief the bits of the symbols of a code
 */
struct code_bits_t {
    std::vector<uint8_t> lengths;
    std::vector<uint16_t> bits;
};

/**
 * @brief writes a code: the lengths of its symbols
 */
code_bits_t write_code(bit_writer_t &w, const uint32_t *counts, const int symbols) {
    code_bits_t code{std::vector<uint8_t>(static_cast<size_t>(symbols)), std::vector<uint16_t>(static_cast<size_t>(symbols))};
    std::vector<int> used;
    for (int i = 0; i < symbols && used.size() < 3; ++i) {
        if (counts[i]) used.push_back(i);
    }
    if (used.empty()) used.push_back(0);
    if (used.size() <= 2 && used.back() < 256) {
        // one or two symbols, the first with 1 or 8 bits. a single one takes no bits
        w.put(1, 1);
        w.put(used.size() == 2, 1);
        w.put(used[0] > 1, 1);
        w.put(static_cast<uint32_t>(used[0]), used[0] > 1 ? 8 : 1);
        if (used.size() == 2) {
            w.put(static_cast<uint32_t>(used[1]), 8);
            code.lengths[static_cast<size_t>(used[0])] = code.lengths[static_cast<size_t>(used[1])] = 1;
            code.bits[static_cast<size_t>(used[1])] = 1;
        }
        return code;
    }

    if (used.size() == 1) code.lengths[static_cast<size_t>(used[0])] = 1;
    else huffman_lengths(counts, symbols, LONGEST_CODE, code.lengths.data());
    canonical_codes(code.lengths.data(), symbols, code.bits.data());
    // the lengths are written with a code of their own, and with ones for repeating the last or for many zeros
    struct step_t {
        uint8_t symbol, more, bits;
    };
    std::vector<step_t> steps;
    uint8_t last = 8;
    int end = symbols;
    while (code.lengths[static_cast<size_t>(end - 1)] == 0) --end;
    for (int i = 0; i < end;) {
        const uint8_t length = code.lengths[static_cast<size_t>(i)];
        int run = 1;
        while (i + run < end && code.lengths[static_cast<size_t>(i + run)] == length) ++run;
        i += run;
        if (length == 0) {
            while (run >= 11) {
                const int n = std::min(run, 138);
                steps.push_back({18, static_cast<uint8_t>(n - 11), 7});
                run -= n;
            }
            if (run >= 3) {
                steps.push_back({17, static_cast<uint8_t>(run - 3), 3});
                run = 0;
            }
        } else {
            if (length != last) {
                steps.push_back({length, 0, 0});
                --run;
            }
            last = length;
            while (run >= 3) {
                const int n = std::min(run, 6);
                steps.push_back({16, static_cast<uint8_t>(n - 3), 2});
                run -= n;
            }
        }
        for (; run > 0; --run) steps.push_back({length, 0, 0});
    }
    uint32_t length_counts[LENGTH_SYMBOLS] = {};
    for (const step_t &s : steps) ++length_counts[s.symbol];
    uint8_t length_lengths[LENGTH_SYMBOLS] = {};
    uint16_t length_bits[LENGTH_SYMBOLS] = {};
    huffman_lengths(length_counts, LENGTH_SYMBOLS, 7, length_lengths);
    canonical_codes(length_lengths, LENGTH_SYMBOLS, length_bits);
    int given = LENGTH_SYMBOLS;
    while (given > 4 && length_lengths[LENGTH_ORDER[given - 1]] == 0) --given;
    w.put(0, 1);
    w.put(static_cast<uint32_t>(given - 4), 4);
    for (int i = 0; i < given; ++i) w.put(length_lengths[LENGTH_ORDER[i]], 3);
    // how many steps there are, all symbols after them have none
    const auto more = static_cast<uint32_t>(steps.size() - 2);
    const bool shorter = steps.size() >= 2 && end < symbols;
    w.put(shorter, 1);
    if (shorter) {
        int bits = 2;
        while (more >> bits) bits += 2;
        w.put(static_cast<uint32_t>(bits - 2) / 2, 3);
        w.put(more, bits);
    }
    for (const step_t &s : steps) {
        w.put(length_bits[s.symbol], length_lengths[s.symbol]);
        w.put(s.more, s.bits);
    }
    if (used.size() == 1) code.lengths[static_cast<size_t>(used[0])] = 0; // the only one takes no bits
    return code;
}

/**
 * @brief sorts the tiles of a picture into groups that are alike, each gets codes of its own
 * @param tile_of the tile of every token
 * @return the group of every tile
 */
std::vector<uint32_t> find_groups(const std::vector<token_t> &tokens, const std::vector<uint32_t> &tile_of, const uint32_t tiles_x, const uint32_t tiles_y, const int cache_bits, uint32_t *groups) {
    constexpr uint32_t MOST_GROUPS = 16;
    constexpr int ROUNDS = 5;
    constexpr float FROM_ALL = 1024.0f; // symbols of the whole picture that every group has, so that others than its own don't take too many bits
    constexpr float SAME_GROUP = 2.0f;  // bits that a tile saves by being in the group of the one next to it
    const uint32_t tiles = tiles_x * tiles_y;
    std::vector<uint32_t> group(tiles, 0);
    *groups = 1;
    if (tiles < 2) return group;
    // they begin sorted by how many bits their pixels take
    counts_t all(cache_bits);
    for (const token_t &t : tokens) for_each_symbol(t, [&](const int symbol) { ++all.of[static_cast<size_t>(symbol)]; });
    costs_t costs(cache_bits);
    find_costs(all, &costs);
    std::vector<float> bits(tiles, 0.0f);
    std::vector<uint32_t> amount(tiles, 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        for_each_symbol(tokens[i], [&](const int symbol) { bits[tile_of[i]] += costs.of[static_cast<size_t>(symbol)]; });
        ++amount[tile_of[i]];
    }
    std::vector<uint32_t> order;
    for (uint32_t t = 0; t < tiles; ++t) {
        if (amount[t]) order.push_back(t);
    }
    const auto average = [&](const uint32_t t) { return bits[t] / static_cast<float>(amount[t]); };
    std::sort(order.begin(), order.end(), [&](const uint32_t a, const uint32_t b) { return average(a) != average(b) ? average(a) < average(b) : a < b; });
    const uint32_t count = std::min(MOST_GROUPS, static_cast<uint32_t>(order.size()));
    for (size_t i = 0; i < order.size(); ++i) group[order[i]] = static_cast<uint32_t>(i * count / order.size());

    std::vector<counts_t> counts;
    const auto count_all = [&] {
        counts.assign(count, counts_t(cache_bits));
        for (size_t i = 0; i < tokens.size(); ++i) for_each_symbol(tokens[i], [&](const int symbol) { ++counts[group[tile_of[i]]].of[static_cast<size_t>(symbol)]; });
    };
    count_all();
    // the costs of all groups for a symbol are next to each other, and so are the sums of a tile
    const uint32_t step = (count + 7) & ~7u;
    std::vector<float> group_costs(all.of.size() * step, 0.0f), sums(size_t{tiles} * step);
    for (int round = 0; round < ROUNDS; ++round) {
        for (const code_range_t &code : all.codes()) {
            uint64_t total = 0;
            std::vector<uint64_t> group_total(count, 0);
            for (int i = code.first; i < code.first + code.count; ++i) {
                total += all.of[static_cast<size_t>(i)];
                for (uint32_t g = 0; g < count; ++g) group_total[g] += counts[g].of[static_cast<size_t>(i)];
            }
            const float share = FROM_ALL / static_cast<float>(std::max<uint64_t>(total, 1));
            std::vector<float> whole(count);
            for (uint32_t g = 0; g < count; ++g) whole[g] = std::log2(static_cast<float>(group_total[g]) + FROM_ALL);
            for (int i = code.first; i < code.first + code.count; ++i) {
                const uint32_t n = all.of[static_cast<size_t>(i)];
                if (n == 0) continue;
                for (uint32_t g = 0; g < count; ++g) {
                    group_costs[static_cast<size_t>(i) * step + g] = whole[g] - std::log2(static_cast<float>(counts[g].of[static_cast<size_t>(i)]) + share * static_cast<float>(n));
                }
            }
        }
        std::fill(sums.begin(), sums.end(), 0.0f);
        for (size_t i = 0; i < tokens.size(); ++i) {
            float *sum = &sums[size_t{tile_of[i]} * step];
            for_each_symbol(tokens[i], [&](const int symbol) {
                const float *more = &group_costs[static_cast<size_t>(symbol) * step];
                for (uint32_t g = 0; g < step; g += 8) _mm256_storeu_ps(sum + g, _mm256_add_ps(_mm256_loadu_ps(sum + g), _mm256_loadu_ps(more + g)));
            });
        }
        for (uint32_t t = 0; t < tiles; ++t) {
            float *sum = &sums[size_t{t} * step];
            if (t % tiles_x > 0) sum[group[t - 1]] -= SAME_GROUP;
            if (t >= tiles_x) sum[group[t - tiles_x]] -= SAME_GROUP;
            group[t] = static_cast<uint32_t>(std::min_element(sum, sum + count) - sum);
        }
        count_all();
    }
    // two groups become one where that takes less: each has codes to write, and which tiles are in it
    std::vector<uint32_t> tiles_in(count, 0);
    for (const uint32_t t : order) ++tiles_in[group[t]];
    const auto map_bits = [&](const uint32_t n) { return n == 0 ? 0.0f : 0.7f * static_cast<float>(n) * std::log2(static_cast<float>(order.size()) / static_cast<float>(n)); };
    std::vector<float> sizes(count);
    for (uint32_t g = 0; g < count; ++g) sizes[g] = size_of(counts[g]) + map_bits(tiles_in[g]);
    std::vector<uint32_t> now(count);
    for (uint32_t g = 0; g < count; ++g) now[g] = g;
    const auto sum_of = [&](const uint32_t a, const uint32_t b) {
        counts_t both = counts[a];
        for (size_t i = 0; i < both.of.size(); ++i) both.of[i] += counts[b].of[i];
        return both;
    };
    while (true) {
        float best = 0.0f;
        uint32_t best_a = 0, best_b = 0;
        for (uint32_t a = 0; a < count; ++a) {
            if (now[a] != a) continue;
            for (uint32_t b = a + 1; b < count; ++b) {
                if (now[b] != b) continue;
                const float saved = sizes[a] + sizes[b] - size_of(sum_of(a, b)) - map_bits(tiles_in[a] + tiles_in[b]);
                if (saved > best) {
                    best = saved;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if (best <= 0.0f) break;
        counts[best_a] = sum_of(best_a, best_b);
        tiles_in[best_a] += tiles_in[best_b];
        sizes[best_a] = size_of(counts[best_a]) + map_bits(tiles_in[best_a]);
        for (uint32_t &g : now) {
            if (g == best_b) g = best_a;
        }
    }
    std::vector<uint32_t> number(count, 0);
    uint32_t left = 0;
    for (uint32_t g = 0; g < count; ++g) {
        if (now[g] == g) number[g] = left++;
    }
    for (uint32_t &g : group) g = number[now[g]];
    *groups = left;
    return group;
}

counts_t count_tokens(const std::vector<token_t> &tokens, const int cache_bits) {
    counts_t counts(cache_bits);
    for (const token_t &t : tokens) for_each_symbol(t, [&](const int symbol) { ++counts.of[static_cast<size_t>(symbol)]; });
    return counts;
}

/**
 * @brief a quick way through a picture
 */
struct draft_t {
    std::vector<copy_t> copies;
    cache_hits_t hits;
    std::vector<token_t> tokens;
    float bits; // about how many it takes. what gets written takes up to a third less
};

/**
 * @brief a way that only copies what is clearly worth it, with the color cache that helps most then
 * @param whole the pixels themselves, only those can have a cache
 */
draft_t make_draft(const std::vector<uint32_t> &pixels, const uint32_t width, const bool whole) {
    const auto count = static_cast<uint32_t>(pixels.size());
    draft_t draft{find_copies(pixels.data(), count, width), {}, {}, std::numeric_limits<float>::max()};
    std::vector<token_t> steps;
    for (uint32_t i = 0; i < count; i += std::max(steps.back().length, 1u)) {
        const uint32_t most = std::min(count - i, LONGEST_COPY);
        const uint32_t left = i >= 1 ? same_pixels(&pixels[i], &pixels[i - 1], most) : 0, above = i >= width ? same_pixels(&pixels[i], &pixels[i - width], most) : 0, near = std::max(left, above);
        const copy_t &c = draft.copies[i];
        if (c.length >= 2 * near + 8) steps.push_back({number_of_distance(c.distance, width), c.length});
        else if (near >= 4) steps.push_back({number_of_distance(above >= left ? width : 1, width), near});
        else steps.push_back({0, 0});
    }
    for (const int cache_bits : {0, 2, 5, 8, 11}) {
        if (cache_bits > 0 && !whole) break;
        cache_hits_t hits = find_hits(pixels.data(), count, cache_bits);
        std::vector<token_t> tokens = steps;
        uint32_t i = 0;
        for (token_t &t : tokens) {
            const uint32_t length = std::max(t.length, 1u);
            if (t.length == 0) t = token_of(pixels.data(), hits, i);
            i += length;
        }
        float bits = size_of(count_tokens(tokens, cache_bits));
        for (const token_t &t : tokens) bits += static_cast<float>(for_each_symbol(t, [](int) {}));
        if (bits >= draft.bits) continue;
        draft.hits = std::move(hits);
        draft.tokens = std::move(tokens);
        draft.bits = bits;
    }
    return draft;
}

/**
 * @brief writes a picture inside of the file: the pixels themselves, or what was done with their tiles
 * @param whole the pixels themselves, only those can have groups
 */
void write_picture(bit_writer_t &w, const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height, const bool whole, const draft_t &draft) {
    const auto count = static_cast<uint32_t>(pixels.size());
    const cache_hits_t &hits = draft.hits;
    std::vector<token_t> tokens = draft.tokens;
    costs_t costs(hits.bits);
    constexpr int ROUNDS = 2; // every one knows better what symbols take
    for (int round = 0; round < ROUNDS; ++round) {
        find_costs(count_tokens(tokens, hits.bits), &costs);
        tokens = find_tokens(pixels.data(), count, width, draft.copies, hits, costs);
    }

    w.put(hits.bits > 0, 1);
    if (hits.bits) w.put(static_cast<uint32_t>(hits.bits), 4);
    std::vector<uint32_t> tile_of(tokens.size(), 0), group;
    uint32_t groups = 1;
    if (whole) {
        constexpr int tile_bits = 4;
        const uint32_t tiles_x = shrunk(width, tile_bits), tiles_y = shrunk(height, tile_bits);
        uint32_t at = 0;
        for (size_t i = 0; i < tokens.size(); ++i) {
            tile_of[i] = (at / width >> tile_bits) * tiles_x + (at % width >> tile_bits);
            at += std::max(tokens[i].length, 1u);
        }
        group = find_groups(tokens, tile_of, tiles_x, tiles_y, hits.bits, &groups);
        w.put(groups > 1, 1);
        if (groups > 1) {
            w.put(static_cast<uint32_t>(tile_bits - 2), 3);
            std::vector<uint32_t> numbers(group.size());
            for (size_t i = 0; i < group.size(); ++i) numbers[i] = 0xFF000000u | group[i] << 8;
            write_picture(w, numbers, tiles_x, tiles_y, false, make_draft(numbers, tiles_x, false));
        }
    }
    if (groups == 1) group.assign(std::max<size_t>(group.size(), 1), 0);
    std::vector<counts_t> counts(groups, counts_t(hits.bits));
    for (size_t i = 0; i < tokens.size(); ++i) for_each_symbol(tokens[i], [&](const int symbol) { ++counts[group[tile_of[i]]].of[static_cast<size_t>(symbol)]; });
    // all symbols of a group in one list again
    struct bits_t {
        std::vector<uint8_t> lengths;
        std::vector<uint16_t> bits;
    };
    std::vector<bits_t> codes(groups);
    for (uint32_t g = 0; g < groups; ++g) {
        codes[g].lengths.resize(counts[g].of.size());
        codes[g].bits.resize(counts[g].of.size());
        for (const code_range_t &range : counts[g].codes()) {
            const code_bits_t code = write_code(w, &counts[g].of[static_cast<size_t>(range.first)], range.count);
            std::copy(code.lengths.begin(), code.lengths.end(), codes[g].lengths.begin() + range.first);
            std::copy(code.bits.begin(), code.bits.end(), codes[g].bits.begin() + range.first);
        }
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        const bits_t &code = codes[group[tile_of[i]]];
        const auto put = [&](const int symbol) { w.put(code.bits[static_cast<size_t>(symbol)], code.lengths[static_cast<size_t>(symbol)]); };
        const token_t &t = tokens[i];
        if (t.length < 2) {
            for_each_symbol(t, put);
            continue;
        }
        const amount_t length = amount_of(t.length), distance = amount_of(t.value);
        put(GREENS + LITERALS + static_cast<int>(length.symbol));
        w.put(length.more, length.bits);
        put(DISTANCES_AT + static_cast<int>(distance.symbol));
        w.put(distance.more, distance.bits);
    }
}

// ---- guesses ----

__attribute__((always_inline)) inline __m256i load_8(const uint32_t *from) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(from)); }
__attribute__((always_inline)) inline __m256i average_8(const __m256i a, const __m256i b) {
    return _mm256_sub_epi8(_mm256_avg_epu8(a, b), _mm256_and_si256(_mm256_xor_si256(a, b), _mm256_set1_epi8(1)));
}
/**
 * @brief how much the channels of 8 pixels differ, all together
 */
__attribute__((always_inline)) inline __m256i difference_8(const __m256i a, const __m256i b) {
    const __m256i d = _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(d, _mm256_set1_epi8(1)), _mm256_set1_epi16(1));
}

/**
 * @brief the same guesses as in the decoder for 8 pixels at once
 */
template <int MODE>
__attribute__((always_inline)) inline __m256i guess_8(const uint32_t *at, const ptrdiff_t stride) {
    const __m256i left = load_8(at - 1), top = load_8(at - stride), top_left = load_8(at - stride - 1), top_right = load_8(at - stride + 1);
    switch (MODE) {
        case 1: return left;
        case 2: return top;
        case 3: return top_right;
        case 4: return top_left;
        case 5: return average_8(average_8(left, top_right), top);
        case 6: return average_8(left, top_left);
        case 7: return average_8(left, top);
        case 8: return average_8(top_left, top);
        case 9: return average_8(top, top_right);
        case 10: return average_8(average_8(left, top_left), average_8(top, top_right));
        case 11: return _mm256_blendv_epi8(top, left, _mm256_cmpgt_epi32(difference_8(left, top_left), difference_8(top, top_left)));
        case 12:
        case 13: {
            const auto half = [&](const bool upper) __attribute__((always_inline)) {
                const __m256i zero = _mm256_setzero_si256();
                const auto wide = [&](const __m256i v) __attribute__((always_inline)) { return upper ? _mm256_unpackhi_epi8(v, zero) : _mm256_unpacklo_epi8(v, zero); };
                const __m256i corner = wide(top_left);
                if (MODE == 12) return _mm256_sub_epi16(_mm256_add_epi16(wide(left), wide(top)), corner);
                const __m256i average = wide(average_8(left, top)), difference = _mm256_sub_epi16(average, corner);
                return _mm256_add_epi16(average, _mm256_srai_epi16(_mm256_add_epi16(difference, _mm256_srli_epi16(difference, 15)), 1));
            };
            return _mm256_packus_epi16(half(false), half(true));
        }
        default: return _mm256_set1_epi32(static_cast<int>(0xFF000000u));
    }
}

/**
 * @brief what is left of a tile after a guess, 8 pixels at once. writes up to 7 more to the right
 */
template <int MODE>
void subtract_guesses(const uint32_t *at, const ptrdiff_t stride, const uint32_t width, const uint32_t height, uint32_t *out, const uint32_t out_stride) {
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; x += 8) {
            const uint32_t *from = at + static_cast<ptrdiff_t>(y) * stride + x;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + y * out_stride + x), _mm256_sub_epi8(load_8(from), guess_8<MODE>(from, stride)));
        }
    }
}
using subtract_t = void (*)(const uint32_t *, ptrdiff_t, uint32_t, uint32_t, uint32_t *, uint32_t);
constexpr subtract_t SUBTRACT[14] = {subtract_guesses<0>, subtract_guesses<1>, subtract_guesses<2>, subtract_guesses<3>,  subtract_guesses<4>,  subtract_guesses<5>,  subtract_guesses<6>,
                                     subtract_guesses<7>, subtract_guesses<8>, subtract_guesses<9>, subtract_guesses<10>, subtract_guesses<11>, subtract_guesses<12>, subtract_guesses<13>};

/**
 * @brief how many bits every byte takes, in 256ths
 */
using byte_costs_t = std::array<uint16_t, 256>;

/**
 * @brief replaces every pixel by its difference to a guess
 * @return the guess of every tile, as the pixels of a picture
 */
std::vector<uint32_t> predict(std::vector<uint32_t> *pixels, const uint32_t width, const uint32_t height, const int tile_bits) {
    constexpr uint32_t OTHER_GUESS = 4 * 256; // what it takes to write one that the tiles next to it don't have
    // nothing is known about the picture yet, but small numbers will take fewer bits
    static const byte_costs_t costs = [] {
        byte_costs_t all{};
        for (int i = 0; i < 256; ++i) all[static_cast<size_t>(i)] = static_cast<uint16_t>(256.0f * (1.0f + 1.5f * std::log2(1.0f + static_cast<float>(std::abs(static_cast<int8_t>(i))))));
        return all;
    }();
    // with a pixel around it, and more to the right for loads. the one after the end of a row is the first of the next one
    const auto stride = static_cast<ptrdiff_t>(width + 16);
    std::vector<uint32_t> all(static_cast<size_t>(stride) * height + 16);
    uint32_t *first = all.data() + 1;
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *row = pixels->data() + size_t{y} * width;
        std::copy(row, row + width, first + static_cast<ptrdiff_t>(y) * stride);
        if (y + 1 < height) first[static_cast<ptrdiff_t>(y) * stride + width] = row[width];
    }
    const uint32_t tiles_x = shrunk(width, tile_bits), tiles_y = shrunk(height, tile_bits), size = 1u << tile_bits;
    std::vector<uint32_t> modes(size_t{tiles_x} * tiles_y, 0xFF000000u);
    std::vector<uint32_t> rest(pixels->size());
    // the first row and column have no choice
    rest[0] = subtract_colors((*pixels)[0], 0xFF000000u);
    for (uint32_t x = 1; x < width; ++x) rest[x] = subtract_colors((*pixels)[x], (*pixels)[x - 1]);
    for (uint32_t y = 1; y < height; ++y) rest[size_t{y} * width] = subtract_colors((*pixels)[size_t{y} * width], (*pixels)[size_t{y - 1} * width]);
    std::vector<uint32_t> tile(size_t{size} * (size + 8)), best_tile(tile.size());
    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            const uint32_t x0 = std::max(tx * size, 1u), y0 = std::max(ty * size, 1u), x1 = std::min((tx + 1) * size, width), y1 = std::min((ty + 1) * size, height);
            if (x0 >= x1 || y0 >= y1) continue;
            const uint32_t *at = first + static_cast<ptrdiff_t>(y0) * stride + x0;
            uint32_t least = std::numeric_limits<uint32_t>::max();
            const uint32_t left = tx > 0 ? modes[ty * tiles_x + tx - 1] : 0, above = ty > 0 ? modes[(ty - 1) * tiles_x + tx] : 0;
            for (uint32_t mode = 0; mode < 14; ++mode) {
                SUBTRACT[mode](at, stride, x1 - x0, y1 - y0, tile.data(), size + 8);
                uint32_t bits = 0;
                for (uint32_t y = 0; y < y1 - y0; ++y) {
                    for (uint32_t x = 0; x < x1 - x0; ++x) {
                        const uint32_t p = tile[y * (size + 8) + x];
                        bits += uint32_t{costs[p & 0xFF]} + costs[p >> 8 & 0xFF] + costs[p >> 16 & 0xFF] + costs[p >> 24];
                    }
                }
                const uint32_t as_color = 0xFF000000u | mode << 8;
                if (as_color != left && as_color != above) bits += OTHER_GUESS;
                if (bits < least) {
                    least = bits;
                    modes[ty * tiles_x + tx] = as_color;
                    std::swap(tile, best_tile);
                }
            }
            for (uint32_t y = y0; y < y1; ++y) std::copy_n(&best_tile[(y - y0) * (size + 8)], x1 - x0, &rest[size_t{y} * width + x0]);
        }
    }
    *pixels = std::move(rest);
    return modes;
}

/**
 * @brief a part of one color, factor / 32 of it. the bytes have signs
 */
__attribute__((always_inline)) inline int part_of(const uint32_t factor, const uint32_t color) { return static_cast<int8_t>(factor) * static_cast<int8_t>(color) >> 5; }

/**
 * @brief finds out how much of green should be taken away from red and blue, and of red from blue: on the same surface they change together
 * @return the parts of every tile, as the pixels of a picture
 */
std::vector<uint32_t> find_parts(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height, const int tile_bits) {
    constexpr uint32_t OTHER_PART = 6 * 256; // what it takes to write one that the tiles next to it don't have
    constexpr int ROUNDS = 2;
    const uint32_t tiles_x = shrunk(width, tile_bits), tiles_y = shrunk(height, tile_bits), size = 1u << tile_bits;
    // the parts are where their colors are in what they get taken away from: green from red, green from blue, red from blue
    const auto pack = [](const int red_green, const int blue_green, const int blue_red) {
        return 0xFF000000u | static_cast<uint32_t>(static_cast<uint8_t>(blue_red)) << 16 | static_cast<uint32_t>(static_cast<uint8_t>(blue_green)) << 8 | static_cast<uint8_t>(red_green);
    };
    std::vector<uint32_t> parts(size_t{tiles_x} * tiles_y, pack(0, 0, 0));

    using counts_of_bytes_t = std::array<uint32_t, 256>;
    counts_of_bytes_t reds{}, blues{};
    for (const uint32_t p : pixels) {
        ++reds[p >> 16 & 0xFF];
        ++blues[p & 0xFF];
    }
    const auto costs_of = [&](const counts_of_bytes_t &counts) {
        byte_costs_t costs{};
        const float all = std::log2(static_cast<float>(pixels.size()) + 1.0f);
        for (size_t i = 0; i < 256; ++i) costs[i] = static_cast<uint16_t>(256.0f * (all + 1.0f - std::log2(static_cast<float>(counts[i]) + 0.5f)));
        return costs;
    };
    std::vector<uint32_t> tile;
    for (int round = 0; round < ROUNDS; ++round) {
        const byte_costs_t red_costs = costs_of(reds), blue_costs = costs_of(blues);
        reds.fill(0);
        blues.fill(0);
        for (uint32_t ty = 0; ty < tiles_y; ++ty) {
            for (uint32_t tx = 0; tx < tiles_x; ++tx) {
                tile.clear();
                float gg = 0.0f, gr = 0.0f, gb = 0.0f, rr = 0.0f, rb = 0.0f;
                for (uint32_t y = ty * size; y < std::min((ty + 1) * size, height); ++y) {
                    for (uint32_t x = tx * size; x < std::min((tx + 1) * size, width); ++x) {
                        const uint32_t p = pixels[size_t{y} * width + x];
                        tile.push_back(p);
                        const auto r = static_cast<float>(static_cast<int8_t>(p >> 16)), g = static_cast<float>(static_cast<int8_t>(p >> 8)), b = static_cast<float>(static_cast<int8_t>(p));
                        gg += g * g;
                        gr += g * r;
                        gb += g * b;
                        rr += r * r;
                        rb += r * b;
                    }
                }
                const auto red_without = [](const uint32_t p, const int green) { return static_cast<uint8_t>((p >> 16) - static_cast<uint32_t>(part_of(static_cast<uint32_t>(green), p >> 8))); };
                const auto blue_without = [](const uint32_t p, const int green, const int red) {
                    return static_cast<uint8_t>(p - static_cast<uint32_t>(part_of(static_cast<uint32_t>(green), p >> 8) + part_of(static_cast<uint32_t>(red), p >> 16)));
                };
                const auto red_bits = [&](const int green) {
                    uint32_t bits = 0;
                    for (const uint32_t p : tile) bits += red_costs[red_without(p, green)];
                    return bits;
                };
                const auto blue_bits = [&](const int green, const int red) {
                    uint32_t bits = 0;
                    for (const uint32_t p : tile) bits += blue_costs[blue_without(p, green, red)];
                    return bits;
                };
                // nothing, the parts of the tiles next to it, or the straight line through the colors that fits best
                int red_green = 0, blue_green = 0, blue_red = 0;
                uint32_t red_least = red_bits(0), blue_least = blue_bits(0, 0);
                const auto try_red = [&](const int green, const uint32_t more) {
                    const uint32_t bits = red_bits(green) + more;
                    if (bits >= red_least) return;
                    red_least = bits;
                    red_green = green;
                };
                const auto try_blue = [&](const int green, const int red, const uint32_t more) {
                    const uint32_t bits = blue_bits(green, red) + more;
                    if (bits >= blue_least) return;
                    blue_least = bits;
                    blue_green = green;
                    blue_red = red;
                };
                for (const uint32_t near : {tx > 0 ? parts[ty * tiles_x + tx - 1] : 0, ty > 0 ? parts[(ty - 1) * tiles_x + tx] : 0}) {
                    try_red(static_cast<int8_t>(near), 0);
                    try_blue(static_cast<int8_t>(near >> 8), static_cast<int8_t>(near >> 16), 0);
                }
                const auto factor_of = [](const float f) { return static_cast<int>(std::lround(std::clamp(f * 32.0f, -127.0f, 127.0f))); };
                if (gg > 0.0f) try_red(factor_of(gr / gg), OTHER_PART);
                if (gg > 0.0f) try_blue(factor_of(gb / gg), 0, OTHER_PART);
                const float both = gg * rr - gr * gr;
                if (both > 0.01f * gg * rr) try_blue(factor_of((gb * rr - rb * gr) / both), factor_of((rb * gg - gb * gr) / both), 2 * OTHER_PART);
                parts[ty * tiles_x + tx] = pack(red_green, blue_green, blue_red);
                for (const uint32_t p : tile) {
                    ++reds[red_without(p, red_green)];
                    ++blues[blue_without(p, blue_green, blue_red)];
                }
            }
        }
    }
    return parts;
}

void subtract_parts(std::vector<uint32_t> *pixels, const uint32_t width, const uint32_t height, const std::vector<uint32_t> &parts, const int tile_bits) {
    const uint32_t tiles_x = shrunk(width, tile_bits);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t &p = (*pixels)[size_t{y} * width + x];
            const uint32_t part = parts[size_t{y >> tile_bits} * tiles_x + (x >> tile_bits)];
            const auto red = static_cast<uint8_t>(part_of(part, p >> 8)), blue = static_cast<uint8_t>(part_of(part >> 8, p >> 8) + part_of(part >> 16, p >> 16));
            p = subtract_colors(p, uint32_t{red} << 16 | blue);
        }
    }
}

/**
 * @brief how many bits an average symbol takes, times how many there are
 * @param each what it takes to say how long the code of a symbol is
 */
template <typename counts_t>
float entropy_of(const counts_t &counts, const float each) {
    uint64_t all = 0;
    float sum = 0.0f, used = 0.0f;
    for (const uint32_t n : counts) {
        if (n == 0) continue;
        all += n;
        sum += static_cast<float>(n) * std::log2(static_cast<float>(n));
        used += 1.0f;
    }
    return all > 0 ? static_cast<float>(all) * std::log2(static_cast<float>(all)) - sum + each * used : 0.0f;
}

/**
 * @brief a simple guess how many bits pixels take, from how often every number and every color is there
 */
struct guess_t {
    std::array<std::array<uint32_t, 256>, 4> channels{};
    std::array<std::array<uint32_t, 256>, 2> without_green{}; // blue and red
    std::vector<uint32_t> colors = std::vector<uint32_t>(size_t{1} << 16, 0); // by a hash

    void add(const uint32_t p) {
        for (size_t c = 0; c < 4; ++c) ++channels[c][p >> 8 * c & 0xFF];
        for (size_t c = 0; c < 2; ++c) ++without_green[c][((p >> 16 * c) - (p >> 8)) & 0xFF];
        ++colors[p * 0x9E3779B1u >> 16];
    }
    /**
     * @param green[out] whether they take fewer without the green in red and blue, unless it's null
     */
    float bits(bool *green) const {
        const float others = entropy_of(channels[1], 5.0f) + entropy_of(channels[3], 5.0f);
        float least = others + entropy_of(channels[0], 5.0f) + entropy_of(channels[2], 5.0f);
        if (green) {
            const float without = others + entropy_of(without_green[0], 5.0f) + entropy_of(without_green[1], 5.0f);
            *green = without < least;
            least = std::min(least, without);
        }
        // or whole pixels, when there aren't too many of them
        const auto used = static_cast<size_t>(std::count_if(colors.begin(), colors.end(), [](const uint32_t n) { return n > 0; }));
        return used < colors.size() / 4 ? std::min(least, entropy_of(colors, 24.0f)) : least;
    }
};

/**
 * @brief all colors of a picture from the smallest number to the biggest, or none when there are more than most
 */
std::vector<uint32_t> find_colors(const std::vector<uint32_t> &pixels, const size_t most) {
    constexpr uint32_t SLOTS = 1024; // most is at most 256
    std::vector<uint32_t> table(SLOTS, 0), colors;
    std::vector<bool> there(SLOTS, false);
    for (const uint32_t p : pixels) {
        uint32_t at = p * 0x9E3779B1u >> 22;
        while (there[at] && table[at] != p) at = (at + 1) % SLOTS;
        if (there[at]) continue;
        if (colors.size() == most) return {};
        there[at] = true;
        table[at] = p;
        colors.push_back(p);
    }
    std::sort(colors.begin(), colors.end());
    return colors;
}

/**
 * @brief a way to write a picture: what happens to the pixels before, what is left of them, and about how many bits all of it takes
 */
struct way_t {
    struct step_t {
        uint32_t kind, tile_bits;
        std::vector<uint32_t> values; // of the tiles, or the colors
        uint32_t width, height;
        draft_t draft;
    };
    std::vector<step_t> steps;
    std::vector<uint32_t> pixels;
    uint32_t width, height;
    draft_t draft;
    float bits = std::numeric_limits<float>::max();

    way_t(std::vector<uint32_t> all, const uint32_t w, const uint32_t h) : pixels(std::move(all)), width(w), height(h) {}
    void subtract_green() {
        for (uint32_t &p : pixels) p = subtract_colors(p, (p >> 8 & 0xFF) * 0x00010001u);
        steps.push_back({SUBTRACT_GREEN, 0, {}, 0, 0, {}});
    }
    void add_step(const uint32_t kind, const uint32_t tile_bits, std::vector<uint32_t> values, const uint32_t step_width, const uint32_t step_height) {
        draft_t of_values = make_draft(values, step_width, false);
        steps.push_back({kind, tile_bits, std::move(values), step_width, step_height, std::move(of_values)});
    }
    void finish() {
        draft = make_draft(pixels, width, true);
        bits = draft.bits;
        for (const step_t &s : steps) bits += s.kind == SUBTRACT_GREEN ? 0.0f : s.draft.bits;
    }
};

/**
 * @brief the pixels stay as they are, colors that come back again and again take less that way. of only a few their numbers get written
 */
way_t keep_pixels(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height, const bool without_green) {
    way_t way(pixels, width, height);
    const std::vector<uint32_t> colors = find_colors(pixels, 256);
    // several numbers fit into one pixel when there are very few. more are only worth it when they are not already in a single channel
    const bool only_green = std::all_of(colors.begin(), colors.end(), [&](const uint32_t c) { return ((c ^ colors[0]) & 0xFFFF00FFu) == 0; });
    if (!colors.empty() && (colors.size() <= 16 || !only_green)) {
        const auto count = static_cast<uint32_t>(colors.size());
        const int bits = count > 16 ? 0 : count > 4 ? 1 : count > 2 ? 2 : 3;
        way.width = shrunk(width, bits);
        way.pixels.assign(size_t{way.width} * height, 0xFF000000u);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const auto number = static_cast<uint32_t>(std::lower_bound(colors.begin(), colors.end(), pixels[size_t{y} * width + x]) - colors.begin());
                way.pixels[size_t{y} * way.width + (x >> bits)] |= number << (8 + (x & ((1u << bits) - 1)) * (8u >> bits));
            }
        }
        std::vector<uint32_t> differences(colors);
        for (uint32_t i = count - 1; i > 0; --i) differences[i] = subtract_colors(colors[i], colors[i - 1]);
        way.add_step(PALETTE, 0, std::move(differences), count, 1);
    } else if (without_green) {
        way.subtract_green();
    }
    way.finish();
    return way;
}

/**
 * @brief only what guesses are off by is left of the pixels
 */
way_t guess_pixels(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height, const bool without_green) {
    constexpr int GUESS_BITS = 3, PART_BITS = 4;
    way_t way(pixels, width, height);
    if (without_green) way.subtract_green();
    way.add_step(PREDICT, GUESS_BITS, predict(&way.pixels, width, height, GUESS_BITS), shrunk(width, GUESS_BITS), shrunk(height, GUESS_BITS));
    // red and blue often change together with green. but noise can make other tiles seem to need other parts, then there are more colors than before
    const auto bits_of = [&](const std::vector<uint32_t> &all) {
        guess_t guess;
        for (size_t i = 0; i < all.size(); ++i) {
            if ((i >= 1 && all[i] == all[i - 1]) || (i >= width && all[i] == all[i - width])) continue; // these get copied whatever happens
            guess.add(all[i]);
        }
        return guess.bits(nullptr);
    };
    std::vector<uint32_t> parts = find_parts(way.pixels, width, height, PART_BITS), separated = way.pixels;
    subtract_parts(&separated, width, height, parts, PART_BITS);
    way.add_step(COLORS, PART_BITS, std::move(parts), shrunk(width, PART_BITS), shrunk(height, PART_BITS));
    if (bits_of(separated) + way.steps.back().draft.bits < bits_of(way.pixels)) way.pixels = std::move(separated);
    else way.steps.pop_back();
    way.finish();
    return way;
}

/**
 * @brief finds the way that takes the fewest bits
 */
way_t find_way(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height) {
    constexpr float CLEAR = 1.6f; // simple guesses decide when one takes this many times the bits of the other. else drafts do, they are off by less
    guess_t plain, rest;
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *row = pixels.data() + size_t{y} * width, *above = y > 0 ? row - width : row;
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t p = row[x], left = x > 0 ? row[x - 1] : y > 0 ? above[0] : 0xFF000000u, top = y > 0 ? above[x] : left, corner = x > 0 && y > 0 ? above[x - 1] : left;
            if (p == left || p == top) continue;
            uint32_t guess = 0;
            for (int shift = 0; shift < 32; shift += 8) {
                const auto at = [shift](const uint32_t color) { return static_cast<int>(color >> shift & 0xFF); };
                guess |= static_cast<uint32_t>(std::clamp(at(left) + at(top) - at(corner), 0, 255)) << shift;
            }
            plain.add(p);
            rest.add(subtract_colors(p, guess));
        }
    }
    bool plain_without_green, rest_without_green;
    const float bits_plain = plain.bits(&plain_without_green), bits_rest = rest.bits(&rest_without_green);
    if (bits_plain > CLEAR * bits_rest) return guess_pixels(pixels, width, height, rest_without_green);
    way_t kept = keep_pixels(pixels, width, height, plain_without_green);
    if (bits_rest > CLEAR * bits_plain) return kept;
    way_t guessed = guess_pixels(pixels, width, height, rest_without_green);
    if (guessed.bits < kept.bits) return guessed;
    return kept;
}

/**
 * @brief writes everything after the header
 */
void write_stream(bit_writer_t &w, const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height) {
    const way_t way = find_way(pixels, width, height);
    for (const way_t::step_t &s : way.steps) {
        w.put(1, 1);
        w.put(s.kind, 2);
        if (s.kind == SUBTRACT_GREEN) continue;
        if (s.kind == PALETTE) w.put(static_cast<uint32_t>(s.values.size() - 1), 8);
        else w.put(s.tile_bits - 2, 3);
        write_picture(w, s.values, s.width, s.height, false, s.draft);
    }
    w.put(0, 1);
    write_picture(w, way.pixels, way.width, way.height, true, way.draft);
}

/**
 * @brief moves alphas between invisible and solid to what will be guessed for them, where that is at most `most` away. then there is
 *        nothing left to write. they only become alphas that are there already, or a palette would get bigger
 *
 * Every tile tries all the guesses, each with what it makes of the pixels before. That goes from pixel to pixel, but for all guesses at
 * once: byte n belongs to guess n. Some of them look to the right, where the next tile isn't ready yet. So they go on into it, as if it
 * had the same guess: 7 pixels in the first row, one less in every other.
 */
void move_to_guesses(std::vector<uint8_t> *alphas, const uint32_t width, const uint32_t height, const int most) {
    constexpr uint32_t SIZE = 8, GUESSES = 14;
    constexpr float WORTH = 5.0f; // what an error of 1 has to save, one of n has to save n * n times as much: this many of them for a bit
    constexpr uint32_t OTHER_GUESS = 4 * 16;
    // the bits of what is left, in 16ths: of 0 to 15, of 16 and more (by its upper half), and what errors count
    const auto table = [](const auto &value) {
        alignas(16) uint8_t all[16];
        for (int i = 0; i < 16; ++i) all[i] = static_cast<uint8_t>(value(static_cast<float>(i)));
        return _mm_load_si128(reinterpret_cast<const __m128i *>(all));
    };
    const auto bits_of = [](const float rest) { return rest == 0.0f ? 8.0f : 16.0f * (2.0f + 1.5f * std::log2(1.0f + rest)); };
    const __m128i few = table(bits_of), many = table([&](const float i) { return i == 0.0f ? 0.0f : bits_of(std::min(i * 16.0f + 8.0f, 128.0f)); });
    const __m128i errors = table([](const float e) { return std::min(e * e * 16.0f / WORTH, 50.0f); });
    const auto guesses = [&](const std::initializer_list<int> which) {
        return table([&](const float i) { return std::find(which.begin(), which.end(), static_cast<int>(i)) != which.end() ? 255.0f : 0.0f; });
    };
    const __m128i is_1 = guesses({1}), is_3 = guesses({3}), is_4 = guesses({4}), is_5 = guesses({5}), is_6_10 = guesses({6, 10}), is_8 = guesses({8}), is_9_10 = guesses({9, 10}), is_2_8_9 = guesses({2, 8, 9}),
                  is_5_10 = guesses({5, 10}), is_11 = guesses({11}), is_12 = guesses({12}), is_13 = guesses({13}), not_0 = guesses({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13});
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi8(1), low = _mm_set1_epi8(15), bit_of = table([](const float i) { return std::exp2(std::fmod(i, 8.0f)); });
    const auto average = [&](const __m128i a, const __m128i b) __attribute__((always_inline)) { return _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), one)); };
    const auto between = [](const __m128i a, const __m128i b) __attribute__((always_inline)) { return _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a)); };
    const auto copies_of = [](const uint8_t v) __attribute__((always_inline)) { return _mm_set1_epi8(static_cast<char>(v)); };
    const __m128i limit = copies_of(static_cast<uint8_t>(most));

    alignas(16) uint8_t there[32] = {}; // a bit for every alpha that can come out
    for (const uint8_t a : *alphas) there[a / 8] |= static_cast<uint8_t>(1 << a % 8);
    there[0] &= 0xFE;
    there[31] &= 0x7F;
    const __m128i there_low = _mm_load_si128(reinterpret_cast<const __m128i *>(there)), there_high = _mm_load_si128(reinterpret_cast<const __m128i *>(there + 16));
    const uint32_t tiles_x = shrunk(width, 3), tiles_y = shrunk(height, 3);
    std::vector<uint32_t> modes(size_t{tiles_x} * tiles_y, GUESSES);
    uint8_t *all = alphas->data();
    // the first row and column have no choice
    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            const uint32_t x0 = std::max(tx * SIZE, 1u), y0 = std::max(ty * SIZE, 1u), x1 = std::min((tx + 1) * SIZE, width), y1 = std::min((ty + 1) * SIZE, height);
            const auto can_move = [](const uint8_t a) { return a != 0 && a != 255; };
            bool any = false;
            for (uint32_t y = y0; y < y1; ++y) any |= std::any_of(all + size_t{y} * width + x0, all + size_t{y} * width + x1, can_move);
            if (!any) continue;
            __m128i rows[2][2 * SIZE + 2], tile[SIZE][2 * SIZE], bits[2] = {zero, zero};
            for (uint32_t x = x0 - 1; x <= std::min(x1 + SIZE, width); ++x) rows[0][x - x0 + 1] = copies_of(all[size_t{y0 - 1} * width + x]); // after the end of a row comes the next one
            for (uint32_t y = y0; y < y1; ++y) {
                const uint8_t *row = all + size_t{y} * width;
                const __m128i *above = rows[(y - y0) & 1];
                __m128i *here = rows[(y - y0 + 1) & 1], left = copies_of(row[x0 - 1]);
                here[0] = left;
                const uint32_t end = std::min(x1 + (y1 - 1 - y), width);
                for (uint32_t x = x0; x < end; ++x) {
                    const __m128i corner = above[x - x0], top = above[x - x0 + 1], right = above[x - x0 + 2], alpha = copies_of(row[x]);
                    const __m128i with_left = average(left, _mm_blendv_epi8(_mm_blendv_epi8(_mm_blendv_epi8(top, corner, is_6_10), right, is_5), left, is_1));
                    const __m128i with_top = average(top, _mm_blendv_epi8(_mm_blendv_epi8(top, corner, is_8), right, is_9_10));
                    __m128i guess = _mm_blendv_epi8(_mm_blendv_epi8(with_left, with_top, is_2_8_9), average(with_left, with_top), is_5_10);
                    guess = _mm_and_si128(_mm_blendv_epi8(_mm_blendv_epi8(guess, right, is_3), corner, is_4), not_0);
                    const __m128i left_is_closer = _mm_cmpeq_epi8(_mm_subs_epu8(between(left, corner), between(top, corner)), zero);
                    guess = _mm_blendv_epi8(guess, _mm_blendv_epi8(left, top, left_is_closer), is_11);
                    guess = _mm_blendv_epi8(guess, _mm_subs_epu8(_mm_adds_epu8(top, _mm_subs_epu8(left, corner)), _mm_subs_epu8(corner, left)), is_12);
                    const auto half = [&](const __m128i v) __attribute__((always_inline)) { return _mm_and_si128(_mm_srli_epi16(v, 1), _mm_set1_epi8(127)); };
                    guess = _mm_blendv_epi8(guess, _mm_subs_epu8(_mm_adds_epu8(guess, half(_mm_subs_epu8(guess, corner))), half(_mm_subs_epu8(corner, guess))), is_13);

                    const __m128i off = between(guess, alpha), eighth = _mm_and_si128(_mm_srli_epi16(guess, 3), low);
                    const __m128i is_there = _mm_and_si128(_mm_blendv_epi8(_mm_shuffle_epi8(there_low, eighth), _mm_shuffle_epi8(there_high, eighth), guess), _mm_shuffle_epi8(bit_of, _mm_and_si128(guess, low)));
                    const __m128i away = _mm_or_si128(_mm_subs_epu8(off, can_move(row[x]) ? limit : zero), _mm_cmpeq_epi8(is_there, zero));
                    const __m128i close = _mm_cmpeq_epi8(away, zero);
                    left = _mm_blendv_epi8(alpha, guess, close);
                    here[x - x0 + 1] = tile[y - y0][x - x0] = left;
                    if (x >= x1) continue;
                    const __m128i rest = _mm_abs_epi8(_mm_sub_epi8(left, guess));
                    const __m128i cost = _mm_add_epi8(_mm_add_epi8(_mm_shuffle_epi8(few, _mm_adds_epu8(rest, _mm_set1_epi8(0x70))), _mm_shuffle_epi8(many, _mm_and_si128(_mm_srli_epi16(rest, 4), low))),
                                                      _mm_shuffle_epi8(errors, _mm_and_si128(off, close)));
                    bits[0] = _mm_add_epi16(bits[0], _mm_unpacklo_epi8(cost, zero));
                    bits[1] = _mm_add_epi16(bits[1], _mm_unpackhi_epi8(cost, zero));
                }
                here[end - x0 + 1] = copies_of(row[end]);
            }
            alignas(16) uint16_t sums[16];
            _mm_store_si128(reinterpret_cast<__m128i *>(sums), bits[0]);
            _mm_store_si128(reinterpret_cast<__m128i *>(sums + 8), bits[1]);
            const uint32_t left = tx > 0 ? modes[ty * tiles_x + tx - 1] : GUESSES, above = ty > 0 ? modes[(ty - 1) * tiles_x + tx] : GUESSES;
            uint32_t best = 0, least = std::numeric_limits<uint32_t>::max();
            for (uint32_t mode = 0; mode < GUESSES; ++mode) {
                const uint32_t sum = sums[mode] + (mode == left || mode == above ? 0 : OTHER_GUESS);
                if (sum < least) {
                    least = sum;
                    best = mode;
                }
            }
            modes[ty * tiles_x + tx] = best;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) all[size_t{y} * width + x] = reinterpret_cast<const uint8_t *>(&tile[y - y0][x - x0])[best];
            }
        }
    }
}

} // namespace

void alpha_encode(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height, const int most, std::vector<uint8_t> *out) {
    std::vector<uint8_t> alphas(size_t{width} * height + 1); // the first one after the end gets looked at
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *row = pixels + y * stride;
        for (uint32_t x = 0; x < width; ++x) alphas[size_t{y} * width + x] = static_cast<uint8_t>(row[x] >> 24);
    }
    if (most > 0) move_to_guesses(&alphas, width, height, most);
    // it is the green of a lossless picture
    std::vector<uint32_t> all(size_t{width} * height);
    for (size_t i = 0; i < all.size(); ++i) all[i] = 0xFF000000u | uint32_t{alphas[i]} << 8;
    out->assign(1, 1);
    bit_writer_t w{out};
    write_stream(w, all, width, height);
    w.align();
}

void lossless_encode(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height, const bool alpha, std::vector<uint8_t> *out) {
    std::vector<uint32_t> all(size_t{width} * height);
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *row = pixels + y * stride;
        for (uint32_t x = 0; x < width; ++x) all[size_t{y} * width + x] = alpha ? row[x] : row[x] | 0xFF000000u;
    }
    out->assign(1, 0x2F);
    bit_writer_t w{out};
    w.put(width - 1, 14);
    w.put(height - 1, 14);
    w.put(alpha, 1);
    w.put(0, 3);
    write_stream(w, all, width, height);
    w.align();
}

} // namespace openrast::webp
