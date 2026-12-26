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
 * @brief the way through the picture that takes the least bits
 * @param closest how many of the closest pixels are tried as the start of a copy everywhere
 */
std::vector<token_t> find_tokens(const uint32_t *pixels, const uint32_t count, const uint32_t width, const std::vector<copy_t> &copies, const cache_hits_t &hits, const costs_t &costs, const uint32_t closest) {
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
    alignas(32) std::array<float, SHORT + 9> length_bits{};
    for (uint32_t length = 2; length <= SHORT; ++length) length_bits[length] = bits_of_length(length);
    // the closest pixels take the fewest bits to say where they are
    struct close_t {
        uint32_t distance;
        float bits;
    };
    std::vector<close_t> close;
    for (uint32_t number = 1; number <= closest; ++number) {
        const uint32_t distance = distance_of(number, width);
        if (std::none_of(close.begin(), close.end(), [&](const close_t &c) { return c.distance == distance; })) close.push_back({distance, bits_of_distance(distance)});
    }
    std::stable_sort(close.begin(), close.end(), [](const close_t &a, const close_t &b) { return a.bits < b.bits; });

    // up to each pixel: the least bits, and the copy that ends there or a length of 0
    std::vector<float> least(count + 1 + 8, std::numeric_limits<float>::max());
    std::vector<uint32_t> lengths(count + 1 + 8, 0), distances(count + 1 + 8, 0);
    least[0] = 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
        const float before = least[i];
        float bits = before;
        for_each_symbol(token_of(pixels, hits, i), [&](const int symbol) { bits += bits_of(symbol); });
        if (bits < least[i + 1]) {
            least[i + 1] = bits;
            lengths[i + 1] = 0;
        }
        // a copy can be shorter than possible. the cheapest distances come first, the others only matter when more is the same
        const uint32_t most = std::min(count - i, SHORT);
        uint32_t covered = 1;
        const auto copy = [&](const uint32_t length, const uint32_t distance, const float distance_bits) __attribute__((always_inline)) {
            const __m256 all = _mm256_set1_ps(before + distance_bits);
            const __m256i last = _mm256_set1_epi32(static_cast<int>(length));
            __m256i n = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(covered)), _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8));
            for (uint32_t k = covered + 1; k <= length; k += 8, n = _mm256_add_epi32(n, _mm256_set1_epi32(8))) {
                const __m256 now = _mm256_loadu_ps(&least[i + k]), with = _mm256_add_ps(all, _mm256_loadu_ps(&length_bits[k]));
                const __m256 better = _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(n, last)), _mm256_cmp_ps(with, now, _CMP_LT_OQ));
                if (_mm256_testz_ps(better, better)) continue;
                const __m256i mask = _mm256_castps_si256(better);
                _mm256_storeu_ps(&least[i + k], _mm256_blendv_ps(now, with, better));
                _mm256_maskstore_epi32(reinterpret_cast<int *>(&lengths[i + k]), mask, n);
                _mm256_maskstore_epi32(reinterpret_cast<int *>(&distances[i + k]), mask, _mm256_set1_epi32(static_cast<int>(distance)));
            }
            covered = length;
        };
        for (const close_t &near : close) {
            if (covered >= most) break;
            if (near.distance > i || pixels[i + covered] != pixels[i + covered - near.distance] || pixels[i] != pixels[i - near.distance]) continue;
            const uint32_t length = same_pixels(pixels + i, pixels + i - near.distance, most);
            if (length > covered) copy(length, near.distance, near.bits);
        }
        const copy_t &c = copies[i];
        if (c.length <= covered) continue;
        const float distance_bits = bits_of_distance(c.distance);
        if (covered < most) copy(std::min(c.length, SHORT), c.distance, distance_bits);
        if (c.length <= SHORT) continue;
        const float all = before + distance_bits + bits_of_length(c.length);
        if (all < least[i + c.length]) {
            least[i + c.length] = all;
            lengths[i + c.length] = c.length;
            distances[i + c.length] = c.distance;
        }
    }
    std::vector<token_t> tokens;
    for (uint32_t i = count; i > 0;) {
        if (lengths[i] == 0) {
            --i;
            tokens.push_back(token_of(pixels, hits, i));
        } else {
            tokens.push_back({number_of_distance(distances[i], width), lengths[i]});
            i -= lengths[i];
        }
    }
    std::reverse(tokens.begin(), tokens.end());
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
    const bool only_one = std::count_if(length_counts, length_counts + LENGTH_SYMBOLS, [](const uint32_t n) { return n > 0; }) == 1;
    huffman_lengths(length_counts, LENGTH_SYMBOLS, 7, length_lengths);
    if (only_one) {
        for (int i = 0; i < LENGTH_SYMBOLS; ++i) length_lengths[i] = length_counts[i] > 0;
    }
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
        if (!only_one) w.put(length_bits[s.symbol], length_lengths[s.symbol]);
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

/**
 * @brief writes a picture inside of the file: the pixels themselves, or what was done with their tiles
 * @param whole the pixels themselves, only those can have groups
 */
void write_picture(bit_writer_t &w, const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height, const bool whole) {
    const auto count = static_cast<uint32_t>(pixels.size());
    const std::vector<copy_t> copies = find_copies(pixels.data(), count, width);
    // the color cache that helps most when nothing is copied but long runs
    cache_hits_t hits = find_hits(pixels.data(), count, 0);
    const auto count_tokens = [](const std::vector<token_t> &tokens, const int cache_bits) {
        counts_t counts(cache_bits);
        for (const token_t &t : tokens) for_each_symbol(t, [&](const int symbol) { ++counts.of[static_cast<size_t>(symbol)]; });
        return counts;
    };
    const auto simple_tokens = [&](const cache_hits_t &h) {
        std::vector<token_t> tokens;
        for (uint32_t i = 0; i < count;) {
            const uint32_t most = std::min(count - i, LONGEST_COPY);
            const uint32_t left = i >= 1 ? same_pixels(&pixels[i], &pixels[i - 1], most) : 0, above = i >= width ? same_pixels(&pixels[i], &pixels[i - width], most) : 0, near = std::max(left, above);
            if (copies[i].length >= 2 * near + 8) {
                tokens.push_back({number_of_distance(copies[i].distance, width), copies[i].length});
                i += copies[i].length;
            } else if (near >= 4) {
                tokens.push_back({number_of_distance(above >= left ? width : 1, width), near});
                i += near;
            } else {
                tokens.push_back(token_of(pixels.data(), h, i++));
            }
        }
        return tokens;
    };
    std::vector<token_t> tokens = simple_tokens(hits);
    if (whole) {
        float least = size_of(count_tokens(tokens, 0));
        for (const int bits : {2, 5, 8, 11}) {
            cache_hits_t other = find_hits(pixels.data(), count, bits);
            std::vector<token_t> with = simple_tokens(other);
            const float size = size_of(count_tokens(with, bits));
            if (size < least) {
                least = size;
                hits = std::move(other);
                tokens = std::move(with);
            }
        }
    }
    costs_t costs(hits.bits);
    for (const uint32_t closest : {12, 40}) {
        find_costs(count_tokens(tokens, hits.bits), &costs);
        tokens = find_tokens(pixels.data(), count, width, copies, hits, costs, closest);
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
            write_picture(w, numbers, tiles_x, tiles_y, false);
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
 * @brief takes a part of green away from red and blue, and one of red from blue: on the same surface they change together
 * @return the parts of every tile, as the pixels of a picture. empty when it isn't worth it, then the pixels stay as they are
 */
std::vector<uint32_t> separate(std::vector<uint32_t> *pixels, const uint32_t width, const uint32_t height, const int tile_bits) {
    constexpr uint32_t OTHER_PART = 8 * 256; // what it takes to write one that the tiles next to it don't have
    constexpr uint64_t LEAST_SAVED = 64 * 8 * 256;
    constexpr int ROUNDS = 2;
    const uint32_t tiles_x = shrunk(width, tile_bits), tiles_y = shrunk(height, tile_bits), size = 1u << tile_bits;
    // the parts are where their colors are in what they get taken away from: green from red, green from blue, red from blue
    const auto pack = [](const int red_green, const int blue_green, const int blue_red) {
        return 0xFF000000u | static_cast<uint32_t>(static_cast<uint8_t>(blue_red)) << 16 | static_cast<uint32_t>(static_cast<uint8_t>(blue_green)) << 8 | static_cast<uint8_t>(red_green);
    };
    std::vector<uint32_t> parts(size_t{tiles_x} * tiles_y, pack(0, 0, 0));

    using counts_of_bytes_t = std::array<uint32_t, 256>;
    counts_of_bytes_t reds{}, blues{};
    for (const uint32_t p : *pixels) {
        ++reds[p >> 16 & 0xFF];
        ++blues[p & 0xFF];
    }
    const auto costs_of = [&](const counts_of_bytes_t &counts) {
        byte_costs_t costs{};
        const float all = std::log2(static_cast<float>(pixels->size()) + 1.0f);
        for (size_t i = 0; i < 256; ++i) costs[i] = static_cast<uint16_t>(256.0f * (all + 1.0f - std::log2(static_cast<float>(counts[i]) + 0.5f)));
        return costs;
    };
    std::vector<uint32_t> tile;
    uint64_t saved = 0;
    for (int round = 0; round < ROUNDS; ++round) {
        saved = 0;
        const byte_costs_t red_costs = costs_of(reds), blue_costs = costs_of(blues);
        reds.fill(0);
        blues.fill(0);
        for (uint32_t ty = 0; ty < tiles_y; ++ty) {
            for (uint32_t tx = 0; tx < tiles_x; ++tx) {
                tile.clear();
                float gg = 0.0f, gr = 0.0f, gb = 0.0f, rr = 0.0f, rb = 0.0f;
                for (uint32_t y = ty * size; y < std::min((ty + 1) * size, height); ++y) {
                    for (uint32_t x = tx * size; x < std::min((tx + 1) * size, width); ++x) {
                        const uint32_t p = (*pixels)[size_t{y} * width + x];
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
                const uint32_t whole = red_bits(0) + blue_bits(0, 0);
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
                if (rr > 0.0f) try_blue(0, factor_of(rb / rr), OTHER_PART);
                const float both = gg * rr - gr * gr;
                if (both > 0.01f * gg * rr) try_blue(factor_of((gb * rr - rb * gr) / both), factor_of((rb * gg - gb * gr) / both), 2 * OTHER_PART);
                saved += whole - red_least - blue_least;
                parts[ty * tiles_x + tx] = pack(red_green, blue_green, blue_red);
                for (const uint32_t p : tile) {
                    ++reds[red_without(p, red_green)];
                    ++blues[blue_without(p, blue_green, blue_red)];
                }
            }
        }
    }
    if (saved < LEAST_SAVED) return {};
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t &p = (*pixels)[size_t{y} * width + x];
            const uint32_t part = parts[size_t{y >> tile_bits} * tiles_x + (x >> tile_bits)];
            const auto red = static_cast<uint8_t>(part_of(part, p >> 8)), blue = static_cast<uint8_t>(part_of(part >> 8, p >> 8) + part_of(part >> 16, p >> 16));
            p = subtract_colors(p, uint32_t{red} << 16 | blue);
        }
    }
    return parts;
}

/**
 * @brief what to do with the pixels before they are written
 */
struct steps_t {
    bool predict;        // or leave them as they are, colors that come back again and again take less that way
    bool subtract_green; // from red and blue, before that
};

/**
 * @brief finds out by simple guesses what takes the fewest bits
 */
steps_t find_steps(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height) {
    using counts_of_bytes_t = std::array<uint32_t, 256>;
    struct channels_t {
        std::array<counts_of_bytes_t, 4> as_is{};
        std::array<counts_of_bytes_t, 2> without_green{}; // blue and red
        void add(const uint32_t p) {
            for (size_t c = 0; c < 4; ++c) ++as_is[c][p >> 8 * c & 0xFF];
            for (size_t c = 0; c < 2; ++c) ++without_green[c][((p >> 16 * c) - (p >> 8)) & 0xFF];
        }
    } plain, rest;
    std::vector<uint32_t> colors(size_t{1} << 16, 0); // by a hash
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *row = pixels.data() + size_t{y} * width, *above = y > 0 ? row - width : row;
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t p = row[x], left = x > 0 ? row[x - 1] : y > 0 ? above[0] : 0xFF000000u, top = y > 0 ? above[x] : left, corner = x > 0 && y > 0 ? above[x - 1] : left;
            if (p == left || p == top) continue; // these get copied whatever happens
            uint32_t guess = 0;
            for (int shift = 0; shift < 32; shift += 8) {
                const auto at = [shift](const uint32_t color) { return static_cast<int>(color >> shift & 0xFF); };
                guess |= static_cast<uint32_t>(std::clamp(at(left) + at(top) - at(corner), 0, 255)) << shift;
            }
            plain.add(p);
            rest.add(subtract_colors(p, guess));
            ++colors[p * 0x9E3779B1u >> 16];
        }
    }
    // with what it takes to say how long the code of each is
    const auto bits_of = [](const auto &counts, const double each) {
        double all = 0.0, sum = 0.0, used = 0.0;
        for (const uint32_t n : counts) {
            if (n == 0) continue;
            all += n;
            sum += n * std::log2(static_cast<double>(n));
            used += 1.0;
        }
        return all > 0.0 ? all * std::log2(all) - sum + each * used : 0.0;
    };
    // both ways: with the green in red and blue, and without
    const auto of_channels = [&](const channels_t &c) {
        const double others = bits_of(c.as_is[1], 5.0) + bits_of(c.as_is[3], 5.0);
        return std::array<double, 2>{others + bits_of(c.as_is[0], 5.0) + bits_of(c.as_is[2], 5.0), others + bits_of(c.without_green[0], 5.0) + bits_of(c.without_green[1], 5.0)};
    };
    const std::array<double, 2> bits_plain = of_channels(plain), bits_rest = of_channels(rest);
    double least_plain = std::min(bits_plain[0], bits_plain[1]);
    // or whole pixels, when there aren't too many colors
    const auto used = static_cast<size_t>(std::count_if(colors.begin(), colors.end(), [](const uint32_t n) { return n > 0; }));
    if (used < colors.size() / 4) least_plain = std::min(least_plain, bits_of(colors, 24.0));
    // when it's all the same the pixels stay as they are, then whatever is in there twice can be copied
    const bool predict = std::min(bits_rest[0], bits_rest[1]) < 0.97 * least_plain;
    const std::array<double, 2> &bits = predict ? bits_rest : bits_plain;
    return {predict, bits[1] < bits[0]};
}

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
 * @brief writes the colors of a picture and then only their numbers, several of them in one pixel when there are few
 */
void write_numbers(bit_writer_t &w, const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height, const std::vector<uint32_t> &colors) {
    const auto count = static_cast<uint32_t>(colors.size());
    const int bits = count > 16 ? 0 : count > 4 ? 1 : count > 2 ? 2 : 3;
    w.put(1, 1);
    w.put(PALETTE, 2);
    w.put(count - 1, 8);
    std::vector<uint32_t> differences(colors);
    for (uint32_t i = count - 1; i > 0; --i) differences[i] = subtract_colors(colors[i], colors[i - 1]);
    write_picture(w, differences, count, 1, false);
    const uint32_t packed_width = shrunk(width, bits);
    std::vector<uint32_t> packed(size_t{packed_width} * height, 0xFF000000u);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const auto number = static_cast<uint32_t>(std::lower_bound(colors.begin(), colors.end(), pixels[size_t{y} * width + x]) - colors.begin());
            packed[size_t{y} * packed_width + (x >> bits)] |= number << (8 + (x & ((1u << bits) - 1)) * (8u >> bits));
        }
    }
    w.put(0, 1);
    write_picture(w, packed, packed_width, height, true);
}

/**
 * @brief writes everything after the header
 */
void write_stream(bit_writer_t &w, std::vector<uint32_t> pixels, const uint32_t width, const uint32_t height) {
    const steps_t steps = find_steps(pixels, width, height);
    if (!steps.predict) {
        const std::vector<uint32_t> colors = find_colors(pixels, 256);
        if (!colors.empty()) {
            write_numbers(w, pixels, width, height, colors);
            return;
        }
    }
    const auto write_tiles = [&](const uint32_t kind, const std::vector<uint32_t> &tiles, const int bits) {
        w.put(1, 1);
        w.put(kind, 2);
        w.put(static_cast<uint32_t>(bits - 2), 3);
        write_picture(w, tiles, shrunk(width, bits), shrunk(height, bits), false);
    };
    if (steps.subtract_green) {
        w.put(1, 1);
        w.put(SUBTRACT_GREEN, 2);
        for (uint32_t &p : pixels) p = subtract_colors(p, (p >> 8 & 0xFF) * 0x00010001u);
    }
    if (steps.predict) {
        write_tiles(PREDICT, predict(&pixels, width, height, 3), 3);
        const std::vector<uint32_t> parts = separate(&pixels, width, height, 4);
        if (!parts.empty()) write_tiles(COLORS, parts, 4);
    }
    w.put(0, 1);
    write_picture(w, pixels, width, height, true);
}

} // namespace

void alpha_encode(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height, std::vector<uint8_t> *out) {
    // it is the green of a lossless picture
    std::vector<uint32_t> all(size_t{width} * height);
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *row = pixels + y * stride;
        for (uint32_t x = 0; x < width; ++x) all[size_t{y} * width + x] = 0xFF000000u | row[x] >> 24 << 8;
    }
    out->assign(1, 1);
    bit_writer_t w{out};
    write_stream(w, std::move(all), width, height);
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
    write_stream(w, std::move(all), width, height);
    w.align();
}

} // namespace openrast::webp
