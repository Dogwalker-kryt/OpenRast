/**
 * @file
 * @brief writes lossy webp: a key frame of VP8 (RFC 6386).
 *
 * there are several ways to guess a block from the pixels around it, and to round what is left. the encoder tries them and takes the one
 * with the least error plus bits, one bit is worth as much as an error that depends on the quality. it goes over the picture twice: how
 * many bits something takes depends on how often it is in there. where the picture can be seen through, errors count less
 */

#include "webp.hpp"
#include "webp_pixels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace openrast::webp {

namespace {

// found by trying: with these the files are the smallest at the same error, on average over pictures of all kinds
constexpr float BIT_WORTH = 0.016f;     // the error one bit is worth, as squared pixels, for a step of 1. it grows with the square of the step
constexpr float COLOR_WEIGHT = 1.25f;   // how much more an error in the colors counts, each is for 2 x 2 pixels
constexpr float PASSED_ON = 0.85f;      // of what a color is off, the blocks next to it make up for this much
constexpr float SHARPER = 0.7f;         // of what the colors lose when the decoder spreads them over 2 x 2 pixels
constexpr int CANDIDATES = 3;           // of the 10 guesses for 4 x 4 pixels, so many are rounded with care
constexpr float LEAST_WEIGHT = 0.002f;  // errors count at least this much, even where nearly nothing can be seen: other blocks get guessed from there
constexpr float HALF_HIDDEN = 0.03f;    // with this weight a pixel is made half of what is really there and half of what takes the fewest bits

// ---- writing ----

/**
 * @brief writes yes and no answers. how likely a no is has to be known for each, in 256ths
 */
struct bool_writer_t {
    std::vector<uint8_t> bytes;
    uint64_t low = 0;     // where the numbers begin that stand for all answers so far
    uint32_t range = 254; // how many there are, one less than it is
    int waiting = 0;      // bits of low that aren't in bytes yet, besides the 8 that can still change

    __attribute__((always_inline)) void put(const bool yes, const uint32_t odds) {
        const uint32_t split = range * odds >> 8;
        if (yes) low += split + 1;
        const uint32_t left = yes ? range - split : split + 1;
        const int shift = __builtin_clz(left) - 24;
        range = (left << shift) - 1;
        low <<= shift;
        waiting += shift;
        if (__builtin_expect(waiting >= 40, 0)) flush(5);
    }

    void flush(const int count) {
        const int rest = waiting + 8 - 8 * count;
        const uint64_t out = low >> rest;
        low &= (uint64_t{1} << rest) - 1;
        waiting -= 8 * count;
        if (out >> (8 * count)) { // one more than fits, goes to the bytes before
            size_t i = bytes.size() - 1;
            while (bytes[i] == 255) bytes[i--] = 0;
            ++bytes[i];
        }
        for (int i = count - 1; i >= 0; --i) bytes.push_back(static_cast<uint8_t>(out >> 8 * i));
    }

    void number(const uint32_t value, int count) {
        while (count-- > 0) put(value >> count & 1, 128);
    }

    void finish() {
        // all bits that are left, with zeros up to a whole byte
        const int more = (8 - waiting % 8) % 8;
        low <<= more;
        waiting += more;
        flush(waiting / 8 + 1);
    }
};

// ---- how many bits things take ----

constexpr int BIT = 256; // costs are in 256ths of a bit

/**
 * @brief how many bits an answer takes that is this likely, in 256ths
 */
struct answer_costs_t {
    uint16_t cost[257];
};
constexpr answer_costs_t make_answer_costs() {
    answer_costs_t all{};
    for (int odds = 1; odds <= 256; ++odds) {
        // the logarithm, one bit after the other
        double x = 256.0 / odds;
        int whole = 0;
        while (x >= 2.0) {
            x /= 2.0;
            ++whole;
        }
        double fraction = 0.0, bit = 0.5;
        for (int i = 0; i < 16; ++i, bit /= 2.0) {
            x *= x;
            if (x >= 2.0) {
                x /= 2.0;
                fraction += bit;
            }
        }
        all.cost[odds] = static_cast<uint16_t>((whole + fraction) * BIT + 0.5);
    }
    all.cost[0] = 8 * BIT;
    return all;
}
constexpr answer_costs_t ANSWER_COSTS = make_answer_costs();
constexpr int cost_of(const bool yes, const int odds) { return ANSWER_COSTS.cost[yes ? 256 - odds : odds]; }

constexpr int MOST_LEVEL = 2047;
enum { CLASS_0, CLASS_1, CLASS_2, CLASS_3, CLASS_4, CLASS_5, CLASS_7, CLASS_11, CLASS_19, CLASS_35, CLASS_67, CLASSES };

/**
 * @brief of every number: its class, which says what questions there are about it, and the bits after those, which always take the same
 */
struct numbers_t {
    uint8_t kind[MOST_LEVEL + 1];
    uint16_t fixed[MOST_LEVEL + 1];
};
constexpr numbers_t make_numbers() {
    numbers_t all{};
    for (int n = 1; n <= MOST_LEVEL; ++n) {
        int cost = BIT; // the sign
        int kind = n <= 4 ? n : n <= 6 ? CLASS_5 : n <= 10 ? CLASS_7 : n <= 18 ? CLASS_11 : n <= 34 ? CLASS_19 : n <= 66 ? CLASS_35 : CLASS_67;
        if (kind == CLASS_5) cost += cost_of(n == 6, 159);
        if (kind == CLASS_7) cost += cost_of(n >= 9, 165) + cost_of((n - 7) & 1, 145);
        if (kind >= CLASS_11) {
            const int big = kind - CLASS_11, rest = n - 3 - (8 << big);
            int bits = 0;
            while (BIG_NUMBER_ODDS[big][bits]) ++bits;
            for (int i = 0; i < bits; ++i) cost += cost_of(rest >> (bits - 1 - i) & 1, BIG_NUMBER_ODDS[big][i]);
        }
        all.kind[n] = static_cast<uint8_t>(kind);
        all.fixed[n] = static_cast<uint16_t>(cost);
    }
    return all;
}
constexpr numbers_t NUMBERS = make_numbers();

/**
 * @brief how many bits the numbers of a kind of block take, for the odds of a file
 */
struct kind_costs_t {
    uint16_t number[BANDS + 1][CONTEXTS][CLASSES + 1]; // together with the answer that the block goes on
    uint16_t after_zero[BANDS + 1][CLASSES + 1];       // where that is clear
    uint16_t end[BANDS + 1][CONTEXTS];                 // it ends here. always 0 after the last one
    uint16_t zeros[16 + 1];                            // of all zeros up to a position, each after another one
};

void make_costs(const uint8_t (&odds)[BANDS][CONTEXTS][TOKENS], kind_costs_t *out) {
    std::memset(out, 0, sizeof(*out));
    for (int band = 0; band < BANDS; ++band) {
        for (int context = 0; context < CONTEXTS; ++context) {
            const uint8_t *o = odds[band][context];
            const auto cost = [&](const std::initializer_list<int> answers) { // questions, the ones with a no as -1 - question
                int all = 0;
                for (const int a : answers) all += a >= 0 ? cost_of(true, o[a]) : cost_of(false, o[-1 - a]);
                return static_cast<uint16_t>(all);
            };
            const auto no = [](const int question) { return -1 - question; };
            const uint16_t classes[CLASSES] = {cost({no(1)}),
                                               cost({1, no(2)}),
                                               cost({1, 2, no(3), no(4)}),
                                               cost({1, 2, no(3), 4, no(5)}),
                                               cost({1, 2, no(3), 4, 5}),
                                               cost({1, 2, 3, no(6), no(7)}),
                                               cost({1, 2, 3, no(6), 7}),
                                               cost({1, 2, 3, 6, no(8), no(9)}),
                                               cost({1, 2, 3, 6, no(8), 9}),
                                               cost({1, 2, 3, 6, 8, no(10)}),
                                               cost({1, 2, 3, 6, 8, 10})};
            for (int c = 0; c < CLASSES; ++c) {
                out->number[band][context][c] = static_cast<uint16_t>(classes[c] + cost_of(true, o[0]));
                if (context == 0) out->after_zero[band][c] = classes[c];
            }
            out->end[band][context] = static_cast<uint16_t>(cost_of(false, o[0]));
        }
    }
    for (int i = 0; i < 16; ++i) out->zeros[i + 1] = static_cast<uint16_t>(out->zeros[i] + out->after_zero[BAND[i]][CLASS_0]);
}

// position -> its band, with one of its own after the last
constexpr uint8_t BAND_OF[16 + 1] = {0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 8};

// ---- from pixels to waves ----

/**
 * @brief one direction of 4 blocks side by side
 */
__attribute__((always_inline)) inline void forward_waves(__m256i (&v)[4]) {
    const auto times = [](const __m256i x, const double factor) __attribute__((always_inline)) { return _mm256_mulhrs_epi16(x, _mm256_set1_epi16(static_cast<int16_t>(factor * 32768 + 0.5))); };
    constexpr double FAR = 0.30656296, NEAR = 0.54119610; // sqrt(2) * cos(pi / 8) - 1 and sqrt(2) * sin(pi / 8)
    const __m256i outer_sum = _mm256_add_epi16(v[0], v[3]), inner_sum = _mm256_add_epi16(v[1], v[2]);
    const __m256i outer = _mm256_sub_epi16(v[0], v[3]), inner = _mm256_sub_epi16(v[1], v[2]);
    v[0] = _mm256_add_epi16(outer_sum, inner_sum);
    v[1] = _mm256_add_epi16(_mm256_add_epi16(outer, times(outer, FAR)), times(inner, NEAR));
    v[2] = _mm256_sub_epi16(outer_sum, inner_sum);
    v[3] = _mm256_sub_epi16(times(outer, NEAR), _mm256_add_epi16(inner, times(inner, FAR)));
}

/**
 * @brief turns 4 blocks around, each is in 64 bits of the 4 rows
 */
__attribute__((always_inline)) inline void transpose(__m256i (&v)[4]) {
    const __m256i a = _mm256_unpacklo_epi16(v[0], v[1]), b = _mm256_unpacklo_epi16(v[2], v[3]), c = _mm256_unpackhi_epi16(v[0], v[1]), d = _mm256_unpackhi_epi16(v[2], v[3]);
    const __m256i e = _mm256_unpacklo_epi32(a, b), f = _mm256_unpacklo_epi32(c, d), g = _mm256_unpackhi_epi32(a, b), h = _mm256_unpackhi_epi32(c, d);
    v[0] = _mm256_unpacklo_epi64(e, f);
    v[1] = _mm256_unpackhi_epi64(e, f);
    v[2] = _mm256_unpacklo_epi64(g, h);
    v[3] = _mm256_unpackhi_epi64(g, h);
}

/**
 * @brief from 4 rows with 4 blocks side by side each to 4 blocks one after the other. and back, it is the same
 */
__attribute__((always_inline)) inline void rows_to_blocks(__m256i (&v)[4]) {
    const __m256i a = _mm256_unpacklo_epi64(v[0], v[1]), b = _mm256_unpackhi_epi64(v[0], v[1]); // blocks 0 and 2, 1 and 3
    const __m256i c = _mm256_unpacklo_epi64(v[2], v[3]), d = _mm256_unpackhi_epi64(v[2], v[3]);
    v[0] = _mm256_permute2x128_si256(a, c, 0x20);
    v[1] = _mm256_permute2x128_si256(b, d, 0x20);
    v[2] = _mm256_permute2x128_si256(a, c, 0x31);
    v[3] = _mm256_permute2x128_si256(b, d, 0x31);
}
__attribute__((always_inline)) inline void blocks_to_rows(__m256i (&v)[4]) {
    const __m256i a = _mm256_unpacklo_epi64(v[0], v[1]), b = _mm256_unpackhi_epi64(v[0], v[1]); // rows 0 and 2, 1 and 3 of the first two
    const __m256i c = _mm256_unpacklo_epi64(v[2], v[3]), d = _mm256_unpackhi_epi64(v[2], v[3]);
    v[0] = _mm256_permute2x128_si256(a, c, 0x20);
    v[1] = _mm256_permute2x128_si256(b, d, 0x20);
    v[2] = _mm256_permute2x128_si256(a, c, 0x31);
    v[3] = _mm256_permute2x128_si256(b, d, 0x31);
}

/**
 * @brief the numbers of 4 blocks from what is left of their pixels, 4 rows with all of them side by side. the blocks come out one after the other
 */
__attribute__((always_inline)) inline void forward(__m256i (&v)[4]) {
    for (__m256i &row : v) row = _mm256_slli_epi16(row, 3);
    forward_waves(v);
    transpose(v);
    forward_waves(v);
    // they are turned around now, and get back by swapping rows and columns
    transpose(v);
    for (__m256i &row : v) row = _mm256_srai_epi16(_mm256_add_epi16(row, _mm256_set1_epi16(8)), 4);
    rows_to_blocks(v);
}

/**
 * @brief the numbers of 4 blocks that are one after the other
 */
__attribute__((always_inline)) inline void forward_blocks(__m256i *blocks) {
    __m256i v[4] = {blocks[0], blocks[1], blocks[2], blocks[3]};
    blocks_to_rows(v);
    forward(v);
    std::copy(v, v + 4, blocks);
}

/**
 * @brief the block with the averages of 16 others
 */
void forward_averages(const int16_t (*in)[16], int16_t *out) {
    int half[16];
    for (int i = 0; i < 4; ++i) {
        const int a = in[i][0], b = in[4 + i][0], c = in[8 + i][0], d = in[12 + i][0];
        half[i] = a + b + c + d;
        half[4 + i] = a + b - c - d;
        half[8 + i] = a - b - c + d;
        half[12 + i] = a - b + c - d;
    }
    for (int i = 0; i < 4; ++i) {
        const int a = half[4 * i], b = half[4 * i + 1], c = half[4 * i + 2], d = half[4 * i + 3];
        const auto rounded = [](const int v) { return static_cast<int16_t>((v + (v > 0)) >> 1); };
        out[4 * i] = rounded(a + b + c + d);
        out[4 * i + 1] = rounded(a + b - c - d);
        out[4 * i + 2] = rounded(a - b - c + d);
        out[4 * i + 3] = rounded(a - b + c - d);
    }
}

// ---- rounding ----

/**
 * @brief the steps of a kind of block, by position in the file
 */
struct quantizer_t {
    __m256i steps;
    __m256i inverse; // 65536 / step
    __m256i more;    // added before the division
    int16_t step[16];
    float inverse_step[16];
    float bit;       // the error that one 256th of a bit is worth, in squared numbers

    /**
     * @param s for the first number and for the others
     * @param more_first how much gets added before the quick rounding, in 256ths of a step. half of it would give the closest number, but
     *                   smaller ones take less bits
     */
    void set(const int (&s)[2], const float bit_worth, const int more_first, const int more_others) {
        alignas(32) int16_t all[3][16];
        for (int i = 0; i < 16; ++i) {
            const int v = s[i > 0];
            all[0][i] = static_cast<int16_t>(v);
            all[1][i] = static_cast<int16_t>(65536 / v);
            all[2][i] = static_cast<int16_t>(v * (i == 0 ? more_first : more_others) / 256);
            step[i] = static_cast<int16_t>(v);
            inverse_step[i] = 1.0f / static_cast<float>(v);
        }
        steps = _mm256_load_si256(reinterpret_cast<const __m256i *>(all[0]));
        inverse = _mm256_load_si256(reinterpret_cast<const __m256i *>(all[1]));
        more = _mm256_load_si256(reinterpret_cast<const __m256i *>(all[2]));
        bit = bit_worth;
    }
};

/**
 * @brief the numbers of a block in the order of the file
 */
__attribute__((always_inline)) inline __m256i zigzag(const __m256i v) {
    const __m256i inside = _mm256_setr_epi8(0, 1, 2, 3, 8, 9, -1, -1, 10, 11, 4, 5, 6, 7, 12, 13, 2, 3, 8, 9, 10, 11, 4, 5, -1, -1, 6, 7, 12, 13, 14, 15);
    const __m256i across = _mm256_setr_epi8(-1, -1, -1, -1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1);
    return _mm256_or_si256(_mm256_shuffle_epi8(v, inside), _mm256_shuffle_epi8(_mm256_permute2x128_si256(v, v, 1), across));
}

/**
 * @brief a block after rounding
 */
struct rounded_t {
    alignas(32) int16_t levels[16]; // in the order of the file, with their signs
    int end;                        // after the last one that isn't 0, 0 if all are
    int rate;                       // in 256ths of a bit
    float error;                    // squared
};

int sum_of(const __m256i v) {
    const __m128i half = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i quarter = _mm_add_epi32(half, _mm_shuffle_epi32(half, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(quarter, _mm_shuffle_epi32(quarter, 0xB1)));
}

/**
 * @brief how many bits a block takes
 * @param mask the numbers that aren't 0
 */
__attribute__((always_inline)) inline int rate_of(const int16_t *magnitudes, uint32_t mask, const int first, int context, const kind_costs_t &costs) {
    int at = first, rate = 0;
    while (mask) {
        const int next = __builtin_ctz(mask);
        mask &= mask - 1;
        const int level = magnitudes[next];
        const int kind = NUMBERS.kind[level];
        if (next == at) {
            rate += costs.number[BAND_OF[at]][context][kind];
        } else {
            rate += costs.number[BAND_OF[at]][context][CLASS_0] + costs.zeros[next] - costs.zeros[at + 1] + costs.after_zero[BAND_OF[next]][kind];
        }
        rate += NUMBERS.fixed[level];
        context = level > 1 ? 2 : 1;
        at = next + 1;
    }
    return rate + costs.end[BAND_OF[at]][context];
}

/**
 * @brief rounds every number for itself
 * @param in the numbers of the block by rows
 * @param first where they begin, 1 when the average is somewhere else
 */
__attribute__((always_inline)) inline void round_quickly(const __m256i in, const int first, const int context, const quantizer_t &q, const kind_costs_t &costs, rounded_t *out) {
    __m256i v = zigzag(in);
    if (first) v = _mm256_and_si256(v, _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
    const __m256i magnitude = _mm256_abs_epi16(v);
    const __m256i level = _mm256_mulhi_epu16(_mm256_add_epi16(magnitude, q.more), q.inverse);
    const __m256i left = _mm256_sub_epi16(magnitude, _mm256_mullo_epi16(level, q.steps));
    out->error = static_cast<float>(sum_of(_mm256_madd_epi16(left, left)));
    const __m128i bytes = _mm_packs_epi16(_mm256_castsi256_si128(level), _mm256_extracti128_si256(level, 1));
    const auto mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(bytes, _mm_setzero_si128())));
    alignas(32) int16_t magnitudes[16];
    _mm256_store_si256(reinterpret_cast<__m256i *>(magnitudes), level);
    _mm256_store_si256(reinterpret_cast<__m256i *>(out->levels), _mm256_sign_epi16(level, v));
    out->end = mask ? 32 - __builtin_clz(mask) : 0;
    out->rate = rate_of(magnitudes, mask, first, context, costs);
}

/**
 * @brief finds the numbers with the least error plus bits. each can be the closest one or one less or 0
 * @param bit the error that one 256th of a bit is worth here
 */
void round_best(const __m256i in, const int first, const int context, const quantizer_t &q, const float bit, const kind_costs_t &costs, rounded_t *out) {
    alignas(32) int16_t v[16];
    _mm256_store_si256(reinterpret_cast<__m256i *>(v), zigzag(in));
    // the last one that can be more than 0
    int last = 15;
    while (last >= first && 2 * std::abs(v[last]) < q.step[last]) --last;
    std::memset(out->levels, 0, sizeof(out->levels));
    float all = 0.0f; // the error when everything is 0
    for (int i = first; i < 16; ++i) all += static_cast<float>(v[i]) * static_cast<float>(v[i]);
    out->end = 0;
    const float none = static_cast<float>(costs.end[BAND_OF[first]][context]) * bit;
    if (last < first) {
        out->rate = costs.end[BAND_OF[first]][context];
        out->error = all;
        return;
    }

    constexpr float NEVER = 1e30f;
    // after each position, for the last number being 0, 1 or more: the best sum, what it is made of
    struct step_t {
        int16_t level;
        int8_t from;
    };
    step_t steps[16][3];
    float before[3] = {NEVER, NEVER, NEVER};
    float best = none; // compared to all, errors are less than that
    int best_end = 0, best_state = 0;
    for (int i = first; i <= last; ++i) {
        const float magnitude = std::abs(static_cast<float>(v[i]));
        const int close = static_cast<int>(magnitude * q.inverse_step[i]);
        const int band = BAND_OF[i];
        float now[3] = {NEVER, NEVER, NEVER};
        const auto best_before = [&](const int kind, int8_t *from) __attribute__((always_inline)) {
            if (i == first) {
                *from = 0;
                return static_cast<float>(costs.number[band][context][kind]) * bit;
            }
            const float s0 = before[0] + static_cast<float>(costs.after_zero[band][kind]) * bit;
            const float s1 = before[1] + static_cast<float>(costs.number[band][1][kind]) * bit;
            const float s2 = before[2] + static_cast<float>(costs.number[band][2][kind]) * bit;
            float s = s0;
            *from = 0;
            if (s1 < s) {
                s = s1;
                *from = 1;
            }
            if (s2 < s) {
                s = s2;
                *from = 2;
            }
            return s;
        };
        int8_t from;
        now[0] = best_before(CLASS_0, &from);
        steps[i][0] = {0, from};
        for (int level = std::max(close, 1); level <= std::min(close + 1, MOST_LEVEL); ++level) {
            const float value = static_cast<float>(level * q.step[i]);
            const float sum = best_before(NUMBERS.kind[level], &from) + static_cast<float>(NUMBERS.fixed[level]) * bit + value * (value - 2.0f * magnitude);
            const int state = level > 1 ? 2 : 1;
            if (sum < now[state]) {
                now[state] = sum;
                steps[i][state] = {static_cast<int16_t>(level), from};
            }
        }
        for (int state = 1; state < 3; ++state) {
            const float total = now[state] + static_cast<float>(costs.end[BAND_OF[i + 1]][state]) * bit;
            if (total < best) {
                best = total;
                best_end = i + 1;
                best_state = state;
            }
        }
        std::memcpy(before, now, sizeof(before));
    }

    out->end = best_end;
    uint32_t mask = 0;
    int16_t magnitudes[16] = {};
    float error = all;
    for (int i = best_end - 1, state = best_state; i >= first; --i) {
        const step_t &s = steps[i][state];
        magnitudes[i] = s.level;
        if (s.level) {
            mask |= 1u << i;
            const auto value = static_cast<float>(s.level * q.step[i]);
            error += value * (value - 2.0f * std::abs(static_cast<float>(v[i])));
        }
        out->levels[i] = v[i] < 0 ? static_cast<int16_t>(-s.level) : s.level;
        state = s.from;
    }
    out->error = error;
    out->rate = rate_of(magnitudes, mask, first, context, costs);
}

// ---- macroblocks ----

/**
 * @brief what is written about a macroblock
 */
struct coded_t {
    uint8_t luma[16]; // like in the decoder: a small_mode_t for every 4 x 4 pixels, or a block_mode_t in the first
    uint8_t chroma;
    bool small, empty; // a mode for every 4 x 4 pixels, only guesses
    bool visible;
    uint32_t weights;  // which of the encoder's
    int8_t ends[25];   // of the blocks: 16 of the brightness, 4 of each color and the averages
    int16_t levels[25][16];
};

/**
 * @brief which blocks next to a macroblock have any numbers
 */
struct some_t {
    uint8_t luma[4], chroma[2][2], averages;
};

/**
 * @brief how much the colors of the last blocks of a macroblock are off
 */
struct rest_t {
    float chroma[2][2];
    float seen[2][2]; // how well these blocks can be seen
};

/**
 * @brief how much errors count in a macroblock. an error of a pixel gets multiplied by alpha, and squared
 */
struct weights_t {
    float luma[16], chroma[4], all; // on average, from 0 to 1
    float seen[4];                  // like alpha, for the blocks of a color
    bool mixed = false;             // some pixels can be seen better than others. only then the rest is there
    float luma_sums[16], chroma_sums[4];
    alignas(32) int16_t luma_pixels[16][16], chroma_pixels[4][16]; // of the blocks one after the other: how much stays of a pixel, up to 32767
};

/**
 * @param alpha of 16 x 16 pixels, from 0 to 1
 */
weights_t make_weights(const float (&alpha)[256]) {
    weights_t w{};
    float luma[16][16], chroma[4][16] = {};
    for (int i = 0; i < 256; ++i) {
        const int x = i % 16, y = i / 16;
        const float weight = alpha[i] * alpha[i];
        luma[y / 4 * 4 + x / 4][y % 4 * 4 + x % 4] = weight;
        chroma[y / 8 * 2 + x / 8][y / 2 % 4 * 4 + x / 2 % 4] += weight / 4.0f;
        w.mixed |= alpha[i] != alpha[0];
    }
    const auto finish = [](const float (&weights)[16], int16_t *pixels, float *sum) {
        float all = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const float stays = weights[i] * (1.0f + HALF_HIDDEN) / (weights[i] + HALF_HIDDEN);
            all += weights[i];
            *sum += stays;
            pixels[i] = static_cast<int16_t>(std::lround(32767.0f * stays));
        }
        return all / 16.0f;
    };
    for (int i = 0; i < 16; ++i) {
        w.luma[i] = finish(luma[i], w.luma_pixels[i], &w.luma_sums[i]);
        w.all += w.luma[i] / 16.0f;
    }
    for (int i = 0; i < 4; ++i) w.chroma[i] = finish(chroma[i], w.chroma_pixels[i], &w.chroma_sums[i]);
    for (float &v : w.luma) v = std::max(v, LEAST_WEIGHT);
    for (float &v : w.chroma) v = std::max(v, LEAST_WEIGHT);
    w.all = std::max(w.all, LEAST_WEIGHT);
    for (int i = 0; i < 4; ++i) w.seen[i] = std::sqrt(w.chroma[i]);
    return w;
}

struct encoder_t {
    int columns = 0, rows = 0; // of macroblocks
    planes_t source, picture;  // what it should look like, and what the decoder will have
    std::vector<coded_t> blocks;
    std::vector<weights_t> weights; // the first is for macroblocks without alpha
    bool small_guesses = true; // whether macroblocks can have guesses for every 4 x 4 pixels

    quantizer_t luma, averages, chroma;
    float bit = 0.0f;         // the error that one 256th of a bit is worth, in squared pixels
    int empty_costs[2] = {};  // of the answer whether a macroblock is empty
    coefficient_odds_t odds;
    kind_costs_t costs[KINDS];

    // of the macroblocks above and the one on the left
    std::vector<uint8_t> modes_above;
    uint8_t modes_left[4] = {};
    std::vector<some_t> some_above;
    some_t some_left = {};
    std::vector<rest_t> rests_above;
    rest_t rest_left = {};
};

// ---- the odds of a file ----

using counts_t = uint32_t[KINDS][BANDS][CONTEXTS][TOKENS][2];

/**
 * @brief counts the answers about a block
 */
void count_block(const int16_t *levels, const int end, const int first, int context, uint32_t (*counts)[CONTEXTS][TOKENS][2]) {
    int at = first;
    bool after_zero = false;
    while (true) {
        if (at == 16) return;
        uint32_t (*c)[2] = counts[BAND_OF[at]][context];
        if (!after_zero) {
            ++c[0][at < end];
            if (at >= end) return;
        }
        const int level = std::abs(levels[at++]);
        ++c[1][level > 0];
        after_zero = level == 0;
        context = std::min(level, 2);
        if (level == 0) continue;
        ++c[2][level > 1];
        if (level == 1) continue;
        ++c[3][level > 4];
        if (level <= 4) {
            ++c[4][level > 2];
            if (level > 2) ++c[5][level > 3];
            continue;
        }
        ++c[6][level > 10];
        if (level <= 10) {
            ++c[7][level > 6];
            continue;
        }
        ++c[8][level > 34];
        ++c[9 + (level > 34)][level > (level > 34 ? 66 : 18)];
    }
}

/**
 * @brief goes through all blocks with numbers in the order of the file
 * @param each called with the levels, their end, where they begin, the kind and context
 */
template <typename each_t>
void for_each_block(encoder_t &e, const each_t &each) {
    e.some_above.assign(static_cast<size_t>(e.columns), {});
    for (int row = 0; row < e.rows; ++row) {
        some_t left = {};
        for (int column = 0; column < e.columns; ++column) {
            const coded_t &m = e.blocks[static_cast<size_t>(row * e.columns + column)];
            some_t &above = e.some_above[static_cast<size_t>(column)];
            if (m.empty) {
                const uint8_t averages[2] = {above.averages, left.averages};
                above = left = {};
                if (m.small) {
                    above.averages = averages[0];
                    left.averages = averages[1];
                }
                continue;
            }
            const auto block = [&](const int i, const int kind, const int first, uint8_t &a, uint8_t &l) {
                each(m.levels[i], m.ends[i], first, kind, a + l);
                a = l = m.ends[i] > first;
            };
            if (!m.small) block(24, KIND_LUMA_DC, 0, above.averages, left.averages);
            for (int i = 0; i < 16; ++i) block(i, m.small ? KIND_LUMA_ALL : KIND_LUMA_AC, !m.small, above.luma[i % 4], left.luma[i / 4]);
            for (int i = 0; i < 8; ++i) block(16 + i, KIND_CHROMA, 0, above.chroma[i / 4][i % 2], left.chroma[i / 4][i / 2 % 2]);
        }
    }
}

/**
 * @brief the best odds for all blocks, where it is worth to write them
 */
void find_odds(encoder_t &e) {
    const auto all = std::make_unique<counts_t[]>(1);
    counts_t &counts = all[0];
    std::memset(counts, 0, sizeof(counts));
    for_each_block(e, [&](const int16_t *levels, const int end, const int first, const int kind, const int context) { count_block(levels, end, first, context, counts[kind]); });
    for (int kind = 0; kind < KINDS; ++kind) {
        for (int band = 0; band < BANDS; ++band) {
            for (int context = 0; context < CONTEXTS; ++context) {
                for (int token = 0; token < TOKENS; ++token) {
                    const uint32_t no = counts[kind][band][context][token][0], yes = counts[kind][band][context][token][1];
                    const int before = DEFAULT_ODDS[kind][band][context][token], update = UPDATE_ODDS.odds[kind][band][context][token];
                    e.odds[kind][band][context][token] = static_cast<uint8_t>(before);
                    if (no + yes == 0) continue;
                    const int better = std::clamp(static_cast<int>((uint64_t{no} * 256 + (no + yes) / 2) / (no + yes)), 1, 255);
                    const auto bits = [&](const int o) { return static_cast<double>(no) * cost_of(false, o) + static_cast<double>(yes) * cost_of(true, o); };
                    if (bits(better) + cost_of(true, update) + 8 * BIT < bits(before) + cost_of(false, update)) e.odds[kind][band][context][token] = static_cast<uint8_t>(better);
                }
            }
        }
    }
}

// ---- choosing ----

/**
 * @brief how many bits the modes take
 */
struct mode_costs_t {
    uint16_t small[SMALL_MODES][SMALL_MODES][SMALL_MODES]; // above, left, mode
    uint16_t is_small, isnt_small;
    uint16_t block[4], chroma[4];
};
constexpr mode_costs_t make_mode_costs() {
    mode_costs_t all{};
    for (int above = 0; above < SMALL_MODES; ++above) {
        for (int left = 0; left < SMALL_MODES; ++left) {
            const uint8_t *odds = SMALL_MODE_ODDS[above][left];
            // every node of the tree, parents come before their children
            int at[2 * (SMALL_MODES - 1)] = {};
            for (int node = 0; node < 2 * (SMALL_MODES - 1); node += 2) {
                for (int yes = 0; yes < 2; ++yes) {
                    const int next = SMALL_MODE_TREE[node + yes], cost = at[node] + cost_of(yes, odds[node >> 1]);
                    if (next > 0) at[next] = cost;
                    else all.small[above][left][-next] = static_cast<uint16_t>(cost);
                }
            }
        }
    }
    all.is_small = static_cast<uint16_t>(cost_of(false, 145));
    all.isnt_small = static_cast<uint16_t>(cost_of(true, 145));
    all.block[MODE_TRUE_MOTION] = static_cast<uint16_t>(cost_of(true, 156) + cost_of(true, 128));
    all.block[MODE_HORIZONTAL] = static_cast<uint16_t>(cost_of(true, 156) + cost_of(false, 128));
    all.block[MODE_VERTICAL] = static_cast<uint16_t>(cost_of(false, 156) + cost_of(true, 163));
    all.block[MODE_DC] = static_cast<uint16_t>(cost_of(false, 156) + cost_of(false, 163));
    all.chroma[MODE_DC] = static_cast<uint16_t>(cost_of(false, 142));
    all.chroma[MODE_VERTICAL] = static_cast<uint16_t>(cost_of(true, 142) + cost_of(false, 114));
    all.chroma[MODE_TRUE_MOTION] = static_cast<uint16_t>(cost_of(true, 142) + cost_of(true, 114) + cost_of(true, 183));
    all.chroma[MODE_HORIZONTAL] = static_cast<uint16_t>(cost_of(true, 142) + cost_of(true, 114) + cost_of(false, 183));
    return all;
}
constexpr mode_costs_t MODE_COSTS = make_mode_costs();

/**
 * @brief what is left of 4 blocks side by side
 */
__attribute__((always_inline)) inline void subtract_row(const uint8_t *source, const ptrdiff_t source_stride, const uint8_t *guess, const ptrdiff_t stride, __m256i (&out)[4]) {
    for (int y = 0; y < 4; ++y) {
        out[y] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(source + y * source_stride))),
                                  _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(guess + y * stride))));
    }
}

/**
 * @brief back to the numbers that get added
 */
int dequantize(const int16_t *levels, const int end, const int first, const quantizer_t &q, int16_t *out) {
    for (int i = first; i < end; ++i) out[ZIGZAG[i]] = static_cast<int16_t>(levels[i] * q.step[i]);
    return content_of(end, out[0]);
}

/**
 * @brief where a macroblock is
 */
struct place_t {
    int column, row;
    bool careful;
    uint8_t *luma, *chroma[2];
    const uint8_t *luma_source, *chroma_source[2];
    ptrdiff_t stride, chroma_stride;
    some_t *above, *left;
    uint8_t *modes_above;
    const weights_t *weights;
};

place_t place_of(encoder_t &e, const int column, const int row, const bool careful) {
    place_t p{};
    p.column = column;
    p.row = row;
    p.careful = careful;
    p.stride = e.picture.luma.stride;
    p.chroma_stride = e.picture.chroma[0].stride;
    const ptrdiff_t luma = 16 * (row * p.stride + column), chroma = 8 * (row * p.chroma_stride + column);
    p.luma = e.picture.luma.first + luma;
    p.luma_source = e.source.luma.first + luma;
    for (int color = 0; color < 2; ++color) {
        p.chroma[color] = e.picture.chroma[color].first + chroma;
        p.chroma_source[color] = e.source.chroma[color].first + chroma;
    }
    p.above = &e.some_above[static_cast<size_t>(column)];
    p.left = &e.some_left;
    p.modes_above = &e.modes_above[4 * static_cast<size_t>(column)];
    p.weights = &e.weights[e.blocks[static_cast<size_t>(row * e.columns + column)].weights];
    return p;
}

/**
 * @param weight how much an error counts here
 */
void round_block(const place_t &p, const __m256i in, const int first, const int context, const quantizer_t &q, const float weight, const kind_costs_t &costs, rounded_t *out) {
    if (p.careful) round_best(in, first, context, q, q.bit / weight, costs, out);
    else round_quickly(in, first, context, q, costs, out);
}

/**
 * @brief what is left of blocks after a guess doesn't matter where they can't be seen. it becomes the average of what can be seen there, as an
 *        edge would take bits
 * @param blocks one after the other. one where nothing can be seen gets the average of all of them
 * @param pixels, sums how much stays of the pixels
 */
template <int COUNT>
__attribute__((always_inline)) inline void smooth_hidden(__m256i *blocks, const int16_t (*pixels)[16], const float *sums) {
    constexpr float LITTLE = 0.1f; // pixels of a block that get the average of all of them
    float averages[COUNT], sum = 0.0f, weight = LITTLE;
    for (int i = 0; i < COUNT; ++i) {
        const __m256 halves = _mm256_cvtepi32_ps(_mm256_madd_epi16(blocks[i], _mm256_load_si256(reinterpret_cast<const __m256i *>(pixels[i]))));
        const __m128 four = _mm_add_ps(_mm256_castps256_ps128(halves), _mm256_extractf128_ps(halves, 1)), two = _mm_add_ps(four, _mm_movehl_ps(four, four));
        averages[i] = _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 1))) / 32767.0f;
        sum += averages[i];
        weight += sums[i];
    }
    for (int i = 0; i < COUNT; ++i) {
        const __m256i average = _mm256_set1_epi16(static_cast<int16_t>(std::lround((averages[i] + LITTLE * sum / weight) / (sums[i] + LITTLE))));
        blocks[i] = _mm256_add_epi16(average, _mm256_mulhrs_epi16(_mm256_sub_epi16(blocks[i], average), _mm256_load_si256(reinterpret_cast<const __m256i *>(pixels[i]))));
    }
}

/**
 * @brief a guess that nothing gets added to
 */
struct plain_t {
    float score = std::numeric_limits<float>::max(); // error plus bits
    uint8_t mode = 0;
    rest_t below = {}, right = {};
};

/**
 * @brief the brightness with one guess for all 16 x 16 pixels
 */
struct whole_t {
    float score = std::numeric_limits<float>::max();
    uint8_t mode = 0;
    rounded_t averages, blocks[16];
};

/**
 * @brief tries all guesses for 16 x 16 pixels
 * @param plain the best one when nothing gets added
 */
void find_whole(encoder_t &e, const place_t &p, whole_t *best, plain_t *plain) {
    whole_t both[2], *now = &both[0], *before = &both[1];
    for (int mode = 0; mode < 4; ++mode) {
        guess_block<16>(p.luma, p.stride, mode, p.column == 0, p.row == 0);
        alignas(32) int16_t numbers[16][16], averages[16];
        __m256i v[4][4];
        for (int y = 0; y < 4; ++y) subtract_row(p.luma_source + 4 * y * p.stride, p.stride, p.luma + 4 * y * p.stride, p.stride, v[y]);
        if (p.weights->mixed) {
            for (auto &row : v) rows_to_blocks(row);
            smooth_hidden<16>(v[0], p.weights->luma_pixels, p.weights->luma_sums);
            for (auto &row : v) blocks_to_rows(row);
        }
        float all = 0.0f;
        for (int y = 0; y < 4; ++y) {
            forward(v[y]);
            for (int x = 0; x < 4; ++x) {
                _mm256_store_si256(reinterpret_cast<__m256i *>(numbers[4 * y + x]), v[y][x]);
                all += static_cast<float>(sum_of(_mm256_madd_epi16(v[y][x], v[y][x]))) * p.weights->luma[4 * y + x];
            }
        }
        // numbers are twice as big as what they mean for the pixels, those of the averages four times
        const float mode_bits = static_cast<float>(MODE_COSTS.isnt_small + MODE_COSTS.block[mode]) * e.bit;
        if (all / 4.0f + mode_bits < plain->score) {
            plain->score = all / 4.0f + mode_bits;
            plain->mode = static_cast<uint8_t>(mode);
        }
        forward_averages(numbers, averages);
        round_block(p, _mm256_load_si256(reinterpret_cast<const __m256i *>(averages)), 0, p.above->averages + p.left->averages, e.averages, p.weights->all, e.costs[KIND_LUMA_DC],
                    &now->averages);
        now->mode = static_cast<uint8_t>(mode);
        now->score = mode_bits + now->averages.error / 16.0f * p.weights->all + static_cast<float>(now->averages.rate) * e.bit;
        uint8_t above[4], left[4];
        std::memcpy(above, p.above->luma, 4);
        std::memcpy(left, p.left->luma, 4);
        for (int i = 0; i < 16; ++i) {
            rounded_t &b = now->blocks[i];
            round_block(p, _mm256_load_si256(reinterpret_cast<const __m256i *>(numbers[i])), 1, above[i % 4] + left[i / 4], e.luma, p.weights->luma[i], e.costs[KIND_LUMA_AC], &b);
            above[i % 4] = left[i / 4] = b.end > 1;
            now->score += b.error / 4.0f * p.weights->luma[i] + static_cast<float>(b.rate) * e.bit;
        }
        if (now->score < before->score) std::swap(now, before);
    }
    *best = *before;
}

/**
 * @brief the brightness with a guess for every 4 x 4 pixels
 */
struct small_t {
    float score;
    uint8_t modes[16];
    rounded_t blocks[16];
};

/**
 * @brief finds the best guess for every 4 x 4 pixels, one block after the other. the picture has them afterwards
 * @return false when it gets worse than most
 */
bool find_small(encoder_t &e, const place_t &p, const float most, small_t *out) {
    uint8_t mode_above[4], mode_left[4], above[4], left[4];
    std::memcpy(mode_above, p.modes_above, 4);
    std::memcpy(mode_left, e.modes_left, 4);
    std::memcpy(above, p.above->luma, 4);
    std::memcpy(left, p.left->luma, 4);
    const uint32_t corner = load_4(p.luma - p.stride + 16);
    out->score = static_cast<float>(MODE_COSTS.is_small) * e.bit;
    for (int i = 0; i < 16; ++i) {
        uint8_t *at = p.luma + 4 * ((i / 4) * p.stride + i % 4);
        const uint8_t *from = p.luma_source + 4 * ((i / 4) * p.stride + i % 4);
        const uint32_t right_above = i % 4 == 3 ? corner : load_4(at - p.stride + 4);
        const __m256i pixels = _mm256_cvtepu8_epi16(load_4x4(from, p.stride));
        __m128i guesses[SMALL_MODES + 2];
        for (int mode = 0; mode < SMALL_MODES; ++mode) guesses[mode] = guess_small(at, p.stride, mode, right_above);
        guesses[SMALL_MODES] = guesses[SMALL_MODES + 1] = guesses[0]; // they are looked at in groups of 4
        const int context = above[i % 4] + left[i / 4];
        const float weight = p.weights->luma[i];
        const uint16_t *mode_costs = MODE_COSTS.small[mode_above[i % 4]][mode_left[i / 4]];
        const auto score_of = [&](const rounded_t &b, const int mode) { return b.error / 4.0f * weight + static_cast<float>(b.rate + mode_costs[mode]) * e.bit; };

        // a quick look at all of them, a closer one at the best
        __m256i numbers[SMALL_MODES + 2];
        float scores[SMALL_MODES], best = std::numeric_limits<float>::max();
        for (int mode = 0; mode < SMALL_MODES; ++mode) {
            if (mode % 4 == 0) {
                __m256i *v = numbers + mode;
                for (int k = 0; k < 4; ++k) {
                    v[k] = _mm256_sub_epi16(pixels, _mm256_cvtepu8_epi16(guesses[mode + k]));
                    if (p.weights->mixed) smooth_hidden<1>(&v[k], &p.weights->luma_pixels[i], &p.weights->luma_sums[i]);
                }
                forward_blocks(v);
            }
            rounded_t b;
            round_quickly(numbers[mode], 0, context, e.luma, e.costs[KIND_LUMA_ALL], &b);
            scores[mode] = score_of(b, mode);
            if (!p.careful && scores[mode] < best) {
                best = scores[mode];
                out->blocks[i] = b;
                out->modes[i] = static_cast<uint8_t>(mode);
            }
        }
        for (int k = 0; k < CANDIDATES && p.careful; ++k) {
            const auto mode = static_cast<int>(std::min_element(scores, scores + SMALL_MODES) - scores);
            scores[mode] = std::numeric_limits<float>::max();
            rounded_t b;
            round_best(numbers[mode], 0, context, e.luma, e.luma.bit / weight, e.costs[KIND_LUMA_ALL], &b);
            const float score = score_of(b, mode);
            if (score < best) {
                best = score;
                out->blocks[i] = b;
                out->modes[i] = static_cast<uint8_t>(mode);
            }
        }
        out->score += best;
        if (out->score >= most) return false;

        const rounded_t &b = out->blocks[i];
        store_4x4(at, p.stride, guesses[out->modes[i]]);
        int16_t numbers_back[16] = {};
        const int content = dequantize(b.levels, b.end, 0, e.luma, numbers_back);
        add_luma(at, p.stride, numbers_back, content);
        above[i % 4] = left[i / 4] = b.end > 0;
        mode_above[i % 4] = mode_left[i / 4] = out->modes[i];
    }
    return true;
}

/**
 * @brief both colors with one guess
 */
struct colors_t {
    float score = std::numeric_limits<float>::max();
    uint8_t mode = 0;
    rounded_t blocks[8];
    rest_t below = {}, right = {};
};

/**
 * @brief tries all guesses for the colors
 *
 * a small error of the average is cheap for one block, but the ones next to it guess from its pixels and get the same error, until a big
 * area has another color. so what a block is off is added to what the next ones should be, as far as it could be seen there
 * @param plain the best one when nothing gets added
 */
void find_colors(encoder_t &e, const place_t &p, colors_t *best, plain_t *plain) {
    const rest_t &rest_above = e.rests_above[static_cast<size_t>(p.column)];
    colors_t both[2], *now = &both[0], *before = &both[1];
    for (int mode = 0; mode < 4; ++mode) {
        now->mode = static_cast<uint8_t>(mode);
        now->score = static_cast<float>(MODE_COSTS.chroma[mode]) * e.bit;
        now->below = rest_above;
        now->right = e.rest_left;
        plain_t nothing{now->score, now->mode, rest_above, e.rest_left};
        for (int color = 0; color < 2; ++color) {
            guess_block<8>(p.chroma[color], p.chroma_stride, mode, p.column == 0, p.row == 0);
            // the upper two blocks and the lower two side by side
            const auto rows_of = [&](const uint8_t *from, const int y) __attribute__((always_inline)) {
                return _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(from + y * p.chroma_stride)),
                                                               _mm_loadl_epi64(reinterpret_cast<const __m128i *>(from + (4 + y) * p.chroma_stride))));
            };
            __m256i v[4];
            for (int y = 0; y < 4; ++y) v[y] = _mm256_sub_epi16(rows_of(p.chroma_source[color], y), rows_of(p.chroma[color], y));
            if (p.weights->mixed) {
                rows_to_blocks(v);
                smooth_hidden<4>(v, p.weights->chroma_pixels, p.weights->chroma_sums);
                blocks_to_rows(v);
            }
            forward(v);
            uint8_t above[2], left[2];
            std::memcpy(above, p.above->chroma[color], 2);
            std::memcpy(left, p.left->chroma[color], 2);
            for (int k = 0; k < 4; ++k) {
                const float average = static_cast<int16_t>(_mm256_extract_epi16(v[k], 0));
                const float seen = p.weights->seen[k], weight = COLOR_WEIGHT * p.weights->chroma[k];
                const auto wanted = [&](const rest_t &below, const rest_t &right) {
                    const float a = below.chroma[color][k % 2] * std::min(below.seen[color][k % 2] / seen, 1.0f), b = right.chroma[color][k / 2] * std::min(right.seen[color][k / 2] / seen, 1.0f);
                    return std::round(average + PASSED_ON * 0.5f * (a + b));
                };
                const float rest = wanted(nothing.below, nothing.right);
                nothing.below.chroma[color][k % 2] = nothing.right.chroma[color][k / 2] = rest;
                nothing.below.seen[color][k % 2] = nothing.right.seen[color][k / 2] = seen;
                nothing.score += (static_cast<float>(sum_of(_mm256_madd_epi16(v[k], v[k]))) + rest * rest - average * average) / 4.0f * weight;

                const float first = wanted(now->below, now->right);
                rounded_t &b = now->blocks[4 * color + k];
                round_block(p, _mm256_insert_epi16(v[k], static_cast<int16_t>(first), 0), 0, above[k % 2] + left[k / 2], e.chroma, p.weights->chroma[k], e.costs[KIND_CHROMA], &b);
                now->below.chroma[color][k % 2] = now->right.chroma[color][k / 2] = first - static_cast<float>(b.levels[0] * e.chroma.step[0]);
                now->below.seen[color][k % 2] = now->right.seen[color][k / 2] = seen;
                now->score += b.error / 4.0f * weight + static_cast<float>(b.rate) * e.bit;
                above[k % 2] = left[k / 2] = b.end > 0;
            }
        }
        if (nothing.score < plain->score) *plain = nothing;
        if (now->score < before->score) std::swap(now, before);
    }
    *best = *before;
}

/**
 * @brief a macroblock with only guesses
 */
void take_plain(encoder_t &e, const place_t &p, const plain_t &luma, const plain_t &colors, coded_t *m) {
    guess_block<16>(p.luma, p.stride, luma.mode, p.column == 0, p.row == 0);
    for (int color = 0; color < 2; ++color) guess_block<8>(p.chroma[color], p.chroma_stride, colors.mode, p.column == 0, p.row == 0);
    m->small = false;
    m->empty = true;
    m->luma[0] = luma.mode;
    m->chroma = colors.mode;
    std::memset(m->ends, 0, sizeof(m->ends));
    std::memset(p.modes_above, luma.mode, 4);
    std::memset(e.modes_left, luma.mode, 4);
    *p.above = *p.left = {};
    e.rests_above[static_cast<size_t>(p.column)] = colors.below;
    e.rest_left = colors.right;
}

void encode_macroblock(encoder_t &e, const int column, const int row, const bool careful) {
    coded_t &m = e.blocks[static_cast<size_t>(row * e.columns + column)];
    const place_t p = place_of(e, column, row, careful);
    if (!m.visible) {
        plain_t cheapest;
        cheapest.mode = MODE_DC;
        take_plain(e, p, cheapest, cheapest, &m);
        return;
    }
    whole_t whole;
    small_t small;
    colors_t colors;
    plain_t plain_luma, plain_colors;
    find_colors(e, p, &colors, &plain_colors);
    find_whole(e, p, &whole, &plain_luma);
    m.small = e.small_guesses && find_small(e, p, whole.score, &small);
    const float score = (m.small ? small.score : whole.score) + colors.score + static_cast<float>(e.empty_costs[0]) * e.bit;
    if (plain_luma.score + plain_colors.score + static_cast<float>(e.empty_costs[1]) * e.bit < score) {
        take_plain(e, p, plain_luma, plain_colors, &m);
        return;
    }

    const auto take = [&m](const int i, const rounded_t &b, const int first) {
        std::memcpy(m.levels[i], b.levels, sizeof(b.levels));
        m.ends[i] = static_cast<int8_t>(std::max(b.end, first));
        return b.end > first;
    };
    bool some = false;
    if (m.small) {
        std::memcpy(m.luma, small.modes, 16);
        for (int i = 0; i < 4; ++i) {
            p.modes_above[i] = m.luma[12 + i];
            e.modes_left[i] = m.luma[4 * i + 3];
        }
        for (int k = 0; k < 16; ++k) some |= take(k, small.blocks[k], 0);
        m.ends[24] = 0;
    } else {
        m.luma[0] = whole.mode;
        std::memset(p.modes_above, whole.mode, 4);
        std::memset(e.modes_left, whole.mode, 4);
        guess_block<16>(p.luma, p.stride, whole.mode, column == 0, row == 0);
        int16_t averages[16] = {}, numbers[16][16] = {};
        some |= take(24, whole.averages, 0);
        dequantize(whole.averages.levels, whole.averages.end, 0, e.averages, averages);
        spread_averages(averages, whole.averages.end, numbers);
        for (int k = 0; k < 16; ++k) {
            some |= take(k, whole.blocks[k], 1);
            const int content = dequantize(whole.blocks[k].levels, whole.blocks[k].end, 1, e.luma, numbers[k]);
            add_luma(p.luma + 4 * ((k / 4) * p.stride + k % 4), p.stride, numbers[k], content);
        }
    }
    m.chroma = colors.mode;
    for (int color = 0; color < 2; ++color) {
        guess_block<8>(p.chroma[color], p.chroma_stride, colors.mode, column == 0, row == 0);
        int16_t numbers[4][16] = {};
        uint8_t content[4];
        for (int k = 0; k < 4; ++k) {
            const rounded_t &b = colors.blocks[4 * color + k];
            some |= take(16 + 4 * color + k, b, 0);
            content[k] = static_cast<uint8_t>(dequantize(b.levels, b.end, 0, e.chroma, numbers[k]));
        }
        add_chroma(p.chroma[color], p.chroma_stride, numbers, content);
    }
    e.rests_above[static_cast<size_t>(column)] = colors.below;
    e.rest_left = colors.right;

    // what comes next to it wants to know which blocks have numbers
    m.empty = !some;
    const uint8_t averages[2] = {p.above->averages, p.left->averages};
    for (int k = 0; k < 16; ++k) p.above->luma[k % 4] = p.left->luma[k / 4] = m.ends[k] > !m.small;
    for (int k = 0; k < 8; ++k) p.above->chroma[k / 4][k % 2] = p.left->chroma[k / 4][k / 2 % 2] = m.ends[16 + k] > 0;
    // there are no averages with small guesses, then the ones before count
    p.above->averages = m.small ? averages[0] : m.ends[24] > 0;
    p.left->averages = m.small ? averages[1] : m.ends[24] > 0;
}

void encode_all(encoder_t &e, const bool careful) {
    for (int kind = 0; kind < KINDS; ++kind) make_costs(e.odds[kind], &e.costs[kind]);
    const auto columns = static_cast<size_t>(e.columns);
    e.modes_above.assign(4 * columns, SMALL_DC);
    e.some_above.assign(columns, {});
    e.rests_above.assign(columns, {});
    for (int row = 0; row < e.rows; ++row) {
        std::memset(e.modes_left, SMALL_DC, sizeof(e.modes_left));
        e.some_left = {};
        e.rest_left = {};
        if (row > 0) {
            // there is nothing to the right of the last macroblock above
            uint8_t *end = e.picture.luma.first + (16 * row - 1) * e.picture.luma.stride + 16 * e.columns;
            std::memset(end, end[-1], 4);
        }
        for (int column = 0; column < e.columns; ++column) encode_macroblock(e, column, row, careful);
    }
}

// ---- smoothing ----

/**
 * @brief the squared error of a macroblock
 */
template <int SIZE>
int error_between(const uint8_t *a, const uint8_t *b, const ptrdiff_t stride) {
    __m256i sum = _mm256_setzero_si256();
    for (int y = 0; y < SIZE; ++y) {
        const auto load = [&](const uint8_t *from) __attribute__((always_inline)) {
            const auto *at = reinterpret_cast<const __m128i *>(from + y * stride);
            return _mm256_cvtepu8_epi16(SIZE == 16 ? _mm_loadu_si128(at) : _mm_loadl_epi64(at));
        };
        const __m256i d = _mm256_sub_epi16(load(a), load(b));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(d, d));
    }
    return sum_of(sum);
}

/**
 * @brief the squared error of blocks of 4 x 4 pixels, SIZE / 4 next to each other, as much as it can be seen
 * @param pixels how much stays of the pixels, see weights_t
 */
template <int SIZE>
float seen_error_between(const uint8_t *a, const uint8_t *b, const ptrdiff_t stride, const int16_t (*pixels)[16]) {
    const __m256 one = _mm256_set1_ps(1.0f / 32767.0f), half_hidden = _mm256_set1_ps(HALF_HIDDEN), most = _mm256_set1_ps(1.0f + HALF_HIDDEN);
    __m256 sum = _mm256_setzero_ps();
    for (int i = 0; i < SIZE * SIZE / 16; ++i) {
        const ptrdiff_t at = 4 * (i / (SIZE / 4) * stride + i % (SIZE / 4));
        const __m256i d = _mm256_sub_epi16(_mm256_cvtepu8_epi16(load_4x4(a + at, stride)), _mm256_cvtepu8_epi16(load_4x4(b + at, stride))), stays = _mm256_load_si256(reinterpret_cast<const __m256i *>(pixels[i]));
        const auto half = [&](const __m128i d_8, const __m128i stays_8) __attribute__((always_inline)) {
            const __m256 difference = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(d_8)), s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(stays_8)), one);
            const __m256 weight = _mm256_div_ps(_mm256_mul_ps(s, half_hidden), _mm256_sub_ps(most, s)); // back from what make_weights() did
            return _mm256_mul_ps(_mm256_mul_ps(difference, difference), weight);
        };
        sum = _mm256_add_ps(sum, _mm256_add_ps(half(_mm256_castsi256_si128(d), _mm256_castsi256_si128(stays)), half(_mm256_extracti128_si256(d, 1), _mm256_extracti128_si256(stays, 1))));
    }
    alignas(32) float eight[8];
    _mm256_store_ps(eight, sum);
    return std::accumulate(eight, eight + 8, 0.0f);
}

/**
 * @brief how much the edges between blocks should get smoothed to have the least error
 */
int find_filter(const encoder_t &e) {
    planes_t smooth;
    smooth.create(e.columns, e.rows);
    const auto copy = [&](const plane_t &from, const plane_t &to, const int height) { std::memcpy(to.first, from.first, static_cast<size_t>(from.stride) * static_cast<size_t>(height) - 2 * BORDER); };
    const auto error_with = [&](const int level) {
        copy(e.picture.luma, smooth.luma, 16 * e.rows);
        for (int color = 0; color < 2; ++color) copy(e.picture.chroma[color], smooth.chroma[color], 8 * e.rows);
        const filter_t filter = filter_of(level, 0);
        for (int row = 0; row < e.rows; ++row) {
            for (int column = 0; column < e.columns; ++column) {
                const coded_t &m = e.blocks[static_cast<size_t>(row * e.columns + column)];
                smooth_macroblock(smooth, filter, false, m.small || !m.empty, column, row);
            }
        }
        double error = 0.0;
        for (int row = 0; row < e.rows; ++row) {
            for (int column = 0; column < e.columns; ++column) {
                const coded_t &m = e.blocks[static_cast<size_t>(row * e.columns + column)];
                if (!m.visible) continue;
                const weights_t &w = e.weights[m.weights];
                const auto of = [&](const plane_t &a, const plane_t &b, const int16_t (*pixels)[16], auto size) {
                    const ptrdiff_t at = size * (row * a.stride + column);
                    if (w.mixed) return seen_error_between<size>(a.first + at, b.first + at, a.stride, pixels);
                    return w.all * static_cast<float>(error_between<size>(a.first + at, b.first + at, a.stride));
                };
                error += of(smooth.luma, e.source.luma, w.luma_pixels, std::integral_constant<int, 16>());
                for (int color = 0; color < 2; ++color) error += of(smooth.chroma[color], e.source.chroma[color], w.chroma_pixels, std::integral_constant<int, 8>());
            }
        }
        return error;
    };
    int best = 0;
    double least = error_with(0);
    for (int level = 1; level < 64 && level <= best + 12; level += 1 + level / 8) {
        const double error = error_with(level);
        if (error < least) {
            least = error;
            best = level;
        }
    }
    return best;
}

// ---- colors ----

/**
 * @brief gives the colors of invisible pixels the average of the visible ones close to them, so that the ones at an edge don't get mixed with another color
 * @param pixels 8 x 8 of them
 * @param alpha of the pixels
 */
void fill_invisible(float *pixels, const ptrdiff_t stride, const float (&alpha)[64]) {
    // sums over squares of 1, 2, 4 and 8 pixels. they are for the ones in the smallest square that has any visible ones
    float sums[64], weights[64];
    for (int i = 0; i < 64; ++i) {
        weights[i] = alpha[i];
        sums[i] = alpha[i] * pixels[i / 8 * stride + i % 8];
    }
    for (int square = 2; square <= 8; square *= 2) {
        for (int y = 0; y < 8; y += square) {
            for (int x = 0; x < 8; x += square) {
                float sum = 0.0f, weight = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int at = (y + (k / 2) * square / 2) * 8 + x + (k % 2) * square / 2;
                    sum += sums[at];
                    weight += weights[at];
                }
                if (weight <= 0.0f) continue;
                for (int k = 0; k < 4; ++k) {
                    const int from_y = y + (k / 2) * square / 2, from_x = x + (k % 2) * square / 2;
                    if (weights[from_y * 8 + from_x] > 0.0f) continue;
                    for (int i = from_y; i < from_y + square / 2; ++i) std::fill_n(pixels + i * stride + from_x, square / 2, sum / weight);
                }
                sums[y * 8 + x] = sum;
                weights[y * 8 + x] = weight;
            }
        }
    }
}

/**
 * @brief from the colors of the screen to brightness and two colors
 * @param alpha whether the pixels have any
 */
void convert(const uint32_t *pixels, const size_t stride, const int width, const int height, const bool alpha, encoder_t &e) {
    const int across = 16 * e.columns, down = 16 * e.rows;
    // two rows of pixels at once. the last pixel and the last row are repeated until there are whole macroblocks
    std::vector<uint32_t> rows(2 * static_cast<size_t>(across));
    const int half = 8 * e.columns, chroma_stride = half + 2;
    std::vector<float> chroma[2];
    for (std::vector<float> &c : chroma) c.resize(static_cast<size_t>(chroma_stride) * static_cast<size_t>(8 * e.rows + 2));
    const auto chroma_at = [&](const int color, const int x, const int y) { return chroma[color].data() + (y + 1) * chroma_stride + x + 1; };
    for (int y = 0; y < down; y += 2) {
        for (int k = 0; k < 2; ++k) {
            const uint32_t *from = pixels + static_cast<size_t>(std::min(y + k, height - 1)) * stride;
            uint32_t *row = &rows[static_cast<size_t>(k * across)];
            std::copy(from, from + width, row);
            std::fill(row + width, row + across, from[width - 1]);
            uint8_t *to = e.source.luma.first + (y + k) * e.source.luma.stride;
            for (int x = 0; x < across; x += 8) {
                // with 15 bits behind the point. black is 16 and white 235
                const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + x));
                const __m256i red_blue = _mm256_madd_epi16(_mm256_and_si256(p, _mm256_set1_epi32(0x00FF00FF)), _mm256_set1_epi32(8414 << 16 | 3208));
                const __m256i green = _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi32(p, 8), _mm256_set1_epi32(0xFF)), _mm256_set1_epi32(16520));
                const __m256i luma = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(red_blue, green), _mm256_set1_epi32((16 << 15) + (1 << 14))), 15);
                const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(luma), _mm256_extracti128_si256(luma, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i *>(to + x), _mm_packus_epi16(words, words));
            }
        }
        float *to[2] = {chroma_at(0, 0, y / 2), chroma_at(1, 0, y / 2)};
        for (int x = 0; x < half; ++x) {
            const uint32_t *four[4] = {&rows[static_cast<size_t>(2 * x)], &rows[static_cast<size_t>(2 * x + 1)], &rows[static_cast<size_t>(across + 2 * x)], &rows[static_cast<size_t>(across + 2 * x + 1)]};
            __m128i sum = _mm_setzero_si128();
            uint32_t all = 0;
            for (const uint32_t *p : four) {
                const uint32_t weight = alpha ? *p >> 24 : 1;
                sum = _mm_add_epi32(sum, _mm_mullo_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(*p))), _mm_set1_epi32(static_cast<int>(weight))));
                all += weight;
            }
            const __m128 average = _mm_div_ps(_mm_cvtepi32_ps(sum), _mm_set1_ps(static_cast<float>(std::max(all, 1u))));
            to[0][x] = _mm_cvtss_f32(_mm_dp_ps(average, _mm_setr_ps(0.439222f, -0.290993f, -0.148229f, 0.0f), 0x71));
            to[1][x] = _mm_cvtss_f32(_mm_dp_ps(average, _mm_setr_ps(-0.071427f, -0.367788f, 0.439222f, 0.0f), 0x71));
        }
    }

    float all_visible[256];
    std::fill(all_visible, all_visible + 256, 1.0f);
    e.weights.assign(1, make_weights(all_visible));
    std::array<uint32_t, 256> same{}; // the weights of macroblocks where alpha is the same everywhere
    for (int row = 0; row < e.rows; ++row) {
        for (int column = 0; column < e.columns; ++column) {
            coded_t &m = e.blocks[static_cast<size_t>(row * e.columns + column)];
            m.visible = true;
            m.weights = 0;
            if (!alpha) continue;
            float fine[256], coarse[64] = {};
            uint32_t least = 255, most = 0;
            for (int i = 0; i < 256; ++i) {
                const int x = std::min(16 * column + i % 16, width - 1), y = std::min(16 * row + i / 16, height - 1);
                const uint32_t a = pixels[static_cast<size_t>(y) * stride + static_cast<size_t>(x)] >> 24;
                least = std::min(least, a);
                most = std::max(most, a);
                fine[i] = static_cast<float>(a) / 255.0f;
                coarse[i / 32 * 8 + i % 16 / 2] += fine[i];
            }
            m.visible = most > 0;
            if (least == 255 || most == 0) continue;
            if (least == most && same[least]) {
                m.weights = same[least];
                continue;
            }
            m.weights = static_cast<uint32_t>(e.weights.size());
            e.weights.push_back(make_weights(fine));
            if (least == most) same[least] = m.weights;
            for (int color = 0; color < 2 && least == 0; ++color) fill_invisible(chroma_at(color, 8 * column, 8 * row), chroma_stride, coarse);
        }
    }

    // the decoder mixes the color of a pixel from the four closest ones, which makes them softer. so they get sharper before
    for (int color = 0; color < 2; ++color) {
        for (int y = 0; y < 8 * e.rows; ++y) {
            float *row = chroma_at(color, 0, y);
            row[-1] = row[0];
            row[half] = row[half - 1];
        }
        std::copy(chroma_at(color, -1, 0), chroma_at(color, half + 1, 0), chroma_at(color, -1, -1));
        std::copy(chroma_at(color, -1, 8 * e.rows - 1), chroma_at(color, half + 1, 8 * e.rows - 1), chroma_at(color, -1, 8 * e.rows));
        for (int y = 0; y < 8 * e.rows; ++y) {
            const float *row = chroma_at(color, 0, y);
            uint8_t *to = e.source.chroma[color].first + y * e.source.chroma[color].stride;
            for (int x = 0; x < half; x += 8) {
                const auto across_8 = [&](const float *from) __attribute__((always_inline)) {
                    return _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(from + x - 1), _mm256_loadu_ps(from + x + 1)), _mm256_mul_ps(_mm256_loadu_ps(from + x), _mm256_set1_ps(6.0f)));
                };
                const __m256 soft = _mm256_add_ps(_mm256_add_ps(across_8(row - chroma_stride), across_8(row + chroma_stride)), _mm256_mul_ps(across_8(row), _mm256_set1_ps(6.0f)));
                const __m256 sharp = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(row + x), _mm256_set1_ps(1.0f + SHARPER)), _mm256_mul_ps(soft, _mm256_set1_ps(SHARPER / 64.0f)));
                const __m256i whole = _mm256_cvtps_epi32(_mm256_add_ps(sharp, _mm256_set1_ps(128.0f)));
                const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(whole), _mm256_extracti128_si256(whole, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i *>(to + x), _mm_packus_epi16(words, words));
            }
        }
    }
}

// ---- the file ----

void write_number(bool_writer_t &w, const int level, const uint8_t *o) {
    const int n = std::abs(level);
    w.put(n > 1, o[2]);
    if (n > 1) {
        w.put(n > 4, o[3]);
        if (n <= 4) {
            w.put(n > 2, o[4]);
            if (n > 2) w.put(n > 3, o[5]);
        } else {
            w.put(n > 10, o[6]);
            if (n <= 10) {
                w.put(n > 6, o[7]);
                if (n <= 6) {
                    w.put(n == 6, 159);
                } else {
                    w.put(n >= 9, 165);
                    w.put((n - 7) & 1, 145);
                }
            } else {
                const int kind = NUMBERS.kind[n] - CLASS_11, rest = n - 3 - (8 << kind);
                w.put(kind >= 2, o[8]);
                w.put(kind & 1, o[9 + (kind >= 2)]);
                int bits = 0;
                while (BIG_NUMBER_ODDS[kind][bits]) ++bits;
                for (int i = 0; i < bits; ++i) w.put(rest >> (bits - 1 - i) & 1, BIG_NUMBER_ODDS[kind][i]);
            }
        }
    }
    w.put(level < 0, 128);
}

void write_block(bool_writer_t &w, const int16_t *levels, const int end, const int first, int context, const uint8_t (*odds)[CONTEXTS][TOKENS]) {
    int at = first;
    bool after_zero = false;
    while (at < 16) {
        const uint8_t *o = odds[BAND_OF[at]][context];
        if (!after_zero) {
            w.put(at < end, o[0]);
            if (at >= end) return;
        }
        const int level = levels[at++];
        w.put(level != 0, o[1]);
        after_zero = level == 0;
        context = std::min(std::abs(level), 2);
        if (level) write_number(w, level, o);
    }
}

void write_modes(encoder_t &e, bool_writer_t &w, const uint32_t empty_odds) {
    std::fill(e.modes_above.begin(), e.modes_above.end(), uint8_t{SMALL_DC});
    for (int row = 0; row < e.rows; ++row) {
        std::memset(e.modes_left, SMALL_DC, sizeof(e.modes_left));
        for (int column = 0; column < e.columns; ++column) {
            const coded_t &m = e.blocks[static_cast<size_t>(row * e.columns + column)];
            uint8_t *above = &e.modes_above[4 * static_cast<size_t>(column)];
            w.put(m.empty, empty_odds);
            w.put(!m.small, 145);
            if (m.small) {
                for (int i = 0; i < 16; ++i) {
                    const uint8_t *odds = SMALL_MODE_ODDS[above[i % 4]][e.modes_left[i / 4]];
                    // the way through the tree, found from its end
                    bool answers[SMALL_MODES];
                    int nodes[SMALL_MODES], count = 0;
                    for (int wanted = -m.luma[i];;) {
                        int at = 0;
                        while (SMALL_MODE_TREE[at] != wanted) ++at;
                        answers[count] = at & 1;
                        nodes[count++] = at >> 1;
                        if (at < 2) break;
                        wanted = at & ~1;
                    }
                    while (count-- > 0) w.put(answers[count], odds[nodes[count]]);
                    above[i % 4] = e.modes_left[i / 4] = m.luma[i];
                }
            } else {
                const int mode = m.luma[0];
                const bool second = mode == MODE_TRUE_MOTION || mode == MODE_HORIZONTAL;
                w.put(second, 156);
                if (second) w.put(mode == MODE_TRUE_MOTION, 128);
                else w.put(mode == MODE_VERTICAL, 163);
                std::memset(above, mode, 4);
                std::memset(e.modes_left, mode, 4);
            }
            w.put(m.chroma != MODE_DC, 142);
            if (m.chroma != MODE_DC) {
                w.put(m.chroma != MODE_VERTICAL, 114);
                if (m.chroma != MODE_VERTICAL) w.put(m.chroma == MODE_TRUE_MOTION, 183);
            }
        }
    }
}

/**
 * @brief finds out how every macroblock gets stored, and writes all but the numbers
 */
bool_writer_t encode_guesses(encoder_t &e, const int level) {
    std::memcpy(e.odds, DEFAULT_ODDS, sizeof(e.odds));
    uint32_t empty_odds = 0;
    for (const bool careful : {false, true}) {
        encode_all(e, careful);
        find_odds(e);
        const auto empty = static_cast<size_t>(std::count_if(e.blocks.begin(), e.blocks.end(), [](const coded_t &m) { return m.empty; }));
        empty_odds = static_cast<uint32_t>(std::clamp<size_t>((e.blocks.size() - empty) * 256 / e.blocks.size(), 1, 255));
        for (int yes = 0; yes < 2; ++yes) e.empty_costs[yes] = cost_of(yes, static_cast<int>(empty_odds));
    }

    bool_writer_t header;
    header.number(0, 2);    // the usual colors, and cut off where they are too big
    header.put(false, 128); // all macroblocks have the same steps
    header.put(false, 128); // not the simple filter
    header.number(static_cast<uint32_t>(find_filter(e)), 6);
    header.number(0, 3);    // smooth sharp edges too
    header.put(false, 128); // the same for all blocks
    header.number(0, 2);    // all numbers in one part
    header.number(static_cast<uint32_t>(level), 7);
    header.number(0, 5);    // nothing has other steps
    header.put(false, 128);
    for (int kind = 0; kind < KINDS; ++kind) {
        for (int band = 0; band < BANDS; ++band) {
            for (int context = 0; context < CONTEXTS; ++context) {
                for (int token = 0; token < TOKENS; ++token) {
                    const uint8_t now = e.odds[kind][band][context][token];
                    const bool update = now != DEFAULT_ODDS[kind][band][context][token];
                    header.put(update, UPDATE_ODDS.odds[kind][band][context][token]);
                    if (update) header.number(now, 8);
                }
            }
        }
    }
    header.put(true, 128); // macroblocks can be empty
    header.number(empty_odds, 8);
    write_modes(e, header, empty_odds);
    header.finish();
    return header;
}

} // namespace

void lossy_encode(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height, const bool alpha, const int level, std::vector<uint8_t> *out,
                  const size_t most_about_guesses) {
    encoder_t e;
    e.columns = static_cast<int>((width + 15) / 16);
    e.rows = static_cast<int>((height + 15) / 16);
    e.source.create(e.columns, e.rows);
    e.picture.create(e.columns, e.rows);
    e.blocks.resize(static_cast<size_t>(e.columns) * static_cast<size_t>(e.rows));
    convert(pixels, stride, static_cast<int>(width), static_cast<int>(height), alpha, e);

    const steps_t steps = steps_of(level, {});
    const float bit = BIT_WORTH * static_cast<float>(steps.luma[1] * steps.luma[1]); // in squared pixels
    e.bit = bit / BIT;
    e.luma.set(steps.luma, 4.0f * e.bit, 96, 110);
    e.averages.set(steps.luma_dc, 16.0f * e.bit, 96, 108);
    e.chroma.set(steps.chroma, 4.0f * e.bit / COLOR_WEIGHT, 110, 115);

    bool_writer_t header = encode_guesses(e, level);
    if (header.bytes.size() > most_about_guesses) {
        // too much for the format, which happens from about 20 million pixels on. guesses for whole macroblocks are at most 9 bits for each
        e.small_guesses = false;
        header = encode_guesses(e, level);
    }
    bool_writer_t numbers;
    for_each_block(e, [&](const int16_t *levels, const int end, const int first, const int kind, const int context) { write_block(numbers, levels, end, first, context, e.odds[kind]); });
    numbers.finish();

    const uint32_t tag = 1u << 4 | static_cast<uint32_t>(header.bytes.size()) << 5; // a key frame that is shown
    *out = {static_cast<uint8_t>(tag), static_cast<uint8_t>(tag >> 8), static_cast<uint8_t>(tag >> 16), 0x9D, 0x01, 0x2A,
            static_cast<uint8_t>(width), static_cast<uint8_t>(width >> 8), static_cast<uint8_t>(height), static_cast<uint8_t>(height >> 8)};
    out->insert(out->end(), header.bytes.begin(), header.bytes.end());
    out->insert(out->end(), numbers.bytes.begin(), numbers.bytes.end());
}

} // namespace openrast::webp
