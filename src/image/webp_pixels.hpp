#pragma once

/**
 * @file
 * @brief the pixels of lossy webp files: how they are guessed from the ones around them, the waves that get added, and how the edges
 *        between blocks are smoothed. the decoder and the encoder have to do exactly the same
 */

#include "webp_tables.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <memory>

namespace openrast::webp {

constexpr int BORDER = 32; // beside the pixels of a plane. guesses use one to the left and 4 to the right, and loads may go beyond

/**
 * @brief brightness or one of the two colors
 */
struct plane_t {
    std::unique_ptr<uint8_t[]> bytes;
    uint8_t *first = nullptr;
    ptrdiff_t stride = 0;

    void create(const int width, const int height) {
        stride = width + 2 * BORDER;
        bytes.reset(new uint8_t[static_cast<size_t>(stride) * static_cast<size_t>(height + 1)]);
        first = bytes.get() + stride + BORDER;
        // what the guesses find outside of the picture
        std::memset(bytes.get(), 127, static_cast<size_t>(stride));
        for (int y = 0; y < height; ++y) first[y * stride - 1] = 129;
    }
};

/**
 * @brief brightness for every pixel and colors for every 2 x 2 of them
 */
struct planes_t {
    plane_t luma, chroma[2];

    void create(const int columns, const int rows) { // of macroblocks
        luma.create(16 * columns, 16 * rows);
        for (plane_t &plane : chroma) plane.create(8 * columns, 8 * rows);
    }
};

// ---- guesses ----

/**
 * @brief 16 x 16 pixels of the brightness or 8 x 8 of a color
 * @tparam SIZE 16 or 8
 */
template <int SIZE>
void guess_block(uint8_t *to, const ptrdiff_t stride, const int mode, const bool first_column, const bool first_row) {
    const uint8_t *above = to - stride;
    const auto row = [](uint8_t *at, const __m128i pixels) {
        if (SIZE == 16) _mm_storeu_si128(reinterpret_cast<__m128i *>(at), pixels);
        else _mm_storel_epi64(reinterpret_cast<__m128i *>(at), pixels);
    };
    const __m128i top = SIZE == 16 ? _mm_loadu_si128(reinterpret_cast<const __m128i *>(above)) : _mm_loadl_epi64(reinterpret_cast<const __m128i *>(above));
    switch (mode) {
        case MODE_DC: {
            // only from pixels inside of the picture
            int sum = 0, count = 0;
            if (!first_row) {
                const __m128i sums = _mm_sad_epu8(top, _mm_setzero_si128());
                sum += _mm_cvtsi128_si32(sums) + _mm_extract_epi16(sums, 4);
                count += SIZE;
            }
            if (!first_column) {
                for (int y = 0; y < SIZE; ++y) sum += to[y * stride - 1];
                count += SIZE;
            }
            const __m128i average = _mm_set1_epi8(static_cast<char>(count == 0 ? 128 : (sum + count / 2) / count));
            for (int y = 0; y < SIZE; ++y) row(to + y * stride, average);
            break;
        }
        case MODE_VERTICAL:
            for (int y = 0; y < SIZE; ++y) row(to + y * stride, top);
            break;
        case MODE_HORIZONTAL:
            for (int y = 0; y < SIZE; ++y) row(to + y * stride, _mm_set1_epi8(static_cast<char>(to[y * stride - 1])));
            break;
        default: {
            const __m256i across = _mm256_sub_epi16(_mm256_cvtepu8_epi16(top), _mm256_set1_epi16(above[-1]));
            for (int y = 0; y < SIZE; ++y) {
                const __m256i sum = _mm256_add_epi16(across, _mm256_set1_epi16(to[y * stride - 1]));
                row(to + y * stride, _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)));
            }
        }
    }
}

// the pixels around 4 x 4 others in one row, from the lowest on the left to the last one above on the right. each of the 16 is the average
// of 3 neighbors in it, given by the one in the middle, or with TWO the average of one and the next
enum : uint8_t { L2 = 1, L, K, J, I, X, A, B, C, D, E, F, G, H, TWO = 16 };
constexpr uint8_t DIRECTIONS[SMALL_MODES - SMALL_VERTICAL][16] = {
    {A, B, C, D, A, B, C, D, A, B, C, D, A, B, C, D},                                                 // vertical
    {I, I, I, I, J, J, J, J, K, K, K, K, L, L, L, L},                                                 // horizontal
    {X, A, B, C, I, X, A, B, J, I, X, A, K, J, I, X},                                                 // right down
    {TWO + X, TWO + A, TWO + B, TWO + C, X, A, B, C, I, TWO + X, TWO + A, TWO + B, J, X, A, B},       // vertical right
    {B, C, D, E, C, D, E, F, D, E, F, G, E, F, G, H},                                                 // left down
    {TWO + A, TWO + B, TWO + C, TWO + D, B, C, D, E, TWO + B, TWO + C, TWO + D, F, C, D, E, G},       // vertical left
    {TWO + I, X, A, B, TWO + J, I, TWO + I, X, TWO + K, J, TWO + J, I, TWO + L, K, TWO + K, J},       // horizontal down
    {TWO + J, J, TWO + K, K, TWO + K, K, TWO + L, L, TWO + L, L, L2, L2, L2, L2, L2, L2}};            // horizontal up

struct direction_shuffles_t {
    alignas(16) uint8_t three[SMALL_MODES - SMALL_VERTICAL][16], two[SMALL_MODES - SMALL_VERTICAL][16];
};
constexpr direction_shuffles_t make_direction_shuffles() {
    direction_shuffles_t all{};
    for (int mode = 0; mode < SMALL_MODES - SMALL_VERTICAL; ++mode) {
        for (int i = 0; i < 16; ++i) {
            const uint8_t from = DIRECTIONS[mode][i];
            all.three[mode][i] = from < TWO ? from : 0x80;
            all.two[mode][i] = from < TWO ? 0x80 : from - TWO;
        }
    }
    return all;
}
constexpr direction_shuffles_t DIRECTION_SHUFFLES = make_direction_shuffles();

inline uint32_t load_4(const uint8_t *from) {
    uint32_t four;
    std::memcpy(&four, from, 4);
    return four;
}

/**
 * @brief 4 x 4 rows of pixels at once
 */
inline void store_4x4(uint8_t *to, const ptrdiff_t stride, const __m128i pixels) {
    const uint32_t rows[4] = {static_cast<uint32_t>(_mm_cvtsi128_si32(pixels)), static_cast<uint32_t>(_mm_extract_epi32(pixels, 1)),
                              static_cast<uint32_t>(_mm_extract_epi32(pixels, 2)), static_cast<uint32_t>(_mm_extract_epi32(pixels, 3))};
    for (int y = 0; y < 4; ++y) std::memcpy(to + y * stride, &rows[y], 4);
}

inline __m128i load_4x4(const uint8_t *from, const ptrdiff_t stride) {
    return _mm_setr_epi32(static_cast<int>(load_4(from)), static_cast<int>(load_4(from + stride)), static_cast<int>(load_4(from + 2 * stride)),
                          static_cast<int>(load_4(from + 3 * stride)));
}

/**
 * @brief 4 x 4 pixels, by rows
 * @param to where they belong
 * @param right_above the 4 pixels that come after the 4 above
 */
__attribute__((always_inline)) inline __m128i guess_small(const uint8_t *to, const ptrdiff_t stride, const int mode, const uint32_t right_above) {
    const uint8_t *above = to - stride;
    const uint32_t top = load_4(above);
    const uint32_t left = static_cast<uint32_t>(to[3 * stride - 1]) | static_cast<uint32_t>(to[2 * stride - 1]) << 8 |
                          static_cast<uint32_t>(to[stride - 1]) << 16 | static_cast<uint32_t>(to[-1]) << 24; // from below
    if (mode == SMALL_DC) {
        const __m128i sum = _mm_sad_epu8(_mm_unpacklo_epi32(_mm_cvtsi32_si128(static_cast<int>(top)), _mm_cvtsi32_si128(static_cast<int>(left))), _mm_setzero_si128());
        return _mm_set1_epi8(static_cast<char>((_mm_cvtsi128_si32(sum) + 4) >> 3));
    }
    if (mode == SMALL_TRUE_MOTION) {
        const __m256i across = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_set1_epi32(static_cast<int>(top))), _mm256_set1_epi16(above[-1]));
        const __m128i rows = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(left)), _mm_setr_epi8(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0));
        const __m256i sum = _mm256_add_epi16(across, _mm256_cvtepu8_epi16(rows));
        return _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    }
    const uint64_t lowest = left & 0xFF;
    const uint64_t first = lowest | lowest << 8 | uint64_t{left} << 16 | static_cast<uint64_t>(above[-1]) << 48 | uint64_t{top} << 56;
    const uint64_t second = uint64_t{top} >> 8 | uint64_t{right_above} << 24 | uint64_t{right_above >> 24} << 56;
    const __m128i around = _mm_set_epi64x(static_cast<long long>(second), static_cast<long long>(first));
    const __m128i before = _mm_slli_si128(around, 1), after = _mm_srli_si128(around, 1);
    // rounded down, so that the second average rounds like one of all three
    const __m128i outer = _mm_sub_epi8(_mm_avg_epu8(before, after), _mm_and_si128(_mm_xor_si128(before, after), _mm_set1_epi8(1)));
    const __m128i three = _mm_avg_epu8(outer, around), two = _mm_avg_epu8(around, after);
    const auto shuffle = [mode](const __m128i pixels, const uint8_t (*with)[16]) {
        return _mm_shuffle_epi8(pixels, _mm_load_si128(reinterpret_cast<const __m128i *>(with[mode - SMALL_VERTICAL])));
    };
    return _mm_or_si128(shuffle(three, DIRECTION_SHUFFLES.three), shuffle(two, DIRECTION_SHUFFLES.two));
}

// ---- cosines ----

constexpr int COS = 20091, SIN = 35468; // sqrt(2) * cos(pi / 8) - 1 and sqrt(2) * sin(pi / 8), in 65536ths

/**
 * @brief adds a block of only one number, the average
 */
inline void add_average(uint8_t *to, const ptrdiff_t stride, const int average) {
    const __m256i sum = _mm256_add_epi16(_mm256_cvtepu8_epi16(load_4x4(to, stride)), _mm256_set1_epi16(static_cast<int16_t>((average + 4) >> 3)));
    store_4x4(to, stride, _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)));
}

/**
 * @brief adds a block of up to three numbers: the average and the slowest waves in both directions
 */
inline void add_slow(uint8_t *to, const ptrdiff_t stride, const int16_t *in) {
    const auto with_cos = [](const int v) { return (v * COS >> 16) + v; };
    const auto with_sin = [](const int v) { return v * SIN >> 16; };
    const int average = in[0] + 4, x_far = with_cos(in[1]), x_near = with_sin(in[1]), y_far = with_cos(in[4]), y_near = with_sin(in[4]);
    const __m128i across = _mm_setr_epi32(x_far, x_near, -x_near, -x_far);
    const int down[4] = {average + y_far, average + y_near, average - y_near, average - y_far};
    for (int y = 0; y < 4; ++y) {
        uint8_t *row = to + y * stride;
        const __m128i more = _mm_srai_epi32(_mm_add_epi32(across, _mm_set1_epi32(down[y])), 3);
        const __m128i sum = _mm_packs_epi32(_mm_add_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(load_4(row)))), more), more);
        const int pixels = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum));
        std::memcpy(row, &pixels, 4);
    }
}

/**
 * @brief one direction of two blocks side by side, or of one
 */
__attribute__((always_inline)) inline void waves(__m128i (&v)[4]) {
    // SIN doesn't fit into 16 bits, SIN - 65536 does, and that plus one times the number is the same
    const __m128i c = _mm_set1_epi16(COS), s = _mm_set1_epi16(static_cast<int16_t>(SIN - 65536));
    const __m128i even_sum = _mm_add_epi16(v[0], v[2]), even_difference = _mm_sub_epi16(v[0], v[2]);
    const __m128i sin_1 = _mm_add_epi16(_mm_mulhi_epi16(v[1], s), v[1]), sin_3 = _mm_add_epi16(_mm_mulhi_epi16(v[3], s), v[3]);
    const __m128i cos_1 = _mm_add_epi16(_mm_mulhi_epi16(v[1], c), v[1]), cos_3 = _mm_add_epi16(_mm_mulhi_epi16(v[3], c), v[3]);
    const __m128i odd_difference = _mm_sub_epi16(sin_1, cos_3), odd_sum = _mm_add_epi16(cos_1, sin_3);
    v[0] = _mm_add_epi16(even_sum, odd_sum);
    v[1] = _mm_add_epi16(even_difference, odd_difference);
    v[2] = _mm_sub_epi16(even_difference, odd_difference);
    v[3] = _mm_sub_epi16(even_sum, odd_sum);
}

/**
 * @brief turns two 4 x 4 blocks side by side around
 */
__attribute__((always_inline)) inline void transpose(__m128i (&v)[4]) {
    const __m128i a = _mm_unpacklo_epi16(v[0], v[1]), b = _mm_unpacklo_epi16(v[2], v[3]), c = _mm_unpackhi_epi16(v[0], v[1]), d = _mm_unpackhi_epi16(v[2], v[3]);
    const __m128i e = _mm_unpacklo_epi32(a, b), f = _mm_unpacklo_epi32(c, d), g = _mm_unpackhi_epi32(a, b), h = _mm_unpackhi_epi32(c, d);
    v[0] = _mm_unpacklo_epi64(e, f);
    v[1] = _mm_unpackhi_epi64(e, f);
    v[2] = _mm_unpacklo_epi64(g, h);
    v[3] = _mm_unpackhi_epi64(g, h);
}

/**
 * @brief adds a block or two side by side
 */
template <bool TWO_BLOCKS>
void add_blocks(uint8_t *to, const ptrdiff_t stride, const int16_t *in) {
    __m128i v[4];
    for (int i = 0; i < 4; ++i) {
        v[i] = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(in + 4 * i));
        if (TWO_BLOCKS) v[i] = _mm_unpacklo_epi64(v[i], _mm_loadl_epi64(reinterpret_cast<const __m128i *>(in + 16 + 4 * i)));
    }
    waves(v);
    transpose(v);
    v[0] = _mm_add_epi16(v[0], _mm_set1_epi16(4));
    waves(v);
    for (__m128i &row : v) row = _mm_srai_epi16(row, 3);
    transpose(v);
    for (int y = 0; y < 4; ++y) {
        uint8_t *row = to + y * stride;
        const __m128i before = TWO_BLOCKS ? _mm_loadl_epi64(reinterpret_cast<const __m128i *>(row)) : _mm_cvtsi32_si128(static_cast<int>(load_4(row)));
        const __m128i pixels = _mm_packus_epi16(_mm_add_epi16(_mm_cvtepu8_epi16(before), v[y]), _mm_setzero_si128());
        if (TWO_BLOCKS) {
            _mm_storel_epi64(reinterpret_cast<__m128i *>(row), pixels);
        } else {
            const int four = _mm_cvtsi128_si32(pixels);
            std::memcpy(row, &four, 4);
        }
    }
}

/**
 * @brief from the block with the averages of 16 others back to the first number of each
 * @param end where its numbers end
 */
inline void spread_averages(const int16_t *in, const int end, int16_t (*out)[16]) {
    if (end <= 1) {
        for (int i = 0; i < 16; ++i) out[i][0] = static_cast<int16_t>((in[0] + 3) >> 3);
        return;
    }
    int half[16];
    for (int i = 0; i < 4; ++i) {
        const int a = in[i] + in[12 + i], b = in[4 + i] + in[8 + i], c = in[4 + i] - in[8 + i], d = in[i] - in[12 + i];
        half[i] = a + b;
        half[4 + i] = d + c;
        half[8 + i] = a - b;
        half[12 + i] = d - c;
    }
    for (int i = 0; i < 4; ++i) {
        const int *h = half + 4 * i;
        const int a = h[0] + 3 + h[3], b = h[1] + h[2], c = h[1] - h[2], d = h[0] + 3 - h[3];
        out[4 * i][0] = static_cast<int16_t>((a + b) >> 3);
        out[4 * i + 1][0] = static_cast<int16_t>((d + c) >> 3);
        out[4 * i + 2][0] = static_cast<int16_t>((a - b) >> 3);
        out[4 * i + 3][0] = static_cast<int16_t>((d - c) >> 3);
    }
}

/**
 * @brief what is in a block: 0 nothing, 1 only the average, 2 nothing after the third number, 3 more
 * @param end where its numbers end
 * @param average the first one
 */
constexpr uint8_t content_of(const int end, const int average) { return static_cast<uint8_t>(end > 3 ? 3 : end > 1 ? 2 : average != 0); }

/**
 * @brief adds a block to 4 x 4 pixels of the brightness
 */
inline void add_luma(uint8_t *to, const ptrdiff_t stride, const int16_t *in, const int content) {
    if (content == 3) add_blocks<false>(to, stride, in);
    else if (content == 2) add_slow(to, stride, in);
    else if (content == 1) add_average(to, stride, in[0]);
}

/**
 * @brief adds the 4 blocks of a color
 */
inline void add_chroma(uint8_t *to, const ptrdiff_t stride, const int16_t (*in)[16], const uint8_t *content) {
    if (std::max({content[0], content[1], content[2], content[3]}) >= 2) {
        add_blocks<true>(to, stride, in[0]);
        add_blocks<true>(to + 4 * stride, stride, in[2]);
        return;
    }
    for (int i = 0; i < 4; ++i) {
        if (content[i]) add_average(to + 4 * ((i / 2) * stride + i % 2), stride, in[i][0]);
    }
}

// ---- smoothing the edges between blocks ----

/**
 * @brief how much the edges between blocks get smoothed
 */
struct filter_t {
    int edge;     // how different the two pixels at an edge may be, for the ones inside of a macroblock. 0: nothing gets smoothed
    int interior; // the same for the pixels next to those
    int variance; // more than this and only the two pixels at the edge change
};

/**
 * @param level 0 to 63, how much gets smoothed
 * @param sharpness 0 to 7, the higher the less changes beside the edges
 */
inline filter_t filter_of(const int level, const int sharpness) {
    int interior = level;
    if (sharpness > 0) interior = std::min(interior >> (sharpness > 4 ? 2 : 1), 9 - sharpness);
    interior = std::max(interior, 1);
    return {level == 0 ? 0 : 2 * level + interior, interior, level >= 40 ? 2 : level >= 15 ? 1 : 0};
}

/**
 * @brief the 4 pixels before an edge and the 4 after it, 16 times
 */
struct edge_t {
    __m256i before[4], after[4]; // from the edge outwards, 16 bits each
};

inline __m256i limited(const __m256i v, const int from, const int to) {
    return _mm256_min_epi16(_mm256_max_epi16(v, _mm256_set1_epi16(static_cast<int16_t>(from))), _mm256_set1_epi16(static_cast<int16_t>(to)));
}
inline __m256i difference(const __m256i a, const __m256i b) { return _mm256_abs_epi16(_mm256_sub_epi16(a, b)); }
inline __m256i as_pixels(const __m256i v) { return limited(v, 0, 255); }

/**
 * @brief where the difference at the edge is small enough to come from the compression and not from the picture. all ones there
 */
__attribute__((always_inline)) inline __m256i is_soft(const edge_t &e, const int limit) {
    const __m256i sum = _mm256_add_epi16(_mm256_slli_epi16(difference(e.before[0], e.after[0]), 2), difference(e.before[1], e.after[1]));
    return _mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<int16_t>(2 * limit + 2)), sum);
}

/**
 * @brief changes the two pixels at the edge
 */
__attribute__((always_inline)) inline void smooth_simple(edge_t &e, const int limit) {
    const __m256i across = limited(_mm256_sub_epi16(e.before[1], e.after[1]), -128, 127), step = _mm256_sub_epi16(e.after[0], e.before[0]);
    const __m256i a = _mm256_and_si256(is_soft(e, limit), limited(_mm256_add_epi16(across, _mm256_add_epi16(step, _mm256_add_epi16(step, step))), -128, 127));
    const __m256i up = _mm256_min_epi16(_mm256_srai_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(4)), 3), _mm256_set1_epi16(15));
    const __m256i down = _mm256_min_epi16(_mm256_srai_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(3)), 3), _mm256_set1_epi16(15));
    e.before[0] = as_pixels(_mm256_add_epi16(e.before[0], down));
    e.after[0] = as_pixels(_mm256_sub_epi16(e.after[0], up));
}

/**
 * @brief changes up to 3 pixels on each side of an edge between macroblocks, or up to 2 inside of one
 */
template <bool INSIDE>
__attribute__((always_inline)) inline void smooth(edge_t &e, const filter_t &filter, const int limit) {
    const auto &p = e.before, &q = e.after;
    const __m256i p_step = difference(p[1], p[0]), q_step = difference(q[1], q[0]);
    __m256i most = _mm256_max_epi16(p_step, q_step);
    const __m256i varied = _mm256_cmpgt_epi16(most, _mm256_set1_epi16(static_cast<int16_t>(filter.variance)));
    most = _mm256_max_epi16(most, _mm256_max_epi16(difference(p[3], p[2]), difference(p[2], p[1])));
    most = _mm256_max_epi16(most, _mm256_max_epi16(difference(q[3], q[2]), difference(q[2], q[1])));
    const __m256i soft = _mm256_andnot_si256(_mm256_cmpgt_epi16(most, _mm256_set1_epi16(static_cast<int16_t>(filter.interior))), is_soft(e, limit));
    if (_mm256_testz_si256(soft, soft)) return;

    const __m256i step = _mm256_sub_epi16(q[0], p[0]);
    __m256i across = limited(_mm256_sub_epi16(p[1], q[1]), -128, 127);
    if (INSIDE) across = _mm256_and_si256(across, varied);
    const __m256i a = _mm256_and_si256(soft, limited(_mm256_add_epi16(across, _mm256_add_epi16(step, _mm256_add_epi16(step, step))), -128, 127));
    const __m256i up = _mm256_min_epi16(_mm256_srai_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(4)), 3), _mm256_set1_epi16(15));
    const __m256i down = _mm256_min_epi16(_mm256_srai_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(3)), 3), _mm256_set1_epi16(15));
    if (INSIDE) {
        const __m256i half = _mm256_andnot_si256(varied, _mm256_and_si256(soft, _mm256_srai_epi16(_mm256_add_epi16(up, _mm256_set1_epi16(1)), 1)));
        e.before[1] = as_pixels(_mm256_add_epi16(p[1], half));
        e.after[1] = as_pixels(_mm256_sub_epi16(q[1], half));
        e.before[0] = as_pixels(_mm256_add_epi16(p[0], down));
        e.after[0] = as_pixels(_mm256_sub_epi16(q[0], up));
        return;
    }
    // less and less with the distance: 27, 18 and 9 of 128
    const __m256i nine = _mm256_add_epi16(_mm256_slli_epi16(a, 3), a), round = _mm256_set1_epi16(63);
    const __m256i third = _mm256_andnot_si256(varied, _mm256_srai_epi16(_mm256_add_epi16(nine, round), 7));
    const __m256i second = _mm256_andnot_si256(varied, _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(nine, nine), round), 7));
    const __m256i first = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(nine, nine), nine), round), 7);
    e.before[2] = as_pixels(_mm256_add_epi16(p[2], third));
    e.after[2] = as_pixels(_mm256_sub_epi16(q[2], third));
    e.before[1] = as_pixels(_mm256_add_epi16(p[1], second));
    e.after[1] = as_pixels(_mm256_sub_epi16(q[1], second));
    e.before[0] = as_pixels(_mm256_add_epi16(p[0], _mm256_blendv_epi8(first, down, varied)));
    e.after[0] = as_pixels(_mm256_sub_epi16(q[0], _mm256_blendv_epi8(first, up, varied)));
}

/**
 * @brief the 16 pixels along an edge: of the brightness, or 8 of each color
 */
struct places_t {
    uint8_t *first, *second; // where the first 8 begin and the others
    ptrdiff_t stride;
};

inline __m128i pack(const __m256i v) { return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); }
inline void store_high(uint8_t *to, const __m128i v) { _mm_storeh_pi(reinterpret_cast<__m64 *>(to), _mm_castsi128_ps(v)); }

/**
 * @brief smooths an edge between pixels above and below it
 */
template <typename smooth_t>
__attribute__((always_inline)) inline void smooth_row(const places_t &at, const int pixels, const smooth_t &smooth_edge) {
    const auto load = [&](const ptrdiff_t y) __attribute__((always_inline)) {
        return _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(at.first + y * at.stride)),
                                                       _mm_loadl_epi64(reinterpret_cast<const __m128i *>(at.second + y * at.stride))));
    };
    const auto store = [&](const ptrdiff_t y, const __m256i v) __attribute__((always_inline)) {
        const __m128i bytes = pack(v);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(at.first + y * at.stride), bytes);
        store_high(at.second + y * at.stride, bytes);
    };
    edge_t e;
    for (int i = 0; i < 4; ++i) {
        e.before[i] = load(-1 - i);
        e.after[i] = load(i);
    }
    smooth_edge(e);
    for (int i = 0; i < pixels; ++i) {
        store(-1 - i, e.before[i]);
        store(i, e.after[i]);
    }
}

/**
 * @brief turns 16 rows of 8 bytes into 8 rows of 16 or back
 */
__attribute__((always_inline)) inline void transpose_16x8(__m128i (&v)[8]) {
    // v holds pairs of rows, the first with the ninth and so on
    const __m128i a0 = _mm_unpacklo_epi8(v[0], v[1]), a1 = _mm_unpacklo_epi8(v[2], v[3]), a2 = _mm_unpacklo_epi8(v[4], v[5]), a3 = _mm_unpacklo_epi8(v[6], v[7]);
    const __m128i b0 = _mm_unpackhi_epi8(v[0], v[1]), b1 = _mm_unpackhi_epi8(v[2], v[3]), b2 = _mm_unpackhi_epi8(v[4], v[5]), b3 = _mm_unpackhi_epi8(v[6], v[7]);
    const __m128i c0 = _mm_unpacklo_epi16(a0, a1), c1 = _mm_unpackhi_epi16(a0, a1), c2 = _mm_unpacklo_epi16(a2, a3), c3 = _mm_unpackhi_epi16(a2, a3);
    const __m128i d0 = _mm_unpacklo_epi16(b0, b1), d1 = _mm_unpackhi_epi16(b0, b1), d2 = _mm_unpacklo_epi16(b2, b3), d3 = _mm_unpackhi_epi16(b2, b3);
    const __m128i e0 = _mm_unpacklo_epi32(c0, c2), e1 = _mm_unpackhi_epi32(c0, c2), e2 = _mm_unpacklo_epi32(c1, c3), e3 = _mm_unpackhi_epi32(c1, c3);
    const __m128i f0 = _mm_unpacklo_epi32(d0, d2), f1 = _mm_unpackhi_epi32(d0, d2), f2 = _mm_unpacklo_epi32(d1, d3), f3 = _mm_unpackhi_epi32(d1, d3);
    v[0] = _mm_unpacklo_epi64(e0, f0);
    v[1] = _mm_unpackhi_epi64(e0, f0);
    v[2] = _mm_unpacklo_epi64(e1, f1);
    v[3] = _mm_unpackhi_epi64(e1, f1);
    v[4] = _mm_unpacklo_epi64(e2, f2);
    v[5] = _mm_unpackhi_epi64(e2, f2);
    v[6] = _mm_unpacklo_epi64(e3, f3);
    v[7] = _mm_unpackhi_epi64(e3, f3);
}

/**
 * @brief smooths an edge between pixels to the left and to the right of it
 */
template <typename smooth_t>
__attribute__((always_inline)) inline void smooth_column(const places_t &at, const smooth_t &smooth_edge) {
    __m128i v[8];
    for (int y = 0; y < 8; ++y) {
        v[y] = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(at.first + y * at.stride - 4)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i *>(at.second + y * at.stride - 4)));
    }
    transpose_16x8(v);
    edge_t e;
    for (int i = 0; i < 4; ++i) {
        e.before[i] = _mm256_cvtepu8_epi16(v[3 - i]);
        e.after[i] = _mm256_cvtepu8_epi16(v[4 + i]);
    }
    smooth_edge(e);
    for (int i = 0; i < 4; ++i) {
        v[3 - i] = pack(e.before[i]);
        v[4 + i] = pack(e.after[i]);
    }
    // back again. the first 8 bytes of each go to one place and the others to the other
    const __m128i a0 = _mm_unpacklo_epi8(v[0], v[1]), a1 = _mm_unpacklo_epi8(v[2], v[3]), a2 = _mm_unpacklo_epi8(v[4], v[5]), a3 = _mm_unpacklo_epi8(v[6], v[7]);
    const __m128i b0 = _mm_unpackhi_epi8(v[0], v[1]), b1 = _mm_unpackhi_epi8(v[2], v[3]), b2 = _mm_unpackhi_epi8(v[4], v[5]), b3 = _mm_unpackhi_epi8(v[6], v[7]);
    const auto store = [&](uint8_t *to, const __m128i p, const __m128i q, const __m128i r, const __m128i s) __attribute__((always_inline)) {
        const __m128i half[4] = {_mm_unpacklo_epi16(p, q), _mm_unpackhi_epi16(p, q), _mm_unpacklo_epi16(r, s), _mm_unpackhi_epi16(r, s)};
        for (int i = 0; i < 2; ++i) {
            const __m128i low = _mm_unpacklo_epi32(half[i], half[i + 2]), high = _mm_unpackhi_epi32(half[i], half[i + 2]);
            _mm_storel_epi64(reinterpret_cast<__m128i *>(to + 4 * i * at.stride - 4), low);
            store_high(to + (4 * i + 1) * at.stride - 4, low);
            _mm_storel_epi64(reinterpret_cast<__m128i *>(to + (4 * i + 2) * at.stride - 4), high);
            store_high(to + (4 * i + 3) * at.stride - 4, high);
        }
    };
    store(at.first, a0, a1, a2, a3);
    store(at.second, b0, b1, b2, b3);
}

/**
 * @brief smooths the edges of a macroblock to the left and above, and those between its blocks
 * @param simple only for the brightness, in a quicker way
 * @param inside whether the ones between its blocks are smoothed as well
 */
inline void smooth_macroblock(planes_t &picture, const filter_t &filter, const bool simple, const bool inside, const int column, const int row) {
    if (filter.edge == 0) return;
    const ptrdiff_t stride = picture.luma.stride;
    uint8_t *y = picture.luma.first + 16 * (row * stride + column);
    // an edge between macroblocks may be 4 more
    const int limit = filter.edge, limit_around = filter.edge + 4;
    const auto of_columns = [&](const int x) { return places_t{y + x, y + x + 8 * stride, stride}; };
    const auto of_rows = [&](const int r) { return places_t{y + r * stride, y + r * stride + 8, stride}; };

    if (simple) {
        const auto around = [&](edge_t &e) __attribute__((always_inline)) { smooth_simple(e, limit_around); };
        const auto between = [&](edge_t &e) __attribute__((always_inline)) { smooth_simple(e, limit); };
        if (column > 0) smooth_column(of_columns(0), around);
        for (int x = 4; x < 16 && inside; x += 4) smooth_column(of_columns(x), between);
        if (row > 0) smooth_row(of_rows(0), 1, around);
        for (int r = 4; r < 16 && inside; r += 4) smooth_row(of_rows(r), 1, between);
        return;
    }
    const ptrdiff_t chroma_stride = picture.chroma[0].stride;
    uint8_t *u = picture.chroma[0].first + 8 * (row * chroma_stride + column), *v = picture.chroma[1].first + 8 * (row * chroma_stride + column);
    const auto of_colors = [&](const ptrdiff_t more) { return places_t{u + more, v + more, chroma_stride}; };
    const auto around = [&](edge_t &e) __attribute__((always_inline)) { smooth<false>(e, filter, limit_around); };
    const auto between = [&](edge_t &e) __attribute__((always_inline)) { smooth<true>(e, filter, limit); };
    if (column > 0) {
        smooth_column(of_columns(0), around);
        smooth_column(of_colors(0), around);
    }
    if (inside) {
        for (int x = 4; x < 16; x += 4) smooth_column(of_columns(x), between);
        smooth_column(of_colors(4), between);
    }
    if (row > 0) {
        smooth_row(of_rows(0), 3, around);
        smooth_row(of_colors(0), 3, around);
    }
    if (inside) {
        for (int r = 4; r < 16; r += 4) smooth_row(of_rows(r), 2, between);
        smooth_row(of_colors(4 * chroma_stride), 2, between);
    }
}

} // namespace openrast::webp
