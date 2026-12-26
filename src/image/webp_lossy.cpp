/**
 * @file
 * @brief lossy webp: a key frame of VP8 (RFC 6386), and the way from its colors to those of the screen.
 *
 * everything is computed with whole numbers, and the pixels are the same as with libwebp's defaults ("fancy" upsampling)
 */

#include "webp.hpp"
#include "webp_tables.hpp"
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <vector>

namespace openrast::webp {

namespace {

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

// ---- reading ----

/**
 * @brief reads yes and no answers. how likely a no is has to be known for each, in 256ths: the likelier an answer, the less of the
 *        file it takes
 */
struct bool_reader_t {
    const uint8_t *at = nullptr;
    const uint8_t *end = nullptr;
    uint64_t value = 0;
    uint32_t range = 254;  // one less than it is, from 127 to 254
    int bits = -8;         // how many are left in value besides the 8 the next answer depends on
    bool past_end = false; // zeros follow after the end

    void start(const uint8_t *data, const size_t size) {
        *this = {};
        at = data;
        end = data + size;
    }

    void load() {
        if (end - at >= 8) {
            uint64_t next;
            std::memcpy(&next, at, 8);
            value = value << 56 | __builtin_bswap64(next) >> 8;
            at += 7;
            bits += 56;
            return;
        }
        past_end |= at == end;
        value = value << 8 | (at < end ? *at++ : 0);
        bits += 8;
    }

    __attribute__((always_inline)) bool read(const uint32_t odds) {
        if (__builtin_expect(bits < 0, 0)) load();
        const uint32_t split = range * odds >> 8;
        const uint64_t first_yes = uint64_t{split + 1} << bits;
        const bool yes = value >= first_yes;
        const uint32_t left = yes ? range - split : split + 1;
        if (yes) value -= first_yes;
        const int shift = __builtin_clz(left) - 24;
        range = (left << shift) - 1;
        bits -= shift;
        return yes;
    }

    /**
     * @brief whether a number is negative, both are as likely
     */
    __attribute__((always_inline)) int with_sign(const int number) {
        if (__builtin_expect(bits < 0, 0)) load();
        const uint32_t split = range >> 1;
        const uint64_t first_yes = uint64_t{split + 1} << bits;
        const int64_t yes = -static_cast<int64_t>(value >= first_yes);
        value -= first_yes & static_cast<uint64_t>(yes);
        // range is never 254 here, that is only so before the first answer
        range = (range + static_cast<uint32_t>(yes)) | 1;
        --bits;
        return (number ^ static_cast<int>(yes)) - static_cast<int>(yes);
    }

    uint32_t number(int count) {
        uint32_t n = 0;
        while (count-- > 0) n = n << 1 | static_cast<uint32_t>(read(128));
        return n;
    }

    int signed_number(const int count) {
        const auto n = static_cast<int>(number(count));
        return read(128) ? -n : n;
    }

    int maybe_signed_number(const int count) { return read(128) ? signed_number(count) : 0; }
};

// ---- the picture ----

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
 * @brief 16 x 16 pixels
 */
struct macroblock_t {
    uint8_t luma[16]; // a small_mode_t for every 4 x 4 pixels, or a block_mode_t for all of them in the first
    uint8_t chroma;
    uint8_t segment;
    bool small; // modes for 4 x 4 pixels
    bool empty; // no numbers
};

/**
 * @brief how much the edges between blocks get smoothed
 */
struct filter_t {
    int edge;     // how different the two pixels at an edge may be, for the ones inside of a macroblock. 0: nothing gets smoothed
    int interior; // the same for the pixels next to those
    int variance; // more than this and only the two pixels at the edge change
};

/**
 * @brief whether a block has numbers, for the ones to the right and below: 4 of the brightness, 2 of each color and the one with averages
 */
struct some_t {
    uint8_t luma[4], chroma[2][2], averages;
};

struct frame_t {
    int width = 0, height = 0;  // pixels
    int columns = 0, rows = 0;  // macroblocks
    bool_reader_t modes;        // what kind of blocks there are
    bool_reader_t numbers[8];   // and their numbers. the rows of macroblocks are dealt out to these in turns
    int parts = 1;

    bool segments = false, segment_map = false;
    uint8_t segment_odds[3] = {255, 255, 255};
    steps_t steps[SEGMENTS] = {};
    filter_t filters[SEGMENTS][2] = {}; // the second for macroblocks with modes for 4 x 4 pixels
    bool filtered = false, simple_filter = false;
    bool can_be_empty = false;
    uint32_t empty_odds = 0;
    // for every position in a block, with something for the one after the last
    alignas(64) uint8_t odds[KINDS][16 + 1][CONTEXTS][16] = {};

    std::vector<uint8_t> modes_above; // 4 for every macroblock
    uint8_t modes_left[4] = {};
    std::vector<some_t> some_above;
    some_t some_left = {};
    std::vector<macroblock_t> row, row_before;
    plane_t luma, chroma[2];
    // of the macroblock that gets decoded, and what is in its blocks: 0 nothing, 1 only the average, 2 nothing after the third, 3 more
    alignas(64) int16_t coefficients[24][16] = {};
    uint8_t content[24] = {};
};

// ---- headers ----

constexpr size_t HEADER_SIZE = 10;

bool read_header(frame_t &f, const uint8_t *data, const size_t size, std::string *error) {
    uint32_t width, height;
    if (!lossy_size(data, size, &width, &height)) return fail(error, "bad webp frame header");
    f.width = static_cast<int>(width);
    f.height = static_cast<int>(height);
    f.columns = (f.width + 15) / 16;
    f.rows = (f.height + 15) / 16;

    const size_t first_part = static_cast<size_t>(data[0] | data[1] << 8 | data[2] << 16) >> 5;
    if (first_part > size - HEADER_SIZE) return fail(error, "webp image is cut off");
    bool_reader_t &r = f.modes;
    r.start(data + HEADER_SIZE, first_part);
    r.number(2); // what the colors mean and whether they need to be clamped, nobody uses that

    // groups of macroblocks with a quality of their own
    bool absolute = true;
    int levels[SEGMENTS] = {}, strengths[SEGMENTS] = {};
    f.segments = r.read(128);
    if (f.segments) {
        f.segment_map = r.read(128);
        if (r.read(128)) {
            absolute = r.read(128);
            for (int &level : levels) level = r.maybe_signed_number(7);
            for (int &strength : strengths) strength = r.maybe_signed_number(6);
        }
        if (f.segment_map) {
            for (uint8_t &odds : f.segment_odds) odds = r.read(128) ? static_cast<uint8_t>(r.number(8)) : 255;
        }
    }

    // how edges between blocks get smoothed
    f.simple_filter = r.read(128);
    const auto strength = static_cast<int>(r.number(6)), sharpness = static_cast<int>(r.number(3));
    int all_more = 0, small_more = 0;
    if (r.read(128) && r.read(128)) {
        all_more = r.maybe_signed_number(6); // for key frames. three more are for others
        for (int i = 0; i < 3; ++i) r.maybe_signed_number(6);
        small_more = r.maybe_signed_number(6); // and so are these
        for (int i = 0; i < 3; ++i) r.maybe_signed_number(6);
    }
    f.filtered = strength != 0;
    for (int s = 0; s < SEGMENTS; ++s) {
        const int base = !f.segments ? strength : strengths[s] + (absolute ? 0 : strength);
        for (int small = 0; small < 2; ++small) {
            const int level = level_between(base + all_more + (small ? small_more : 0), 63);
            int interior = level;
            if (sharpness > 0) interior = std::min(interior >> (sharpness > 4 ? 2 : 1), 9 - sharpness);
            interior = std::max(interior, 1);
            f.filters[s][small] = {level == 0 ? 0 : 2 * level + interior, interior, level >= 40 ? 2 : level >= 15 ? 1 : 0};
        }
    }

    // the other parts of the file
    f.parts = 1 << r.number(2);
    const uint8_t *sizes = data + HEADER_SIZE + first_part;
    size_t left = size - HEADER_SIZE - first_part;
    const size_t sizes_size = 3 * static_cast<size_t>(f.parts - 1);
    if (left <= sizes_size) return fail(error, "webp image is cut off");
    const uint8_t *part = sizes + sizes_size;
    left -= sizes_size;
    for (int i = 0; i < f.parts; ++i, sizes += 3) {
        const size_t part_size = i + 1 == f.parts ? left : std::min(left, static_cast<size_t>(sizes[0] | sizes[1] << 8 | sizes[2] << 16));
        f.numbers[i].start(part, part_size);
        part += part_size;
        left -= part_size;
        if (i + 1 == f.parts && part_size == 0) return fail(error, "webp image is cut off");
    }

    const auto level = static_cast<int>(r.number(7));
    int more[5];
    for (int &m : more) m = r.maybe_signed_number(4);
    for (int s = 0; s < SEGMENTS; ++s) f.steps[s] = steps_of(!f.segments ? level : levels[s] + (absolute ? 0 : level), more);

    r.read(128); // whether the odds are for the next frames as well
    for (int kind = 0; kind < KINDS; ++kind) {
        uint8_t bands[BANDS][CONTEXTS][TOKENS];
        for (int band = 0; band < BANDS; ++band) {
            for (int context = 0; context < CONTEXTS; ++context) {
                for (int token = 0; token < TOKENS; ++token) {
                    const bool update = r.read(UPDATE_ODDS.odds[kind][band][context][token]);
                    bands[band][context][token] = update ? static_cast<uint8_t>(r.number(8)) : DEFAULT_ODDS[kind][band][context][token];
                }
            }
        }
        for (int i = 0; i <= 16; ++i) {
            for (int context = 0; context < CONTEXTS; ++context) std::memcpy(f.odds[kind][i][context], bands[BAND[i]][context], TOKENS);
        }
    }
    f.can_be_empty = r.read(128);
    if (f.can_be_empty) f.empty_odds = r.number(8);
    return r.past_end ? fail(error, "webp image is cut off") : true;
}

// ---- macroblocks ----

void read_modes(frame_t &f, const int column, macroblock_t *m) {
    bool_reader_t &r = f.modes;
    m->segment = 0;
    if (f.segment_map) {
        const bool second_half = r.read(f.segment_odds[0]);
        m->segment = static_cast<uint8_t>(second_half ? 2 + r.read(f.segment_odds[2]) : r.read(f.segment_odds[1]));
    }
    m->empty = f.can_be_empty && r.read(f.empty_odds);

    uint8_t *above = &f.modes_above[static_cast<size_t>(column) * 4];
    m->small = !r.read(145);
    if (m->small) {
        for (int y = 0; y < 4; ++y) {
            uint8_t mode = f.modes_left[y];
            for (int x = 0; x < 4; ++x) {
                const uint8_t *odds = SMALL_MODE_ODDS[above[x]][mode];
                int next = 0;
                do next = SMALL_MODE_TREE[next + r.read(odds[next >> 1])];
                while (next > 0);
                mode = static_cast<uint8_t>(-next);
                above[x] = mode;
                m->luma[4 * y + x] = mode;
            }
            f.modes_left[y] = mode;
        }
    } else {
        const uint8_t mode = r.read(156) ? (r.read(128) ? MODE_TRUE_MOTION : MODE_HORIZONTAL) : (r.read(163) ? MODE_VERTICAL : MODE_DC);
        // the first four small modes have the same numbers
        std::memset(above, mode, 4);
        std::memset(f.modes_left, mode, 4);
        m->luma[0] = mode;
    }
    m->chroma = !r.read(142) ? MODE_DC : !r.read(114) ? MODE_VERTICAL : r.read(183) ? MODE_TRUE_MOTION : MODE_HORIZONTAL;
}

/**
 * @brief a number of 2 or more, without its sign
 */
int read_big_number(bool_reader_t &r, const uint8_t *odds) {
    if (!r.read(odds[3])) return !r.read(odds[4]) ? 2 : 3 + r.read(odds[5]);
    if (!r.read(odds[6])) {
        if (!r.read(odds[7])) return 5 + r.read(159);
        const int more = 2 * r.read(165);
        return 7 + more + r.read(145);
    }
    const int high = r.read(odds[8]), kind = 2 * high + r.read(odds[9 + high]);
    int number = 0;
    for (const uint8_t *o = BIG_NUMBER_ODDS[kind]; *o; ++o) number = 2 * number + r.read(*o);
    return number + 3 + (8 << kind);
}

/**
 * @brief the numbers of a block, already times their steps
 * @param at where they begin, 1 when the average is somewhere else
 * @return where they end, at when there are none
 */
__attribute__((always_inline)) inline int read_block(bool_reader_t &r, const uint8_t (*all_odds)[CONTEXTS][16], const int context, const int *steps, int at, int16_t *out) {
    const uint8_t *odds = all_odds[at][context];
    while (at < 16) {
        if (!r.read(odds[0])) return at;
        // zeros. after one there always comes something else, if there is room
        while (!r.read(odds[1])) {
            if (++at == 16) return 16;
            odds = all_odds[at][0];
        }
        const bool big = r.read(odds[2]);
        const int number = big ? read_big_number(r, odds) : 1;
        odds = all_odds[at + 1][1 + big];
        out[ZIGZAG[at]] = static_cast<int16_t>(r.with_sign(number) * steps[at > 0]);
        ++at;
    }
    return 16;
}

/**
 * @brief from 16 averages of blocks back to the first number of each
 */
void add_averages(const int16_t *in, int16_t (*out)[16]) {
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
 * @brief all numbers of a macroblock
 * @return false when there are none
 */
bool read_macroblock(frame_t &f, const macroblock_t &m, bool_reader_t &reader, some_t *above, some_t *left) {
    bool_reader_t r = reader; // in registers
    const steps_t &steps = f.steps[m.segment];
    std::memset(f.coefficients, 0, sizeof(f.coefficients));

    int from = 0;
    if (!m.small) {
        alignas(16) int16_t averages[16] = {};
        const int end = read_block(r, f.odds[KIND_LUMA_DC], above->averages + left->averages, steps.luma_dc, 0, averages);
        above->averages = left->averages = end > 0;
        if (end > 1) {
            add_averages(averages, f.coefficients);
        } else {
            for (int i = 0; i < 16; ++i) f.coefficients[i][0] = static_cast<int16_t>((averages[0] + 3) >> 3);
        }
        from = 1;
    }

    int all = 0;
    const auto block = [&](const int i, const int kind, const int *block_steps, const int first, uint8_t &some_above, uint8_t &some_left) __attribute__((always_inline)) {
        int16_t *out = f.coefficients[i];
        const int end = read_block(r, f.odds[kind], some_above + some_left, block_steps, first, out);
        some_above = some_left = end > first;
        f.content[i] = static_cast<uint8_t>(end > 3 ? 3 : end > 1 ? 2 : out[0] != 0);
        all |= f.content[i];
    };
    const int kind = m.small ? KIND_LUMA_ALL : KIND_LUMA_AC;
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) block(4 * y + x, kind, steps.luma, from, above->luma[x], left->luma[y]);
    }
    for (int color = 0; color < 2; ++color) {
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                block(16 + 4 * color + 2 * y + x, KIND_CHROMA, steps.chroma, 0, above->chroma[color][x], left->chroma[color][y]);
            }
        }
    }
    reader = r;
    return all != 0;
}

// ---- guesses ----

/**
 * @brief 16 x 16 pixels of the brightness or 8 x 8 of a color
 * @param size 16 or 8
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

uint32_t load_4(const uint8_t *from) {
    uint32_t four;
    std::memcpy(&four, from, 4);
    return four;
}

/**
 * @brief 4 x 4 rows of pixels at once
 */
void store_4x4(uint8_t *to, const ptrdiff_t stride, const __m128i pixels) {
    const uint32_t rows[4] = {static_cast<uint32_t>(_mm_cvtsi128_si32(pixels)), static_cast<uint32_t>(_mm_extract_epi32(pixels, 1)),
                              static_cast<uint32_t>(_mm_extract_epi32(pixels, 2)), static_cast<uint32_t>(_mm_extract_epi32(pixels, 3))};
    for (int y = 0; y < 4; ++y) std::memcpy(to + y * stride, &rows[y], 4);
}

__m128i load_4x4(const uint8_t *from, const ptrdiff_t stride) {
    return _mm_setr_epi32(static_cast<int>(load_4(from)), static_cast<int>(load_4(from + stride)), static_cast<int>(load_4(from + 2 * stride)),
                          static_cast<int>(load_4(from + 3 * stride)));
}

/**
 * @param right_above the 4 pixels that come after the 4 above
 */
void guess_small(uint8_t *to, const ptrdiff_t stride, const int mode, const uint32_t right_above) {
    const uint8_t *above = to - stride;
    const uint32_t top = load_4(above);
    const uint32_t left = static_cast<uint32_t>(to[3 * stride - 1]) | static_cast<uint32_t>(to[2 * stride - 1]) << 8 |
                          static_cast<uint32_t>(to[stride - 1]) << 16 | static_cast<uint32_t>(to[-1]) << 24; // from below
    if (mode == SMALL_DC) {
        const __m128i sum = _mm_sad_epu8(_mm_unpacklo_epi32(_mm_cvtsi32_si128(static_cast<int>(top)), _mm_cvtsi32_si128(static_cast<int>(left))), _mm_setzero_si128());
        store_4x4(to, stride, _mm_set1_epi8(static_cast<char>((_mm_cvtsi128_si32(sum) + 4) >> 3)));
        return;
    }
    if (mode == SMALL_TRUE_MOTION) {
        const __m256i across = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_set1_epi32(static_cast<int>(top))), _mm256_set1_epi16(above[-1]));
        const __m128i rows = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(left)), _mm_setr_epi8(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0));
        const __m256i sum = _mm256_add_epi16(across, _mm256_cvtepu8_epi16(rows));
        store_4x4(to, stride, _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)));
        return;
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
    store_4x4(to, stride, _mm_or_si128(shuffle(three, DIRECTION_SHUFFLES.three), shuffle(two, DIRECTION_SHUFFLES.two)));
}

// ---- cosines ----

constexpr int COS = 20091, SIN = 35468; // sqrt(2) * cos(pi / 8) - 1 and sqrt(2) * sin(pi / 8), in 65536ths

/**
 * @brief adds a block of only one number, the average
 */
void add_average(uint8_t *to, const ptrdiff_t stride, const int average) {
    const __m256i sum = _mm256_add_epi16(_mm256_cvtepu8_epi16(load_4x4(to, stride)), _mm256_set1_epi16(static_cast<int16_t>((average + 4) >> 3)));
    store_4x4(to, stride, _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)));
}

/**
 * @brief adds a block of up to three numbers: the average and the slowest waves in both directions
 */
void add_slow(uint8_t *to, const ptrdiff_t stride, const int16_t *in) {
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
 * @brief adds two blocks side by side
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

void add_luma(uint8_t *to, const ptrdiff_t stride, const int16_t *in, const int content) {
    if (content == 3) add_blocks<false>(to, stride, in);
    else if (content == 2) add_slow(to, stride, in);
    else if (content == 1) add_average(to, stride, in[0]);
}

void draw_macroblock(frame_t &f, const macroblock_t &m, const int column, const int row, const bool numbers) {
    const ptrdiff_t stride = f.luma.stride;
    uint8_t *to = f.luma.first + 16 * (row * stride + column);
    if (m.small) {
        // the ones on the right have nothing next to what is above them but the macroblock above that one
        const uint32_t corner = load_4(to - stride + 16);
        for (int i = 0; i < 16; ++i) {
            uint8_t *at = to + 4 * ((i / 4) * stride + i % 4);
            guess_small(at, stride, m.luma[i], i % 4 == 3 ? corner : load_4(at - stride + 4));
            if (numbers) add_luma(at, stride, f.coefficients[i], f.content[i]);
        }
    } else {
        guess_block<16>(to, stride, m.luma[0], column == 0, row == 0);
        for (int i = 0; i < 16 && numbers; ++i) add_luma(to + 4 * ((i / 4) * stride + i % 4), stride, f.coefficients[i], f.content[i]);
    }

    for (int color = 0; color < 2; ++color) {
        const plane_t &plane = f.chroma[color];
        to = plane.first + 8 * (row * plane.stride + column);
        guess_block<8>(to, plane.stride, m.chroma, column == 0, row == 0);
        if (!numbers) continue;
        const uint8_t *content = f.content + 16 + 4 * color;
        const int16_t(*in)[16] = f.coefficients + 16 + 4 * color;
        if (std::max({content[0], content[1], content[2], content[3]}) >= 2) {
            add_blocks<true>(to, plane.stride, in[0]);
            add_blocks<true>(to + 4 * plane.stride, plane.stride, in[2]);
        } else {
            for (int i = 0; i < 4; ++i) {
                if (content[i]) add_average(to + 4 * ((i / 2) * plane.stride + i % 2), plane.stride, in[i][0]);
            }
        }
    }
}

// ---- smoothing the edges between blocks ----

/**
 * @brief the 4 pixels before an edge and the 4 after it, 16 times
 */
struct edge_t {
    __m256i before[4], after[4]; // from the edge outwards, 16 bits each
};

__m256i limited(const __m256i v, const int from, const int to) {
    return _mm256_min_epi16(_mm256_max_epi16(v, _mm256_set1_epi16(static_cast<int16_t>(from))), _mm256_set1_epi16(static_cast<int16_t>(to)));
}
__m256i difference(const __m256i a, const __m256i b) { return _mm256_abs_epi16(_mm256_sub_epi16(a, b)); }
__m256i as_pixels(const __m256i v) { return limited(v, 0, 255); }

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

__m128i pack(const __m256i v) { return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); }
void store_high(uint8_t *to, const __m128i v) { _mm_storeh_pi(reinterpret_cast<__m64 *>(to), _mm_castsi128_ps(v)); }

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

void smooth_macroblock(frame_t &f, const macroblock_t &m, const int column, const int row) {
    const filter_t &filter = f.filters[m.segment][m.small];
    if (filter.edge == 0) return;
    const bool inside = m.small || !m.empty;
    const ptrdiff_t stride = f.luma.stride;
    uint8_t *y = f.luma.first + 16 * (row * stride + column);
    // an edge between macroblocks may be 4 more
    const int limit = filter.edge, limit_around = filter.edge + 4;
    const auto of_columns = [&](const int x) { return places_t{y + x, y + x + 8 * stride, stride}; };
    const auto of_rows = [&](const int r) { return places_t{y + r * stride, y + r * stride + 8, stride}; };

    if (f.simple_filter) {
        const auto around = [&](edge_t &e) __attribute__((always_inline)) { smooth_simple(e, limit_around); };
        const auto between = [&](edge_t &e) __attribute__((always_inline)) { smooth_simple(e, limit); };
        if (column > 0) smooth_column(of_columns(0), around);
        for (int x = 4; x < 16 && inside; x += 4) smooth_column(of_columns(x), between);
        if (row > 0) smooth_row(of_rows(0), 1, around);
        for (int r = 4; r < 16 && inside; r += 4) smooth_row(of_rows(r), 1, between);
        return;
    }
    const ptrdiff_t chroma_stride = f.chroma[0].stride;
    uint8_t *u = f.chroma[0].first + 8 * (row * chroma_stride + column), *v = f.chroma[1].first + 8 * (row * chroma_stride + column);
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

// ---- colors ----

/**
 * @brief writes a row of the picture. a pixel's color is mixed from the four closest ones, 9 : 3 : 3 : 1
 * @param scratch room for the colors of the row, twice columns + 2 numbers and some to spare
 */
void convert_row(const frame_t &f, const int y, int16_t *scratch, uint32_t *out) {
    const int columns = (f.width + 1) / 2, rows = (f.height + 1) / 2;
    const int closer = y / 2, other = std::clamp(y % 2 ? closer + 1 : closer - 1, 0, rows - 1);
    int16_t *mixed[2] = {scratch + 1, scratch + 1 + columns + 1 + 16};
    for (int color = 0; color < 2; ++color) {
        const plane_t &plane = f.chroma[color];
        const uint8_t *a = plane.first + closer * plane.stride, *b = plane.first + other * plane.stride;
        int16_t *to = mixed[color];
        for (int x = 0; x < columns; x += 16) {
            const auto load = [x](const uint8_t *from) { return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(from + x))); };
            const __m256i near = load(a);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(to + x), _mm256_add_epi16(_mm256_add_epi16(near, _mm256_add_epi16(near, near)), load(b)));
        }
        to[-1] = to[0];
        to[columns] = to[columns - 1];
    }

    const uint8_t *luma = f.luma.first + y * f.luma.stride;
    const auto times = [](const __m256i v, const int factor) { return _mm256_mulhi_epu16(v, _mm256_set1_epi16(static_cast<int16_t>(factor))); };
    const auto sixteen = [&](const int x, uint32_t *to) __attribute__((always_inline)) {
        __m256i color[2];
        for (int i = 0; i < 2; ++i) {
            const int16_t *from = mixed[i] + x / 2;
            const __m128i here = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from)), eight = _mm_set1_epi16(8);
            const __m128i base = _mm_add_epi16(_mm_add_epi16(here, _mm_add_epi16(here, here)), eight);
            const __m128i even = _mm_srli_epi16(_mm_add_epi16(base, _mm_loadu_si128(reinterpret_cast<const __m128i *>(from - 1))), 4);
            const __m128i odd = _mm_srli_epi16(_mm_add_epi16(base, _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + 1))), 4);
            color[i] = _mm256_slli_epi16(_mm256_set_m128i(_mm_unpackhi_epi16(even, odd), _mm_unpacklo_epi16(even, odd)), 8);
        }
        const __m256i bright = times(_mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(luma + x))), 8), 19077);
        const __m256i r = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(bright, _mm256_set1_epi16(14234)), times(color[1], 26149)), 6);
        const __m256i g = _mm256_srai_epi16(_mm256_sub_epi16(_mm256_add_epi16(bright, _mm256_set1_epi16(8708)), _mm256_add_epi16(times(color[0], 6419), times(color[1], 13320))), 6);
        // this one needs all 16 bits
        const __m256i b = _mm256_srli_epi16(_mm256_subs_epu16(_mm256_add_epi16(bright, times(color[0], 33050)), _mm256_set1_epi16(17685)), 6);
        const __m256i blue_green = _mm256_or_si256(as_pixels(b), _mm256_slli_epi16(as_pixels(g), 8));
        const __m256i red_alpha = _mm256_or_si256(as_pixels(r), _mm256_set1_epi16(static_cast<int16_t>(0xFF00)));
        const __m256i low = _mm256_unpacklo_epi16(blue_green, red_alpha), high = _mm256_unpackhi_epi16(blue_green, red_alpha);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(to), _mm256_permute2x128_si256(low, high, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(to + 8), _mm256_permute2x128_si256(low, high, 0x31));
    };
    int x = 0;
    for (; x + 16 <= f.width; x += 16) sixteen(x, out + x);
    if (x < f.width) {
        uint32_t last[16];
        sixteen(x, last);
        std::memcpy(out + x, last, static_cast<size_t>(f.width - x) * sizeof(uint32_t));
    }
}

} // namespace

bool lossy_size(const uint8_t *data, const size_t size, uint32_t *width, uint32_t *height) {
    if (size < HEADER_SIZE) return false;
    const bool key_frame = !(data[0] & 1), shown = data[0] & 0x10;
    if (!key_frame || !shown || (data[0] >> 1 & 7) > 3 || data[3] != 0x9D || data[4] != 0x01 || data[5] != 0x2A) return false;
    // the two highest bits say how much bigger it should be shown
    *width = static_cast<uint32_t>(data[6] | data[7] << 8) & 0x3FFF;
    *height = static_cast<uint32_t>(data[8] | data[9] << 8) & 0x3FFF;
    return true;
}

bool lossy_decode(const uint8_t *data, const size_t size, image_t *out, std::string *error) {
    const auto frame = std::make_unique<frame_t>();
    frame_t &f = *frame;
    if (!read_header(f, data, size, error)) return false;
    if (f.width == 0 || f.height == 0) return fail(error, "webp image has no pixels");
    if (uint64_t{static_cast<uint32_t>(f.width)} * static_cast<uint32_t>(f.height) > IMAGE_MAX_PIXELS) return fail(error, "webp image is too big");

    const auto columns = static_cast<size_t>(f.columns);
    f.modes_above.assign(4 * columns, SMALL_DC);
    f.some_above.assign(columns, {});
    f.row.resize(columns);
    f.row_before.resize(columns);
    f.luma.create(16 * f.columns, 16 * f.rows);
    for (plane_t &plane : f.chroma) plane.create(8 * f.columns, 8 * f.rows);
    std::vector<int16_t> scratch(2 * (static_cast<size_t>(f.width) / 2 + 1 + 2 + 32));
    out->width = static_cast<uint32_t>(f.width);
    out->height = static_cast<uint32_t>(f.height);
    out->pixels.resize(static_cast<size_t>(f.width) * static_cast<size_t>(f.height));

    int written = 0;
    const auto finish_row = [&](const std::vector<macroblock_t> &blocks, const int row) {
        for (int column = 0; column < f.columns && f.filtered; ++column) smooth_macroblock(f, blocks[static_cast<size_t>(column)], column, row);
        // the next row still changes the last three of the colors, and those are mixed into the row above them
        const int end = row + 1 == f.rows ? f.height : 16 * (row + 1) - 7;
        for (; written < end; ++written) convert_row(f, written, scratch.data(), &out->pixels[static_cast<size_t>(written) * static_cast<size_t>(f.width)]);
    };
    for (int row = 0; row < f.rows; ++row) {
        std::memset(f.modes_left, SMALL_DC, sizeof(f.modes_left));
        for (int column = 0; column < f.columns; ++column) read_modes(f, column, &f.row[static_cast<size_t>(column)]);
        if (f.modes.past_end) return fail(error, "webp image is cut off");

        if (row > 0) {
            // there is nothing to the right of the last macroblock above
            uint8_t *end = f.luma.first + (16 * row - 1) * f.luma.stride + 16 * f.columns;
            std::memset(end, end[-1], 4);
        }
        bool_reader_t &numbers = f.numbers[row & (f.parts - 1)];
        f.some_left = {};
        for (int column = 0; column < f.columns; ++column) {
            macroblock_t &m = f.row[static_cast<size_t>(column)];
            some_t &above = f.some_above[static_cast<size_t>(column)];
            if (m.empty) {
                // whether the averages have numbers stays as it was where this one has none of its own
                const uint8_t averages[2] = {above.averages, f.some_left.averages};
                above = f.some_left = {};
                if (m.small) {
                    above.averages = averages[0];
                    f.some_left.averages = averages[1];
                }
            } else {
                m.empty = !read_macroblock(f, m, numbers, &above, &f.some_left);
                if (numbers.past_end) return fail(error, "webp image is cut off");
            }
            draw_macroblock(f, m, column, row, !m.empty);
        }
        // guesses are made from pixels that aren't smoothed yet, so the row above had to wait for this one
        if (row > 0) finish_row(f.row_before, row - 1);
        std::swap(f.row, f.row_before);
    }
    finish_row(f.row_before, f.rows - 1);
    return true;
}

} // namespace openrast::webp
