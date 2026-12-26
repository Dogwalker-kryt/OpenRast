/**
 * @file
 * @brief lossy webp: a key frame of VP8 (RFC 6386), and the way from its colors to those of the screen.
 *
 * everything is computed with whole numbers, and the pixels are the same as with libwebp's defaults ("fancy" upsampling)
 */

#include "webp.hpp"
#include "webp_pixels.hpp"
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
    planes_t picture;
    // of the macroblock that gets decoded, and what is in its blocks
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
            f.filters[s][small] = filter_of(level_between(base + all_more + (small ? small_more : 0), 63), sharpness);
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
        spread_averages(averages, end, f.coefficients);
        from = 1;
    }

    int all = 0;
    const auto block = [&](const int i, const int kind, const int *block_steps, const int first, uint8_t &some_above, uint8_t &some_left) __attribute__((always_inline)) {
        int16_t *out = f.coefficients[i];
        const int end = read_block(r, f.odds[kind], some_above + some_left, block_steps, first, out);
        some_above = some_left = end > first;
        f.content[i] = content_of(end, out[0]);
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

void draw_macroblock(frame_t &f, const macroblock_t &m, const int column, const int row, const bool numbers) {
    const plane_t &luma = f.picture.luma;
    const ptrdiff_t stride = luma.stride;
    uint8_t *to = luma.first + 16 * (row * stride + column);
    if (m.small) {
        // the ones on the right have nothing next to what is above them but the macroblock above that one
        const uint32_t corner = load_4(to - stride + 16);
        for (int i = 0; i < 16; ++i) {
            uint8_t *at = to + 4 * ((i / 4) * stride + i % 4);
            store_4x4(at, stride, guess_small(at, stride, m.luma[i], i % 4 == 3 ? corner : load_4(at - stride + 4)));
            if (numbers) add_luma(at, stride, f.coefficients[i], f.content[i]);
        }
    } else {
        guess_block<16>(to, stride, m.luma[0], column == 0, row == 0);
        for (int i = 0; i < 16 && numbers; ++i) add_luma(to + 4 * ((i / 4) * stride + i % 4), stride, f.coefficients[i], f.content[i]);
    }

    for (int color = 0; color < 2; ++color) {
        const plane_t &plane = f.picture.chroma[color];
        to = plane.first + 8 * (row * plane.stride + column);
        guess_block<8>(to, plane.stride, m.chroma, column == 0, row == 0);
        if (numbers) add_chroma(to, plane.stride, f.coefficients + 16 + 4 * color, f.content + 16 + 4 * color);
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
        const plane_t &plane = f.picture.chroma[color];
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

    const uint8_t *luma = f.picture.luma.first + y * f.picture.luma.stride;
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
    f.picture.create(f.columns, f.rows);
    std::vector<int16_t> scratch(2 * (static_cast<size_t>(f.width) / 2 + 1 + 2 + 32));
    out->width = static_cast<uint32_t>(f.width);
    out->height = static_cast<uint32_t>(f.height);
    out->pixels.resize(static_cast<size_t>(f.width) * static_cast<size_t>(f.height));

    int written = 0;
    const auto finish_row = [&](const std::vector<macroblock_t> &blocks, const int row) {
        for (int column = 0; column < f.columns && f.filtered; ++column) {
            const macroblock_t &m = blocks[static_cast<size_t>(column)];
            smooth_macroblock(f.picture, f.filters[m.segment][m.small], f.simple_filter, m.small || !m.empty, column, row);
        }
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
            uint8_t *end = f.picture.luma.first + (16 * row - 1) * f.picture.luma.stride + 16 * f.columns;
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
