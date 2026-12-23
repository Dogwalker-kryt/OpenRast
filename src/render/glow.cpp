/**
 * @file
 * @brief the glow around everything that is too bright for the screen: blurs of growing size, added up
 */

#include "glow.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "../rasterizer/simd/stores.hpp"
#include "lanes.hpp"
#include "pbr.hpp"
#include "thread_pool.hpp"

namespace openrast {

namespace {

// a texel of the largest of the smaller pictures is so many pixels wide and high
constexpr int32_t SIDE = 4;
constexpr int32_t ROOM_AROUND = 2; // texels beyond the borders of every picture, some of the light of the pixels there belongs to them
constexpr int32_t CHANNELS = 3;
// the numbers in front of the first texel of a row and at least behind the last one, so that 8 at a time can be read and written
constexpr int32_t BEFORE = 8, BEHIND = 24;

// how wide the narrowest and the widest blur are (their standard deviation), as shares of the height of the picture, so that the
// glow looks the same in every size. twice as wide ones get 2^-FALL as much light
constexpr float NARROWEST = 0.003f, WIDEST = 0.12f, FALL = 0.6f;
// and how wide that of the largest picture is, in pixels: that is what sharing the light with its texels and back does
constexpr float FIRST = 0.70710678f * static_cast<float>(SIDE);

// strips of the picture with this many rows of texels are what the threads do one at a time
constexpr int32_t STRIP = 8;
// and in the smaller pictures at least so many numbers, about 10 microseconds
constexpr int32_t PART = 16384;

// less light than that can't be seen: from there on black gets the next color
constexpr float LEAST = 0.5f / (255.0f * 12.92f);
// a pixel that is white counts as if the tone mapping had made it of light about 60 times as bright as the screen
constexpr float BRIGHTEST = 0.999f;

/**
 * @brief the picture made smaller, each is half as wide and high as the one before. the channels lie one after another, row by row
 */
struct level_t {
    float *texels; // the red of the first one, those beyond the borders lie before it
    int32_t width, height;
    int32_t pitch; // from one channel of a row to the next, a multiple of 8. it starts BEFORE numbers in front of the first texel
    float weight;  // how much of the light goes through its blur

    float *row(const int32_t y, const int channel) const { return texels + (static_cast<ptrdiff_t>(y) * CHANNELS + channel) * pitch; }
};

constexpr int MOST_LEVELS = 24;

/**
 * @brief how much a texel that far away, from -1.5 to 1.5 times its size, has to do with a pixel. for every pixel all of them add
 *        up to 1. as a filter it is close to a bell curve (it is the quadratic b-spline), and so is every filter below
 */
__always_inline __m256 share_at(const __m256 distance) {
    const __m256 far = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), distance);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 left = _mm256_max_ps(_mm256_sub_ps(_mm256_set1_ps(1.5f), far), _mm256_setzero_ps());
    const __m256 inner = _mm256_fnmadd_ps(far, far, _mm256_set1_ps(0.75f)), outer = _mm256_mul_ps(_mm256_mul_ps(left, left), half);
    return _mm256_blendv_ps(outer, inner, _mm256_cmp_ps(far, half, _CMP_LT_OQ));
}

/**
 * @brief how much pixels and texels have to do with each other
 */
struct shares_t {
    __m256 across[4];    // of 8 pixels in a row that start at a multiple of 8, with 4 texels: the 2 they lie in and those beside them
    float down[SIDE][3]; // of the rows of pixels in a row of texels, with the one above, that one and the one below
};

shares_t make_shares() {
    static_assert(SIDE == 4, "8 pixels are as wide as 2 texels");
    shares_t out;
    const __m256 middles = _mm256_setr_ps(0.125f, 0.375f, 0.625f, 0.875f, 1.125f, 1.375f, 1.625f, 1.875f);
    for (int i = 0; i < 4; ++i) out.across[i] = share_at(_mm256_sub_ps(middles, _mm256_set1_ps(static_cast<float>(i) - 0.5f)));
    for (int i = 0; i < 3; ++i) {
        alignas(32) float shares[8];
        _mm256_store_ps(shares, share_at(_mm256_sub_ps(middles, _mm256_set1_ps(static_cast<float>(i) - 0.5f))));
        for (int y = 0; y < SIDE; ++y) out.down[y][i] = shares[y];
    }
    return out;
}

__always_inline rgb8_t times(const rgb8_t &c, const __m256 v) { return {_mm256_mul_ps(c.r, v), _mm256_mul_ps(c.g, v), _mm256_mul_ps(c.b, v)}; }
__always_inline rgb8_t plus(const rgb8_t &a, const rgb8_t &b) { return {_mm256_add_ps(a.r, b.r), _mm256_add_ps(a.g, b.g), _mm256_add_ps(a.b, b.b)}; }
__always_inline __m256 peak_of(const rgb8_t &c) { return _mm256_max_ps(c.r, _mm256_max_ps(c.g, c.b)); }
__always_inline rgb8_t to_linear(const rgb8_t &c) { return {srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b)}; }

/**
 * @brief 8 pixels as sRGB values from 0 to 1
 */
__always_inline rgb8_t colors_of(const __m256i pixels) {
    const __m256i low = _mm256_set1_epi32(0xFF);
    const __m256 scale = _mm256_set1_ps(1.0f / 255.0f);
    const auto channel = [&](const __m256i v) { return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, low)), scale); };
    return {channel(_mm256_srli_epi32(pixels, 16)), channel(_mm256_srli_epi32(pixels, 8)), channel(pixels)};
}

/**
 * @brief the light of 8 pixels that the screen can't show
 * @note its color comes from what they look like. at the edge of something bright a pixel is the average of that and something
 *       darker, so it looks darker than light that bright would: as much as is missing of it
 */
__always_inline rgb8_t too_bright(const __m256i pixels) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 more = _mm256_sub_ps(brightness_of(pixels), one);
    const rgb8_t shown = colors_of(pixels);
    const __m256 brightest = _mm256_max_ps(peak_of(shown), _mm256_set1_ps(1.0f / 255.0f));
    const __m256 share = _mm256_min_ps(_mm256_div_ps(brightest, linear_to_srgb(tone_peak(_mm256_add_ps(more, one)))), one);
    const __m256 peak = _mm256_add_ps(_mm256_div_ps(more, share), one);
    const rgb8_t bright = times(shown, _mm256_div_ps(linear_to_srgb(tone_peak(peak)), brightest));
    return times(tone_map_back(to_linear(bright), peak), _mm256_div_ps(more, peak));
}

/**
 * @brief adds light to 8 pixels as if it had been there before the tone mapping
 * @param shown what they look like, linear
 */
__always_inline rgb8_t brighten(const rgb8_t &shown, const rgb8_t &more) {
    const __m256 start = _mm256_set1_ps(TONE_START);

    // the tone mapping leaves everything as it is that isn't bright
    rgb8_t light = shown;
    rgb8_t rest = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256 brightest = peak_of(shown);
    const __m256 is_bright = _mm256_cmp_ps(brightest, start, _CMP_GT_OQ);
    if (_mm256_movemask_ps(is_bright) != 0) {
        const __m256 peak = tone_peak_back(_mm256_min_ps(_mm256_max_ps(brightest, start), _mm256_set1_ps(BRIGHTEST)));
        const rgb8_t before = tone_map_back(shown, peak);
        light = {_mm256_blendv_ps(shown.r, before.r, is_bright), _mm256_blendv_ps(shown.g, before.g, is_bright), _mm256_blendv_ps(shown.b, before.b, is_bright)};
        // other kinds of shading have colors that it never makes, such as a bright yellow without any blue
        const rgb8_t again = tone_map<false>(light);
        rest = {_mm256_sub_ps(shown.r, again.r), _mm256_sub_ps(shown.g, again.g), _mm256_sub_ps(shown.b, again.b)};
    }
    light = plus(light, more);
    if (_mm256_movemask_ps(_mm256_cmp_ps(peak_of(light), start, _CMP_GT_OQ)) != 0) light = tone_map<false>(light);
    return plus(light, rest);
}

/**
 * @brief whether light makes a difference to the color of any of 8 pixels
 * @param shown their colors, as sRGB values
 * @note from one of the 256 values to the next it takes about (0.08 + 0.88 c + 1.3 c^2) / 255 more light, and half of that until it
 *       gets rounded up. what counts here is a third
 */
__always_inline bool can_be_seen(const rgb8_t &shown, const rgb8_t &light) {
    constexpr float SHARE = 0.3f / 255.0f;
    const auto enough = [](const __m256 c, const __m256 v) {
        const __m256 step = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(1.3f * SHARE), c, _mm256_set1_ps(0.88f * SHARE)), c, _mm256_set1_ps(0.0774f * SHARE));
        return _mm256_cmp_ps(v, step, _CMP_GT_OQ);
    };
    return _mm256_movemask_ps(_mm256_or_ps(enough(shown.r, light.r), _mm256_or_ps(enough(shown.g, light.g), enough(shown.b, light.b)))) != 0;
}

/**
 * @brief gathers what is too bright in a row of pixels in a row of texels, and makes all of them opaque
 * @param line the row of texels, from the first one on, and everything behind it. all 0
 * @return which texels got something, from the first up to the second. none if they are the same
 */
std::pair<int32_t, int32_t> gather_row(color_t *pixels, const uint32_t width, const shares_t &shares, const ptrdiff_t pitch, float *line) {
    const auto load = [&](const uint32_t x) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pixels + x)); };
    const __m256i opaque = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
    uint32_t first = width, end = width;
    for (uint32_t x = 0; x < width; x += 8) {
        // few pixels are too bright, so 32 of them are looked at together
        while (x + 32 <= width && !any_too_bright(_mm256_and_si256(_mm256_and_si256(load(x), load(x + 8)), _mm256_and_si256(load(x + 16), load(x + 24))))) x += 32;
        if (x >= width) break;
        const __m256i inside = first_lanes(width - x);
        const bool whole = x + 8 <= width;
        const __m256i eight = _mm256_blendv_epi8(_mm256_set1_epi32(-1), simd::load_lanes(pixels + x, inside, whole), inside);
        if (!any_too_bright(eight)) continue;
        simd::store_lanes(pixels + x, inside, _mm256_or_si256(eight, opaque), whole);

        const rgb8_t light = too_bright(eight);
        const auto add = [&](const int channel, const __m256 v) {
            const __m256 halves = _mm256_hadd_ps(_mm256_hadd_ps(_mm256_mul_ps(v, shares.across[0]), _mm256_mul_ps(v, shares.across[1])),
                                                 _mm256_hadd_ps(_mm256_mul_ps(v, shares.across[2]), _mm256_mul_ps(v, shares.across[3])));
            float *texels = line + channel * pitch + static_cast<ptrdiff_t>(x / SIDE) - 1;
            _mm_storeu_ps(texels, _mm_add_ps(_mm_loadu_ps(texels), _mm_add_ps(_mm256_castps256_ps128(halves), _mm256_extractf128_ps(halves, 1))));
        };
        add(0, light.r);
        add(1, light.g);
        add(2, light.b);
        if (first == width) first = x;
        end = x + 8;
    }
    if (first == width) return {0, 0};
    return {static_cast<int32_t>(first / SIDE) - 1, static_cast<int32_t>(end / SIDE) + 1};
}

/**
 * @brief gives the light of a row of pixels to the 3 rows of texels around it, and makes line 0 again
 * @param texels which ones have some, see gather_row()
 * @param down how much each of the rows gets
 */
void spread_row(float *line, const std::pair<int32_t, int32_t> texels, const ptrdiff_t pitch, const float *down, float *const *rows) {
    // a texel is the average of its pixels, as many as it is wide times as many as it is high
    const __m256 part = _mm256_set1_ps(1.0f / static_cast<float>(SIDE * SIDE));
    for (int channel = 0; channel < CHANNELS; ++channel) {
        for (int32_t x = texels.first; x < texels.second; x += 8) {
            const ptrdiff_t at = channel * pitch + x;
            const __m256 light = _mm256_mul_ps(_mm256_loadu_ps(line + at), part);
            for (int i = 0; i < 3; ++i) _mm256_storeu_ps(rows[i] + at, _mm256_fmadd_ps(light, _mm256_set1_ps(down[i]), _mm256_loadu_ps(rows[i] + at)));
            _mm256_storeu_ps(line + at, _mm256_setzero_ps());
        }
    }
}

/**
 * @brief row y of a level from the one before it. every texel is the average of 4 x 4, the inner ones count 3 times
 * @param line room for one channel of a row of the one before, from its first texel on
 */
void shrink_row(const level_t &from, const level_t &to, const int32_t y, float *line) {
    const auto average = [](const __m256 outer, const __m256 inner) {
        return _mm256_mul_ps(_mm256_fmadd_ps(inner, _mm256_set1_ps(3.0f), outer), _mm256_set1_ps(0.125f));
    };
    for (int channel = 0; channel < CHANNELS; ++channel) {
        const float *rows[4];
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t row = y * 2 - 1 + i;
            rows[i] = row >= -ROOM_AROUND && row < from.height + ROOM_AROUND ? from.row(row, channel) : nullptr;
        }
        for (int32_t x = -BEFORE; x < from.pitch - BEFORE; x += 8) {
            const auto texels = [&](const int i) { return rows[i] ? _mm256_loadu_ps(rows[i] + x) : _mm256_setzero_ps(); };
            _mm256_storeu_ps(line + x, average(_mm256_add_ps(texels(0), texels(3)), _mm256_add_ps(texels(1), texels(2))));
        }
        // 8 texels at a time, of every 4 the first two come from the first 8 numbers and the others from the next
        float *out = to.row(y, channel);
        _mm256_storeu_ps(out - BEFORE, _mm256_setzero_ps());
        int32_t x = -ROOM_AROUND;
        for (; x < to.width + ROOM_AROUND; x += 8) {
            const float *at = line + x * 2 - 1;
            const __m256 a = _mm256_loadu_ps(at), b = _mm256_loadu_ps(at + 8), c = _mm256_loadu_ps(at + 2), d = _mm256_loadu_ps(at + 10);
            constexpr int EVEN = 0x88, ODD = 0xDD;
            const __m256 outer = _mm256_add_ps(_mm256_shuffle_ps(a, b, EVEN), _mm256_shuffle_ps(c, d, ODD));
            const __m256 inner = _mm256_add_ps(_mm256_shuffle_ps(a, b, ODD), _mm256_shuffle_ps(c, d, EVEN));
            _mm256_storeu_ps(out + x, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(average(outer, inner)), _MM_SHUFFLE(3, 1, 2, 0))));
        }
        for (; x < to.pitch - BEFORE; ++x) out[x] = 0.0f;
    }
}

/**
 * @brief row y of a level gets its own share of the light, and adds the next smaller one, with lines between its texels
 */
void grow_row(const level_t &from, const level_t &to, const int32_t y) {
    const auto half = [](const int32_t v) { return (v + 2 * ROOM_AROUND) / 2 - ROOM_AROUND; }; // rounded down, also below 0
    const int32_t row = half(y), beside = row + ((y & 1) != 0 ? 1 : -1);
    const __m256 weight = _mm256_set1_ps(to.weight), quarter = _mm256_set1_ps(0.25f), most = _mm256_set1_ps(0.75f);
    // two texels lie in one of the smaller level, and each has another one closest to it
    const __m256i in = _mm256_setr_epi32(1, 1, 2, 2, 3, 3, 4, 4), next_to = _mm256_setr_epi32(0, 2, 1, 3, 2, 4, 3, 5);
    static_assert(ROOM_AROUND % 2 == 0, "8 texels start with the first one of a pair");
    for (int channel = 0; channel < CHANNELS; ++channel) {
        const float *close = from.row(row, channel), *other = from.row(beside, channel);
        float *out = to.row(y, channel);
        for (int32_t x = -ROOM_AROUND; x < to.width + ROOM_AROUND; x += 8) {
            const int32_t first = half(x) - 1;
            const __m256 between = _mm256_fmadd_ps(_mm256_loadu_ps(close + first), most, _mm256_mul_ps(_mm256_loadu_ps(other + first), quarter));
            const __m256 blurred = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(between, in), most, _mm256_mul_ps(_mm256_permutevar8x32_ps(between, next_to), quarter));
            _mm256_storeu_ps(out + x, _mm256_fmadd_ps(_mm256_loadu_ps(out + x), weight, blurred));
        }
    }
}

/**
 * @brief adds the glow to the rows of pixels that lie in one row of texels
 * @param pixels the first of them
 * @param count how many there are, up to SIDE
 * @param strength of the glow in level
 * @param line room for a row of level, from its first texel on
 * @param lit room for a byte per 8 texels of it, and one more
 */
void shine_on_rows(color_t *pixels, const uint32_t width, const int32_t count, const shares_t &shares, const level_t &level, const int32_t row, const float strength, float *line, uint8_t *lit) {
    // which texels have light that can be seen, a bit for each, the first one is the one in front of the picture
    const int32_t parts = (level.width + 2 + 7) / 8;
    const __m256 least = _mm256_set1_ps(LEAST / strength);
    for (int32_t i = 0; i < parts; ++i) {
        __m256 most = _mm256_setzero_ps();
        for (int32_t y = row - 1; y <= row + 1; ++y) {
            for (int channel = 0; channel < CHANNELS; ++channel) most = _mm256_max_ps(most, _mm256_loadu_ps(level.row(y, channel) + i * 8 - 1));
        }
        lit[i] = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_cmp_ps(most, least, _CMP_GT_OQ)));
    }
    lit[parts] = 0;
    // 8 pixels lie in 2 texels and get light from 4
    const auto has_light = [&](const int32_t eight) { return ((lit[eight / 4] | lit[eight / 4 + 1] << 8) >> (eight % 4 * 2) & 15) != 0; };
    int32_t first = 0, end = level.width / 2;
    while (first < end && !has_light(first)) ++first;
    while (first < end && !has_light(end - 1)) --end;
    if (first == end) return;

    const ptrdiff_t pitch = level.pitch;
    for (int32_t y = 0; y < count; ++y, pixels += width) {
        for (int channel = 0; channel < CHANNELS; ++channel) {
            for (int32_t x = first * 2 - 1; x <= end * 2; x += 8) {
                __m256 light = _mm256_setzero_ps();
                for (int i = 0; i < 3; ++i) light = _mm256_fmadd_ps(_mm256_loadu_ps(level.row(row - 1 + i, channel) + x), _mm256_set1_ps(shares.down[y][i] * strength), light);
                _mm256_storeu_ps(line + channel * pitch + x, light);
            }
        }
        for (int32_t eight = first; eight < end; ++eight) {
            if (!has_light(eight)) continue;
            const float *texels = line + eight * 2 - 1;
            const auto glow = [&](const int channel) {
                __m256 sum = _mm256_setzero_ps();
                for (int i = 0; i < 4; ++i) sum = _mm256_fmadd_ps(_mm256_set1_ps(texels[channel * pitch + i]), shares.across[i], sum);
                return sum;
            };
            const rgb8_t light = {glow(0), glow(1), glow(2)};
            const uint32_t x = static_cast<uint32_t>(eight) * 8;
            const __m256i inside = first_lanes(width - x);
            const bool whole = x + 8 <= width;
            const rgb8_t shown = colors_of(simd::load_lanes(pixels + x, inside, whole));
            if (!can_be_seen(shown, light)) continue;
            const rgb8_t shining = brighten(to_linear(shown), light);
            simd::store_lanes(pixels + x, inside, pack_rgb(linear_to_srgb(shining.r), linear_to_srgb(shining.g), linear_to_srgb(shining.b)), whole);
        }
    }
}

/**
 * @brief calls work(row, thread) for every row of a level, also those beyond its borders
 */
template <typename Work>
void for_all_rows(const level_t &level, thread_pool_t *pool, const Work &work) {
    const int32_t rows = level.height + 2 * ROOM_AROUND, per_part = std::max(PART / (level.pitch * CHANNELS), 1);
    pool->parallel_for(static_cast<size_t>((rows + per_part - 1) / per_part), [&](const size_t part, const unsigned thread) {
        const int32_t first = static_cast<int32_t>(part) * per_part;
        for (int32_t y = first; y < std::min(first + per_part, rows); ++y) work(y - ROOM_AROUND, thread);
    });
}

/**
 * @brief makes room for the smaller pictures, and finds out how much light goes into the blur of each
 * @return how many there are
 */
int make_levels(const uint32_t width, const uint32_t height, glow_buffers_t *buffers, level_t *levels) {
    const auto low = std::log2(NARROWEST), high = std::log2(WIDEST);
    size_t offsets[MOST_LEVELS], size = 0;
    float all = 0.0f;
    int count = 0;
    int32_t w = static_cast<int32_t>((width + 7) / 8) * 2, h = static_cast<int32_t>((height + 3) / 4);
    for (; count < MOST_LEVELS; ++count) {
        // the share of all the light between the widths half an octave below and above that of this one, the first one has
        // everything narrower too
        const float middle = std::log2(FIRST / static_cast<float>(height)) + static_cast<float>(count);
        const float from = count == 0 ? low : std::max(middle - 0.5f, low), to = std::min(middle + 0.5f, high);
        if (count > 0 && (from >= to || (w == 1 && h == 1))) break;
        level_t &level = levels[count];
        level.width = w;
        level.height = h;
        level.pitch = BEFORE + (w + BEHIND + 7) / 8 * 8;
        level.weight = to > from ? std::exp2(-FALL * from) - std::exp2(-FALL * to) : 0.0f;
        all += level.weight;
        offsets[count] = size + static_cast<size_t>(ROOM_AROUND * CHANNELS * level.pitch + BEFORE);
        size += static_cast<size_t>(level.pitch * CHANNELS) * static_cast<size_t>(h + 2 * ROOM_AROUND);
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }
    buffers->texels.resize(size);
    for (int i = 0; i < count; ++i) {
        levels[i].texels = buffers->texels.data() + offsets[i];
        levels[i].weight /= all;
    }
    return count;
}

} // namespace

void add_glow(color_t *pixels, const uint32_t width, const uint32_t height, const float strength, thread_pool_t *pool, glow_buffers_t *buffers) {
    if (width == 0 || height == 0) return;
    level_t levels[MOST_LEVELS];
    const int count = make_levels(width, height, buffers, levels);
    const level_t &largest = levels[0];
    const shares_t shares = make_shares();
    const ptrdiff_t pitch = largest.pitch;
    const size_t numbers = static_cast<size_t>(pitch) * CHANNELS; // of a row
    const auto row_of = [&](const int32_t y) { return pixels + static_cast<size_t>(y) * width; };
    buffers->lines.resize(numbers * pool->size());
    const auto line_of = [&](const unsigned thread) { return buffers->lines.data() + numbers * thread + BEFORE; };

    // every strip gathers its light in rows of texels of its own. some belongs to the last row of the strip above it and the first one
    // of the strip below, that waits in two rows between them until these are done too
    const size_t strips = static_cast<size_t>((largest.height + STRIP - 1) / STRIP);
    const auto first_of = [&](const size_t strip) { return strip == 0 ? -ROOM_AROUND : static_cast<int32_t>(strip) * STRIP; };
    const auto end_of = [&](const size_t strip) { return strip + 1 == strips ? largest.height + ROOM_AROUND : static_cast<int32_t>(strip + 1) * STRIP; };
    const auto clear_rows = [&](const size_t strip) { std::fill(largest.row(first_of(strip), 0) - BEFORE, largest.row(end_of(strip), 0) - BEFORE, 0.0f); };
    buffers->between.resize(numbers * 2 * strips);
    const auto above = [&](const size_t strip) { return buffers->between.data() + numbers * 2 * strip + BEFORE; };
    const auto below = [&](const size_t strip) { return above(strip) + numbers; };
    buffers->found.assign(strips, 0);
    pool->parallel_for(strips, [&](const size_t strip, const unsigned thread) {
        float *line = line_of(thread);
        std::fill_n(line - BEFORE, numbers, 0.0f);
        const int32_t first = static_cast<int32_t>(strip) * STRIP * SIDE;
        for (int32_t y = first; y < std::min(first + STRIP * SIDE, static_cast<int32_t>(height)); ++y) {
            const auto texels = gather_row(row_of(y), width, shares, pitch, line);
            if (texels.first == texels.second) continue;
            if (!buffers->found[strip]) {
                buffers->found[strip] = 1;
                clear_rows(strip);
                std::fill_n(above(strip) - BEFORE, numbers * 2, 0.0f);
            }
            float *rows[3];
            for (int32_t i = 0; i < 3; ++i) {
                const int32_t row = y / SIDE - 1 + i;
                rows[i] = row < first_of(strip) ? above(strip) : row >= end_of(strip) ? below(strip) : largest.row(row, 0);
            }
            spread_row(line, texels, pitch, shares.down[y % SIDE], rows);
        }
    });
    // most pictures have nothing in them that is too bright
    if (std::find(buffers->found.begin(), buffers->found.end(), 1) == buffers->found.end()) return;

    pool->parallel_for(strips, [&](const size_t strip, unsigned) {
        if (!buffers->found[strip]) clear_rows(strip);
        const auto add = [&](const float *light, const int32_t row) {
            float *texels = largest.row(row, 0);
            for (ptrdiff_t i = -BEFORE; i < static_cast<ptrdiff_t>(numbers) - BEFORE; i += 8) _mm256_storeu_ps(texels + i, _mm256_add_ps(_mm256_loadu_ps(texels + i), _mm256_loadu_ps(light + i)));
        };
        if (strip > 0 && buffers->found[strip - 1]) add(below(strip - 1), first_of(strip));
        if (strip + 1 < strips && buffers->found[strip + 1]) add(above(strip + 1), end_of(strip) - 1);
    });

    for (int i = 0; i + 1 < count; ++i) {
        for_all_rows(levels[i + 1], pool, [&](const int32_t y, const unsigned thread) { shrink_row(levels[i], levels[i + 1], y, line_of(thread)); });
    }
    // from the smallest one back to the largest, every one adds its share
    const level_t &smallest = levels[count - 1];
    for (float *v = smallest.row(-ROOM_AROUND, 0) - BEFORE; v < smallest.row(smallest.height + ROOM_AROUND, 0) - BEFORE; ++v) *v *= smallest.weight;
    for (int i = count - 1; i-- > 0;) {
        for_all_rows(levels[i], pool, [&](const int32_t y, unsigned) { grow_row(levels[i + 1], levels[i], y); });
    }

    const size_t bits = static_cast<size_t>(largest.width / 8 + 3 + 63) / 64 * 64;
    buffers->lit.resize(bits * pool->size());
    pool->parallel_for(strips, [&](const size_t strip, const unsigned thread) {
        const int32_t first = static_cast<int32_t>(strip) * STRIP;
        for (int32_t row = first; row < std::min(first + STRIP, largest.height); ++row) {
            shine_on_rows(row_of(row * SIDE), width, std::min(SIDE, static_cast<int32_t>(height) - row * SIDE), shares, largest, row, strength, line_of(thread), buffers->lit.data() + bits * thread);
        }
    });
}

} // namespace openrast
