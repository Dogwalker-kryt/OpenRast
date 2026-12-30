/**
 * @file
 * @brief building textures and their mip levels
 */

#include "texture.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace openrast {

namespace {

uint32_t average4(const uint32_t a, const uint32_t b, const uint32_t c, const uint32_t d) {
    uint32_t out = 0;
    for (int shift = 0; shift < 32; shift += 8) {
        const uint32_t sum = ((a >> shift) & 0xFF) + ((b >> shift) & 0xFF) + ((c >> shift) & 0xFF) + ((d >> shift) & 0xFF);
        out |= ((sum + 2) / 4) << shift;
    }
    return out;
}

/**
 * @brief average4() of 4 blocks of 2 x 2 texels, 8 in the upper row and 8 below them, as 16 bits per channel
 */
__m256i average_blocks(const __m256i upper, const __m256i lower) {
    const __m256i zero = _mm256_setzero_si256();
    // the texels 0, 1, 4 and 5, and the texels 2, 3, 6 and 7
    const __m256i first = _mm256_add_epi16(_mm256_unpacklo_epi8(upper, zero), _mm256_unpacklo_epi8(lower, zero));
    const __m256i second = _mm256_add_epi16(_mm256_unpackhi_epi8(upper, zero), _mm256_unpackhi_epi8(lower, zero));
    const __m256i sum = _mm256_add_epi16(_mm256_unpacklo_epi64(first, second), _mm256_unpackhi_epi64(first, second));
    return _mm256_srli_epi16(_mm256_add_epi16(sum, _mm256_set1_epi16(2)), 2);
}

/**
 * @brief the average color of 4 texels, where each counts as much as its alpha and a factor say
 * @param otherwise the color when none of them can be seen, with an alpha of 0
 * @return with an alpha of 0
 */
uint32_t average_visible(const uint32_t (&texels)[4], const uint32_t (&factors)[4], const uint32_t otherwise) {
    uint32_t visible = 0;
    for (int i = 0; i < 4; ++i) visible += (texels[i] >> 24) * factors[i];
    if (visible == 0) return otherwise;
    uint32_t out = 0;
    for (int shift = 0; shift < 24; shift += 8) {
        uint32_t sum = 0;
        for (int i = 0; i < 4; ++i) sum += ((texels[i] >> shift) & 0xFF) * (texels[i] >> 24) * factors[i];
        out |= ((sum * 2 + visible) / (visible * 2)) << shift;
    }
    return out;
}

/**
 * @brief the same for 8 times 4 texels. floats are exact enough to round every quotient the same way
 */
__m256i average_visible(const __m256i (&texels)[4], const uint32_t (&factors)[4], const __m256i otherwise) {
    // all products are of 16 bits, which is a lot faster than the multiplication of 32
    __m256i weights[4];
    __m256i visible = _mm256_setzero_si256();
    for (int i = 0; i < 4; ++i) {
        weights[i] = _mm256_madd_epi16(_mm256_srli_epi32(texels[i], 24), _mm256_set1_epi32(static_cast<int>(factors[i])));
        visible = _mm256_add_epi32(visible, weights[i]);
    }
    __m256i out = _mm256_setzero_si256();
    for (int shift = 0; shift < 24; shift += 8) {
        __m256i sum = _mm256_setzero_si256();
        for (int i = 0; i < 4; ++i) {
            const __m256i color = _mm256_and_si256(_mm256_srli_epi32(texels[i], shift), _mm256_set1_epi32(0xFF));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(color, weights[i]));
        }
        const __m256 average = _mm256_div_ps(_mm256_cvtepi32_ps(sum), _mm256_cvtepi32_ps(visible));
        out = _mm256_or_si256(out, _mm256_slli_epi32(_mm256_cvttps_epi32(_mm256_add_ps(average, _mm256_set1_ps(0.5f))), shift));
    }
    return _mm256_blendv_epi8(out, otherwise, _mm256_cmpeq_epi32(visible, _mm256_setzero_si256()));
}

__m256i load8(const uint32_t *texels) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(texels)); }

/**
 * @brief every other one of 16 texels
 * @tparam First 0 from the first on, 1 from the second on
 */
template <int First>
__m256i every_other(const __m256i texels0, const __m256i texels8) {
    // both halves of a register go their own way, so the middle two pairs have to change places
    const __m256 pairs = _mm256_shuffle_ps(_mm256_castsi256_ps(texels0), _mm256_castsi256_ps(texels8), _MM_SHUFFLE(2 + First, First, 2 + First, First));
    return _mm256_permute4x64_epi64(_mm256_castps_si256(pairs), _MM_SHUFFLE(3, 1, 2, 0));
}

/**
 * @brief 2 x 2 texels into 1, for even sizes (a size of 1 stays 1, the clamp repeats the texel)
 * @tparam ByAlpha the more a texel can be seen the more its color counts
 */
template <bool ByAlpha>
void downsample_even(const uint32_t *src, const uint32_t sw, const uint32_t sh, uint32_t *dst, const uint32_t dw, const uint32_t dh) {
    const __m256i alphas = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
    for (uint32_t y = 0; y < dh; ++y) {
        const uint32_t *upper = src + static_cast<size_t>(std::min(y * 2, sh - 1)) * sw;
        const uint32_t *lower = src + static_cast<size_t>(std::min(y * 2 + 1, sh - 1)) * sw;
        uint32_t *out = dst + static_cast<size_t>(y) * dw;
        uint32_t x = 0;
        for (; x + 8 <= dw; x += 8) {
            const __m256i a = load8(upper + x * 2), b = load8(upper + x * 2 + 8), c = load8(lower + x * 2), d = load8(lower + x * 2 + 8);
            const __m256i packed = _mm256_packus_epi16(average_blocks(a, c), average_blocks(b, d));
            __m256i average = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
            // where all of them are solid it is the same average
            if (ByAlpha && !_mm256_testc_si256(_mm256_and_si256(_mm256_and_si256(a, b), _mm256_and_si256(c, d)), alphas)) {
                const __m256i blocks[4] = {every_other<0>(a, b), every_other<1>(a, b), every_other<0>(c, d), every_other<1>(c, d)};
                average = _mm256_or_si256(_mm256_and_si256(average, alphas), average_visible(blocks, {1, 1, 1, 1}, average));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + x), average);
        }
        for (; x < dw; ++x) {
            const uint32_t x0 = std::min(x * 2, sw - 1);
            const uint32_t x1 = std::min(x * 2 + 1, sw - 1);
            out[x] = average4(upper[x0], upper[x1], lower[x0], lower[x1]);
            if (ByAlpha) out[x] = (out[x] & 0xFF000000u) | average_visible({upper[x0], upper[x1], lower[x0], lower[x1]}, {1, 1, 1, 1}, out[x]);
        }
    }
}

/**
 * @brief the source texels one destination texel covers along one axis and how much of each
 */
struct box_taps_t {
    uint32_t first;
    int count;
    float weight[4];
};

/**
 * @brief s texels shrink to d: texel i covers [i * s / d, (i + 1) * s / d), weighted by how much of each texel is inside.
 *        with d = s / 2 rounded down that is at most 3 texels
 */
std::vector<box_taps_t> box_taps(const uint32_t s, const uint32_t d) {
    std::vector<box_taps_t> taps(d);
    for (uint32_t i = 0; i < d; ++i) {
        // in units of 1 / d texel everything is integer
        const uint64_t start = static_cast<uint64_t>(i) * s;
        const uint64_t end = start + s;
        box_taps_t &t = taps[i];
        t.first = static_cast<uint32_t>(start / d);
        t.count = 0;
        for (uint64_t j = t.first; j * d < end && t.count < 4; ++j) {
            const uint64_t covered = std::min(end, (j + 1) * d) - std::max(start, j * d);
            t.weight[t.count++] = static_cast<float>(covered) / static_cast<float>(s);
        }
    }
    return taps;
}

/**
 * @brief area weighted box filter for odd sizes, where 2 x 2 blocks would leave out the last row or column
 * @tparam ByAlpha the more a texel can be seen the more its color counts
 */
template <bool ByAlpha>
void downsample_box(const uint32_t *src, const uint32_t sw, const uint32_t sh, uint32_t *dst, const uint32_t dw, const uint32_t dh) {
    const std::vector<box_taps_t> xs = box_taps(sw, dw);
    const std::vector<box_taps_t> ys = box_taps(sh, dh);
    const auto spread_alpha = [](const __m128 channels) { return _mm_permute_ps(channels, _MM_SHUFFLE(3, 3, 3, 3)); };

    for (uint32_t y = 0; y < dh; ++y) {
        const box_taps_t &ty = ys[y];
        for (uint32_t x = 0; x < dw; ++x) {
            const box_taps_t &tx = xs[x];
            __m128 sum = _mm_setzero_ps(); // of every channel
            __m128 seen = _mm_setzero_ps(); // of every channel, times the alphas
            for (int j = 0; j < ty.count; ++j) {
                const uint32_t *row = src + static_cast<size_t>(ty.first + j) * sw + tx.first;
                for (int i = 0; i < tx.count; ++i) {
                    const __m128 texel = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(row[i]))));
                    const __m128 weight = _mm_set1_ps(ty.weight[j] * tx.weight[i]);
                    sum = _mm_fmadd_ps(weight, texel, sum);
                    if (ByAlpha) seen = _mm_fmadd_ps(_mm_mul_ps(weight, spread_alpha(texel)), texel, seen);
                }
            }
            // the weights of seen add up to the average alpha
            const __m128 alpha = spread_alpha(sum);
            if (ByAlpha && _mm_cvtss_f32(alpha) > 0.0f) sum = _mm_blend_ps(_mm_div_ps(seen, alpha), sum, 0x8);
            // rounded, to bytes, at most 255
            const __m128i words = _mm_packus_epi32(_mm_cvttps_epi32(_mm_add_ps(sum, _mm_set1_ps(0.5f))), _mm_setzero_si128());
            dst[static_cast<size_t>(y) * dw + x] = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(words, words)));
        }
    }
}

/**
 * @brief the texels of one level
 */
struct level_t {
    uint32_t *texels;
    uint32_t w, h;
};

level_t level_of(texture_t *texture, const int level) {
    return {&texture->texels[static_cast<size_t>(texture->level_offset[level])], static_cast<uint32_t>(texture->level_width[level]),
            static_cast<uint32_t>(texture->level_height[level])};
}

/**
 * @brief makes the levels below level 0, each from the one above
 */
template <bool ByAlpha>
void build_levels(texture_t *texture) {
    for (int level = 1; level < texture->levels; ++level) {
        const level_t src = level_of(texture, level - 1);
        const level_t dst = level_of(texture, level);
        const bool even = (src.w == 1 || src.w % 2 == 0) && (src.h == 1 || src.h % 2 == 0);
        if (even) {
            downsample_even<ByAlpha>(src.texels, src.w, src.h, dst.texels, dst.w, dst.h);
        } else {
            downsample_box<ByAlpha>(src.texels, src.w, src.h, dst.texels, dst.w, dst.h);
        }
    }
}

/**
 * @brief gives the texels of a level that can't be seen at all the color of what is next to them: the average of the 4 nearest
 *        texels of the next smaller level, as if it was filtered. each of the 8 texels around one is in one of these 4
 */
void fill_invisible(const level_t &small, const level_t &level, const texture_sampler_t &sampler) {
    constexpr uint32_t FACTORS[4] = {9, 3, 3, 1};
    const __m256i alphas = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
    // the one next to texel p of n that is closer to texel x of the bigger level
    const auto next_to = [](const uint32_t x, const uint32_t p, const uint32_t n, const texture_wrap_t wrap) {
        if (x > p * 2) return p + 1 < n ? p + 1 : (wrap == WRAP_REPEAT ? 0 : p);
        return p > 0 ? p - 1 : (wrap == WRAP_REPEAT ? n - 1 : p);
    };
    for (uint32_t y = 0; y < level.h; ++y) {
        const uint32_t own = std::min(y / 2, small.h - 1);
        const uint32_t *near = small.texels + static_cast<size_t>(own) * small.w;
        const uint32_t *far = small.texels + static_cast<size_t>(next_to(y, own, small.h, sampler.wrap_v)) * small.w;
        uint32_t *row = level.texels + static_cast<size_t>(y) * level.w;
        const auto fill = [&](const uint32_t x) {
            if (row[x] >> 24) return;
            const uint32_t p = std::min(x / 2, small.w - 1), q = next_to(x, p, small.w, sampler.wrap_u);
            row[x] = average_visible({near[p], near[q], far[p], far[q]}, FACTORS, near[p]);
        };

        uint32_t x = 0;
        for (; x < std::min(2u, level.w); ++x) fill(x);
        for (; x / 2 + 7 <= small.w; x += 8) {
            const __m256i texels = load8(row + x);
            const __m256i invisible = _mm256_cmpeq_epi32(_mm256_srli_epi32(texels, 24), _mm256_setzero_si256());
            if (_mm256_testz_si256(invisible, invisible)) continue;
            // from the one to the left of the first on
            const __m256i a = load8(near + x / 2 - 1), b = load8(far + x / 2 - 1);
            const __m256i p = _mm256_setr_epi32(1, 1, 2, 2, 3, 3, 4, 4), q = _mm256_setr_epi32(0, 2, 1, 3, 2, 4, 3, 5);
            const __m256i around[4] = {_mm256_permutevar8x32_epi32(a, p), _mm256_permutevar8x32_epi32(a, q), _mm256_permutevar8x32_epi32(b, p),
                                       _mm256_permutevar8x32_epi32(b, q)};
            __m256i colors = around[0];
            // most of them have nothing around them that can be seen
            if (!_mm256_testz_si256(_mm256_or_si256(a, b), alphas)) colors = average_visible(around, FACTORS, colors);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(row + x), _mm256_blendv_epi8(texels, colors, invisible));
        }
        for (; x < level.w; ++x) fill(x);
    }
}

} // namespace

texture_t texture_build(const image_t &image) {
    // the samplers index level 0 without checks, it must have a texel
    if (image.width == 0 || image.height == 0 || image.pixels.size() != static_cast<size_t>(image.width) * image.height) {
        return texture_white();
    }

    texture_t texture;
    texture.width = image.width;
    texture.height = image.height;

    size_t total = 0;
    uint32_t w = image.width;
    uint32_t h = image.height;
    for (;;) {
        texture.level_offset[texture.levels] = static_cast<int32_t>(total);
        texture.level_width[texture.levels] = static_cast<int32_t>(w);
        texture.level_height[texture.levels] = static_cast<int32_t>(h);
        texture.levels++;
        total += static_cast<size_t>(w) * h;
        if ((w == 1 && h == 1) || texture.levels == TEXTURE_MAX_LEVELS) break;
        w = std::max(1u, w / 2);
        h = std::max(1u, h / 2);
    }

    texture.texels.reserve(total);
    texture.texels.assign(image.pixels.begin(), image.pixels.end());
    texture.texels.resize(total);

    build_levels<false>(&texture);
    return texture;
}

void texture_keep_colors(texture_t *texture) {
    if (texture->levels < 2 || (!(texture->alpha_cutoff > 0.0f) && !texture->see_through)) return;
    const level_t level0 = level_of(texture, 0);
    if (std::all_of(level0.texels, level0.texels + static_cast<size_t>(level0.w) * level0.h, [](const uint32_t p) { return p >> 24 == 255; })) return;

    build_levels<true>(texture);
    // the smallest level first, so that a color gets as far as it has to
    for (int level = texture->levels - 2; level >= 0; --level) fill_invisible(level_of(texture, level + 1), level_of(texture, level), texture->sampler);
}

void texture_keep_coverage(texture_t *texture) {
    // a texel is solid where its alpha (a whole number) reaches k. the same float product as the shaders compare with
    const double cutoff = static_cast<double>(texture->alpha_cutoff * 255.0f);
    if (!(cutoff > 0.0) || cutoff > 255.0 || texture->levels < 2) return;
    const int k = static_cast<int>(std::ceil(cutoff));

    const auto level_texels = [texture](const int level) {
        return static_cast<size_t>(texture->level_width[level]) * static_cast<size_t>(texture->level_height[level]);
    };
    const uint32_t *level0 = texture->texels.data();
    size_t solid = 0;
    for (size_t i = 0; i < level_texels(0); ++i) solid += (level0[i] >> 24) >= static_cast<uint32_t>(k);
    const double coverage = static_cast<double>(solid) / static_cast<double>(level_texels(0));

    for (int level = 1; level < texture->levels; ++level) {
        uint32_t *texels = &texture->texels[static_cast<size_t>(texture->level_offset[level])];
        const size_t n = level_texels(level);
        // at_least[t]: the texels with alpha >= t
        size_t at_least[257] = {};
        for (size_t i = 0; i < n; ++i) ++at_least[texels[i] >> 24];
        for (int t = 255; t >= 0; --t) at_least[t] += at_least[t + 1];

        // the threshold t whose texels come closest to the coverage of level 0, the nearest one to k of those
        const double wanted = coverage * static_cast<double>(n);
        int best = k;
        double best_error = std::fabs(static_cast<double>(at_least[k]) - wanted);
        for (int t = 1; t <= 256; ++t) {
            const double error = std::fabs(static_cast<double>(at_least[t]) - wanted);
            if (error < best_error || (error == best_error && std::abs(t - k) < std::abs(best - k))) {
                best = t;
                best_error = error;
            }
        }
        if (best == k) continue;

        // alpha times scale, rounded: from best up it comes out at least k, below it less than k. at 256 even an
        // alpha of 255 has to stay below k
        const double scale = best == 256 ? (k - 1) / 255.0 : (k - 0.5) / (best - 0.5);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t alpha = static_cast<uint32_t>(std::min(std::lround((texels[i] >> 24) * scale), 255L));
            texels[i] = (texels[i] & 0x00FFFFFFu) | (alpha << 24);
        }
    }
}

float texture_coordinate(const float u, const texture_wrap_t wrap) {
    if (!std::isfinite(u)) return 0.0f;
    if (wrap == WRAP_CLAMP) return std::min(std::max(u, 0.0f), 1.0f);
    if (wrap == WRAP_MIRROR) {
        const float twice = 2.0f * (u * 0.5f - std::floor(u * 0.5f)); // from 0 to 2, the second half goes back
        return twice > 1.0f ? 2.0f - twice : twice;
    }
    return u - std::floor(u);
}

texture_t texture_white() {
    image_t white;
    white.width = 1;
    white.height = 1;
    white.pixels = {0xFFFFFFFFu};
    return texture_build(white);
}

texture_t texture_flat_normal() {
    image_t flat;
    flat.width = 1;
    flat.height = 1;
    flat.pixels = {0xFF8080FFu};
    return texture_build(flat);
}

} // namespace openrast
