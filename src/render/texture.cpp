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
 * @brief 2 x 2 texels into 1, for even sizes (a size of 1 stays 1, the clamp repeats the texel)
 */
void downsample_even(const uint32_t *src, const uint32_t sw, const uint32_t sh, uint32_t *dst, const uint32_t dw, const uint32_t dh) {
    for (uint32_t y = 0; y < dh; ++y) {
        const uint32_t *upper = src + static_cast<size_t>(std::min(y * 2, sh - 1)) * sw;
        const uint32_t *lower = src + static_cast<size_t>(std::min(y * 2 + 1, sh - 1)) * sw;
        uint32_t *out = dst + static_cast<size_t>(y) * dw;
        uint32_t x = 0;
        for (; x + 8 <= dw; x += 8) {
            const auto load = [x](const uint32_t *row, const uint32_t i) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + x * 2 + i)); };
            const __m256i packed = _mm256_packus_epi16(average_blocks(load(upper, 0), load(lower, 0)), average_blocks(load(upper, 8), load(lower, 8)));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + x), _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0)));
        }
        for (; x < dw; ++x) {
            const uint32_t x0 = std::min(x * 2, sw - 1);
            const uint32_t x1 = std::min(x * 2 + 1, sw - 1);
            out[x] = average4(upper[x0], upper[x1], lower[x0], lower[x1]);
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
 */
void downsample_box(const uint32_t *src, const uint32_t sw, const uint32_t sh, uint32_t *dst, const uint32_t dw, const uint32_t dh) {
    const std::vector<box_taps_t> xs = box_taps(sw, dw);
    const std::vector<box_taps_t> ys = box_taps(sh, dh);

    for (uint32_t y = 0; y < dh; ++y) {
        const box_taps_t &ty = ys[y];
        for (uint32_t x = 0; x < dw; ++x) {
            const box_taps_t &tx = xs[x];
            __m128 sum = _mm_setzero_ps(); // of every channel
            for (int j = 0; j < ty.count; ++j) {
                const uint32_t *row = src + static_cast<size_t>(ty.first + j) * sw + tx.first;
                for (int i = 0; i < tx.count; ++i) {
                    const __m128 texel = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(row[i]))));
                    sum = _mm_fmadd_ps(_mm_set1_ps(ty.weight[j] * tx.weight[i]), texel, sum);
                }
            }
            // rounded, to bytes, at most 255
            const __m128i words = _mm_packus_epi32(_mm_cvttps_epi32(_mm_add_ps(sum, _mm_set1_ps(0.5f))), _mm_setzero_si128());
            dst[static_cast<size_t>(y) * dw + x] = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(words, words)));
        }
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

    for (int level = 1; level < texture.levels; ++level) {
        const uint32_t *src = &texture.texels[static_cast<size_t>(texture.level_offset[level - 1])];
        uint32_t *dst = &texture.texels[static_cast<size_t>(texture.level_offset[level])];
        const uint32_t sw = static_cast<uint32_t>(texture.level_width[level - 1]);
        const uint32_t sh = static_cast<uint32_t>(texture.level_height[level - 1]);
        const uint32_t dw = static_cast<uint32_t>(texture.level_width[level]);
        const uint32_t dh = static_cast<uint32_t>(texture.level_height[level]);

        const bool even = (sw == 1 || sw % 2 == 0) && (sh == 1 || sh % 2 == 0);
        if (even) {
            downsample_even(src, sw, sh, dst, dw, dh);
        } else {
            downsample_box(src, sw, sh, dst, dw, dh);
        }
    }

    return texture;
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
