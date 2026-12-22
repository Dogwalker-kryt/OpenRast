/**
 * @file
 * @brief turning bump (height) maps and normal map files into the tangent space normal maps the shaders read
 */

#include "normal_map.hpp"
#include "lanes.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace openrast {

namespace {

int channel(const uint32_t pixel, const int shift) {
    return static_cast<int>((pixel >> shift) & 0xFF);
}

/**
 * @brief 8 normals as the shaders read them, (0, 0, 1) where one has no length or isn't finite
 */
__m256i encode(const __m256 x, const __m256 y, const __m256 z) {
    const __m256 length = _mm256_sqrt_ps(_mm256_fmadd_ps(z, z, _mm256_fmadd_ps(x, x, _mm256_mul_ps(y, y))));
    const __m256 valid = _mm256_and_ps(_mm256_cmp_ps(length, _mm256_setzero_ps(), _CMP_GT_OQ), _mm256_cmp_ps(length, _mm256_set1_ps(INFINITY), _CMP_LT_OQ));
    // from 1 to 255, rounded to the closest
    const auto byte = [length](const __m256 v) {
        const __m256 scaled = _mm256_fmadd_ps(_mm256_div_ps(v, length), _mm256_set1_ps(127.0f), _mm256_set1_ps(128.0f));
        const __m256i rounded = _mm256_cvttps_epi32(_mm256_add_ps(scaled, _mm256_set1_ps(0.5f)));
        return _mm256_min_epi32(_mm256_max_epi32(rounded, _mm256_set1_epi32(1)), _mm256_set1_epi32(255));
    };
    const __m256i xy = _mm256_or_si256(_mm256_slli_epi32(byte(x), 16), _mm256_slli_epi32(byte(y), 8));
    const __m256i pixels = _mm256_or_si256(_mm256_or_si256(xy, byte(z)), _mm256_set1_epi32(static_cast<int>(0xFF000000u)));
    return _mm256_blendv_epi8(_mm256_set1_epi32(static_cast<int>(0xFF8080FFu)), pixels, _mm256_castps_si256(valid));
}

} // namespace

bool image_is_gray(const image_t &image) {
    for (const uint32_t p : image.pixels) {
        const int r = channel(p, 16);
        const int g = channel(p, 8);
        const int b = channel(p, 0);
        if (std::abs(r - g) > 2 || std::abs(g - b) > 2 || std::abs(r - b) > 2) return false;
    }
    return true;
}

image_t normal_map_from_heights(const image_t &heights, const float multiplier, const bool repeats) {
    image_t out;
    out.width = heights.width;
    out.height = heights.height;
    const size_t count = static_cast<size_t>(heights.width) * heights.height;
    if (count == 0 || heights.pixels.size() != count) return out;

    // heights in texels, from the average of the channels
    const float depth = BUMP_DEPTH_PER_1024_TEXELS / 1024.0f * std::sqrt(static_cast<float>(heights.width) * static_cast<float>(heights.height)) *
                        multiplier;
    std::vector<float> h(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t p = heights.pixels[i];
        h[i] = static_cast<float>(channel(p, 16) + channel(p, 8) + channel(p, 0)) / (3.0f * 255.0f) * depth;
    }

    out.pixels.resize(count);
    const size_t w = heights.width;
    const size_t ht = heights.height;
    std::vector<float> row(w + 2); // with what comes before the first texel and after the last
    for (size_t y = 0; y < ht; ++y) {
        const float *here = &h[y * w];
        const float *up = &h[(y > 0 ? y - 1 : repeats ? ht - 1 : 0) * w];
        const float *down = &h[(y + 1 < ht ? y + 1 : repeats ? 0 : y) * w];
        row[0] = here[repeats ? w - 1 : 0];
        std::copy(here, here + w, row.begin() + 1);
        row[w + 1] = here[repeats ? 0 : w - 1];
        for (size_t x = 0; x < w; x += 8) {
            const __m256i lanes = first_lanes(w - x);
            const __m256 left = _mm256_maskload_ps(&row[x], lanes);
            const __m256 right = _mm256_maskload_ps(&row[x + 2], lanes);
            // the surface rises by these many texels per texel to the right and per texel up (rows go down), and the
            // normal leans the other way
            const __m256 half = _mm256_set1_ps(0.5f);
            const __m256 minus_slope_x = _mm256_mul_ps(_mm256_sub_ps(left, right), half);
            const __m256 minus_slope_up = _mm256_mul_ps(_mm256_sub_ps(_mm256_maskload_ps(down + x, lanes), _mm256_maskload_ps(up + x, lanes)), half);
            _mm256_maskstore_epi32(reinterpret_cast<int *>(&out.pixels[y * w + x]), lanes, encode(minus_slope_x, minus_slope_up, _mm256_set1_ps(1.0f)));
        }
    }
    return out;
}

image_t normal_map_from_normals(const image_t &normals, const float multiplier) {
    image_t out;
    out.width = normals.width;
    out.height = normals.height;
    const size_t count = normals.pixels.size();
    out.pixels.resize(count);
    for (size_t i = 0; i < count; i += 8) {
        const __m256i lanes = first_lanes(count - i);
        const __m256i pixels = _mm256_maskload_epi32(reinterpret_cast<const int *>(&normals.pixels[i]), lanes);
        const auto direction = [pixels](const int shift) {
            const __m256i value = _mm256_and_si256(_mm256_srl_epi32(pixels, _mm_cvtsi32_si128(shift)), _mm256_set1_epi32(0xFF));
            return _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(value, _mm256_set1_epi32(128))), _mm256_set1_ps(127.0f));
        };
        const __m256 scale = _mm256_set1_ps(multiplier);
        const __m256i encoded = encode(_mm256_mul_ps(direction(16), scale), _mm256_mul_ps(direction(8), scale), direction(0));
        _mm256_maskstore_epi32(reinterpret_cast<int *>(&out.pixels[i]), lanes, encoded);
    }
    return out;
}

} // namespace openrast
