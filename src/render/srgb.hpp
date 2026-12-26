#pragma once

/**
 * @file
 * @brief from the colors of images and screens (sRGB) to linear light and back, 8 numbers at a time
 */

#include <immintrin.h>

#include "../rasterizer/always_inline.h"

namespace openrast {

/**
 * @brief a color as images have it (sRGB, 0 to 1) to linear light, less than 0.06 / 255 off when it gets turned back
 */
__always_inline __m256 srgb_to_linear(const __m256 c) {
    // ((c + 0.055) / 1.055)^2.4 as a polynomial, the minimax fit of what the error means for the sRGB value
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(-0.116767941f), c, _mm256_set1_ps(0.526467067f));
    p = _mm256_fmadd_ps(p, c, _mm256_set1_ps(0.560398698f));
    p = _mm256_fmadd_ps(p, c, _mm256_set1_ps(0.0283985781f));
    p = _mm256_fmadd_ps(p, c, _mm256_set1_ps(0.00104657591f));
    const __m256 toe = _mm256_mul_ps(c, _mm256_set1_ps(1.0f / 12.92f));
    return _mm256_blendv_ps(p, toe, _mm256_cmp_ps(c, _mm256_set1_ps(0.04045f), _CMP_LE_OQ));
}

/**
 * @brief a color of a material as a surface can have it, linear: no surface gives back more light than it gets, so a
 *        channel above 1 counts as 1. nan counts as 0
 */
__always_inline __m256 base_color_to_linear(const __m256 c) {
    return srgb_to_linear(_mm256_min_ps(_mm256_max_ps(c, _mm256_setzero_ps()), _mm256_set1_ps(1.0f)));
}

/**
 * @brief linear light from 0 to 1 to sRGB, less than 0.01 / 255 off
 */
__always_inline __m256 linear_to_srgb(const __m256 v) {
    // 1.055 * v^(1 / 2.4) - 0.055 as a polynomial of v^(1 / 4)
    const __m256 s = _mm256_sqrt_ps(_mm256_sqrt_ps(v));
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.0813299977f), s, _mm256_set1_ps(-0.33550162f));
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(1.12268168f));
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(0.196135842f));
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(-0.0646115346f));
    const __m256 toe = _mm256_mul_ps(v, _mm256_set1_ps(12.92f));
    return _mm256_blendv_ps(p, toe, _mm256_cmp_ps(v, _mm256_set1_ps(0.0031308f), _CMP_LE_OQ));
}

} // namespace openrast
