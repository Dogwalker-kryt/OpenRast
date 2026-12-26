#pragma once

/**
 * @file
 * @brief where 8 pixels look, and other vectors with 8 numbers per axis
 */

#include "../rasterizer/always_inline.h"
#include "../rasterizer/vector/vec.h"
#include <immintrin.h>
#include <cstdint>

namespace openrast {

/**
 * @brief 1 / sqrt(v), good to about 1e-7 of it. 0 gives a big number instead of infinity
 */
__always_inline __m256 inverse_sqrt(const __m256 v) {
    const __m256 x = _mm256_max_ps(v, _mm256_set1_ps(1e-30f));
    const __m256 estimate = _mm256_rsqrt_ps(x);
    // one newton step
    return _mm256_mul_ps(estimate, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.5f)), estimate), estimate, _mm256_set1_ps(1.5f)));
}

/**
 * @brief the middle of the 8 pixels from x on in a row
 */
__always_inline __m256 pixel_middles_x(const int32_t x) {
    return _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), _mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f));
}
__always_inline __m256 pixel_middles_y(const int32_t y) { return _mm256_set1_ps(static_cast<float>(y) + 0.5f); }

__always_inline __m256 dot(const __m256 *a, const __m256 *b) {
    return _mm256_fmadd_ps(a[0], b[0], _mm256_fmadd_ps(a[1], b[1], _mm256_mul_ps(a[2], b[2])));
}

__always_inline void normalize(__m256 *v) {
    const __m256 scale = inverse_sqrt(dot(v, v));
    for (int i = 0; i < 3; ++i) v[i] = _mm256_mul_ps(v[i], scale);
}

/**
 * @brief v[0] + v[1] * x + v[2] * y
 */
__always_inline void at_pixels(const vec3f_t *v, const __m256 x, const __m256 y, __m256 *out) {
    const auto at = [&](const float start, const float right, const float down) {
        return _mm256_fmadd_ps(x, _mm256_set1_ps(right), _mm256_fmadd_ps(y, _mm256_set1_ps(down), _mm256_set1_ps(start)));
    };
    out[0] = at(v[0].x, v[1].x, v[2].x);
    out[1] = at(v[0].y, v[1].y, v[2].y);
    out[2] = at(v[0].z, v[1].z, v[2].z);
}

} // namespace openrast
