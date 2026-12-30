#pragma once

/**
 * @file
 * @brief 8 vectors that lie one after the other in memory, side by side in registers
 */

#include "../vector/vec.h"
#include <immintrin.h>

namespace openrast::simd {

struct vec3x8_t {
    __m256 x, y, z;
};

/**
 * @brief the numbers from first to first + 3 in the lower half, and those from second on in the upper one
 */
__always_inline __m256 load_halves(const float *first, const float *second) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(first)), _mm_loadu_ps(second), 1);
}

__always_inline void store_halves(const __m256 v, float *first, float *second) {
    _mm_storeu_ps(first, _mm256_castps256_ps128(v));
    _mm_storeu_ps(second, _mm256_extractf128_ps(v, 1));
}

/**
 * @param v 8 of them
 */
__always_inline vec3x8_t load_vectors8(const vec3f_t *v) {
    const float *f = &v->x;
    const __m256 a = load_halves(f, f + 12);                         // x0 y0 z0 x1, and the same of 4 and 5
    const __m256 b = load_halves(f + 4, f + 16);                     // y1 z1 x2 y2
    const __m256 c = load_halves(f + 8, f + 20);                     // z2 x3 y3 z3
    const __m256 yz = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 2, 1)); // y0 z0 y1 z1
    const __m256 xy = _mm256_shuffle_ps(b, c, _MM_SHUFFLE(2, 1, 3, 2)); // x2 y2 x3 y3
    return {_mm256_shuffle_ps(a, xy, _MM_SHUFFLE(2, 0, 3, 0)), _mm256_shuffle_ps(yz, xy, _MM_SHUFFLE(3, 1, 2, 0)),
            _mm256_shuffle_ps(yz, c, _MM_SHUFFLE(3, 0, 3, 1))};
}

__always_inline void store_vectors8(const vec3x8_t &v, vec3f_t *out) {
    float *f = &out->x;
    const __m256 xy = _mm256_shuffle_ps(v.x, v.y, _MM_SHUFFLE(2, 0, 2, 0)); // x0 x2 y0 y2
    const __m256 yz = _mm256_shuffle_ps(v.y, v.z, _MM_SHUFFLE(3, 1, 3, 1)); // y1 y3 z1 z3
    const __m256 zx = _mm256_shuffle_ps(v.z, v.x, _MM_SHUFFLE(3, 1, 2, 0)); // z0 z2 x1 x3
    store_halves(_mm256_shuffle_ps(xy, zx, _MM_SHUFFLE(2, 0, 2, 0)), f, f + 12);
    store_halves(_mm256_shuffle_ps(yz, xy, _MM_SHUFFLE(3, 1, 2, 0)), f + 4, f + 16);
    store_halves(_mm256_shuffle_ps(zx, yz, _MM_SHUFFLE(3, 1, 3, 1)), f + 8, f + 20);
}

/**
 * @brief x, y and z of 8 vectors
 */
__always_inline vec3x8_t load_vectors8(const vec4f_t *v) {
    const __m256 v04 = load_halves(&v[0].x, &v[4].x), v15 = load_halves(&v[1].x, &v[5].x);
    const __m256 v26 = load_halves(&v[2].x, &v[6].x), v37 = load_halves(&v[3].x, &v[7].x);
    const __m256 even = _mm256_unpacklo_ps(v04, v26), odd = _mm256_unpacklo_ps(v15, v37); // x0 x2 y0 y2 and x1 x3 y1 y3
    return {_mm256_unpacklo_ps(even, odd), _mm256_unpackhi_ps(even, odd), _mm256_unpacklo_ps(_mm256_unpackhi_ps(v04, v26), _mm256_unpackhi_ps(v15, v37))};
}

__always_inline void store_vectors8(const vec3x8_t &v, const __m256 w, vec4f_t *out) {
    const __m256 xy01 = _mm256_unpacklo_ps(v.x, v.y), xy23 = _mm256_unpackhi_ps(v.x, v.y);
    const __m256 zw01 = _mm256_unpacklo_ps(v.z, w), zw23 = _mm256_unpackhi_ps(v.z, w);
    store_halves(_mm256_shuffle_ps(xy01, zw01, _MM_SHUFFLE(1, 0, 1, 0)), &out[0].x, &out[4].x);
    store_halves(_mm256_shuffle_ps(xy01, zw01, _MM_SHUFFLE(3, 2, 3, 2)), &out[1].x, &out[5].x);
    store_halves(_mm256_shuffle_ps(xy23, zw23, _MM_SHUFFLE(1, 0, 1, 0)), &out[2].x, &out[6].x);
    store_halves(_mm256_shuffle_ps(xy23, zw23, _MM_SHUFFLE(3, 2, 3, 2)), &out[3].x, &out[7].x);
}

} // namespace openrast::simd
