#pragma once

/**
 * @file
 * @brief looks at 8 triangles at once, before any of them gets drawn: which side is seen, and which pixels they can cover
 */

#include "triangle_shaded_avx2.hpp"
#include <cmath>

namespace openrast::simd {

/**
 * @brief one corner of 8 triangles, in pixels and snapped with snap_to_subpixel()
 */
struct corners8_t {
    __m256 x, y;
};

/**
 * @brief 8 triangles side by side
 */
struct triangles8_t {
    corners8_t a, b, c;
};

/**
 * @brief loads one corner of 8 triangles
 * @param place called with the number of a triangle from 0 to 7, returns where x is. y comes after it
 */
template <typename Place>
__always_inline corners8_t load_corners8(const Place &place) {
    // both at once into all lanes and a blend: that keeps the one part of the CPU free that can move something between lanes
    const auto everywhere = [&place](const int lane) { return _mm256_castpd_ps(_mm256_broadcast_sd(reinterpret_cast<const double *>(place(lane)))); };
    const auto four = [&everywhere](const int a, const int b, const int c, const int d) {
        return _mm256_blend_ps(_mm256_blend_ps(everywhere(a), everywhere(b), 0x0C), _mm256_blend_ps(everywhere(c), everywhere(d), 0xC0), 0xF0);
    };
    const __m256 even = four(0, 1, 4, 5), odd = four(2, 3, 6, 7);
    return {_mm256_shuffle_ps(even, odd, _MM_SHUFFLE(2, 0, 2, 0)), _mm256_shuffle_ps(even, odd, _MM_SHUFFLE(3, 1, 3, 1))};
}

/**
 * @brief triangle_area_exact() for 8 triangles
 * @param rounded gets a bit for each whose area is off by a bit or two. for the others it is the exact one, rounded once
 * @return their sign is never wrong
 * @note the product of two floats doesn't always fit into a float, but what is missing then does. adding that to the difference leaves
 *       an error that is small compared with it, however close the two products are (W. Kahan)
 */
__always_inline __m256 triangle_areas(const triangles8_t &t, uint32_t *rounded) {
    const __m256 x1 = _mm256_sub_ps(t.b.x, t.a.x), y1 = _mm256_sub_ps(t.b.y, t.a.y);
    const __m256 x2 = _mm256_sub_ps(t.c.x, t.a.x), y2 = _mm256_sub_ps(t.c.y, t.a.y);
    const __m256 second = _mm256_mul_ps(y1, x2);
    const __m256 missing = _mm256_fnmadd_ps(y1, x2, second);
    *rounded = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(missing, _mm256_setzero_ps(), _CMP_NEQ_UQ)));
    return _mm256_add_ps(_mm256_fmsub_ps(x1, y2, second), missing);
}

/**
 * @brief the pixels of 8 triangles, see triangle_pixel_bounds()
 */
struct bounds8_t {
    __m256i min_x, min_y, max_x, max_y;
};

/**
 * @brief triangle_pixel_bounds() for 8 triangles
 * @param empty gets a bit for each that covers no pixel
 */
__always_inline bounds8_t pixel_bounds8(const triangles8_t &t, const pixel_rect_t &rect, const float reach, uint32_t *empty) {
    // whole numbers of subpixels from here on, rounding down is a shift then
    constexpr int STEPS = static_cast<int>(SUBPIXEL_STEPS), SHIFT = 4;
    static_assert(STEPS == 1 << SHIFT);
    const __m256 steps = _mm256_set1_ps(SUBPIXEL_STEPS);
    const float half = 0.5f * SUBPIXEL_STEPS, more = reach * SUBPIXEL_STEPS;
    const __m256 up = _mm256_set1_ps(SUBPIXEL_STEPS - 1.0f - half - more), down = _mm256_set1_ps(more - half);
    const auto pixel = [steps](const __m256 v, const __m256 add) { return _mm256_srai_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(v, steps, add)), SHIFT); };
    const auto first = [&](const __m256 a, const __m256 b, const __m256 c, const int32_t least) {
        return _mm256_max_epi32(pixel(_mm256_min_ps(_mm256_min_ps(a, b), c), up), _mm256_set1_epi32(least));
    };
    const auto last = [&](const __m256 a, const __m256 b, const __m256 c, const int32_t most) {
        return _mm256_min_epi32(pixel(_mm256_max_ps(_mm256_max_ps(a, b), c), down), _mm256_set1_epi32(most));
    };
    const bounds8_t bounds = {first(t.a.x, t.b.x, t.c.x, rect.min_x), first(t.a.y, t.b.y, t.c.y, rect.min_y),
                              last(t.a.x, t.b.x, t.c.x, rect.max_x), last(t.a.y, t.b.y, t.c.y, rect.max_y)};
    const __m256i none = _mm256_or_si256(_mm256_cmpgt_epi32(bounds.min_x, bounds.max_x), _mm256_cmpgt_epi32(bounds.min_y, bounds.max_y));
    *empty = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(none)));
    return bounds;
}

} // namespace openrast::simd
