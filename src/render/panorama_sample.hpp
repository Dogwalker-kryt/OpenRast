#pragma once

/**
 * @file
 * @brief looking up 8 directions at a time in a panorama
 */

#include "../image/image.hpp"
#include "../rasterizer/simd/loads.hpp"
#include "environment_sample.hpp"
#include <immintrin.h>
#include <cstdint>

namespace openrast {

/**
 * @brief the angle from the x axis to 8 points (x, y), from -pi to pi, less than 0.00002 off. 0 for (0, 0)
 */
__always_inline __m256 angle_of(const __m256 y, const __m256 x) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 ax = _mm256_andnot_ps(sign, x);
    const __m256 ay = _mm256_andnot_ps(sign, y);
    // the arc tangent for the slopes from 0 to 1, a minimax fit. the rest of the circle is that eighth mirrored
    const __m256 slope = _mm256_div_ps(_mm256_min_ps(ax, ay), _mm256_max_ps(_mm256_max_ps(ax, ay), _mm256_set1_ps(1e-30f)));
    const __m256 squared = _mm256_mul_ps(slope, slope);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.0208451077f), squared, _mm256_set1_ps(-0.0851563364f));
    p = _mm256_fmadd_ps(p, squared, _mm256_set1_ps(0.180159286f));
    p = _mm256_fmadd_ps(p, squared, _mm256_set1_ps(-0.330304772f));
    p = _mm256_fmadd_ps(p, squared, _mm256_set1_ps(0.999866307f));
    p = _mm256_mul_ps(p, slope);
    p = _mm256_blendv_ps(p, _mm256_sub_ps(_mm256_set1_ps(1.57079633f), p), _mm256_cmp_ps(ay, ax, _CMP_GT_OQ));
    p = _mm256_blendv_ps(p, _mm256_sub_ps(_mm256_set1_ps(3.14159265f), p), x);
    return _mm256_or_ps(p, _mm256_and_ps(sign, y));
}

/**
 * @brief sum + the colors of 8 pixels of an hdr_image_t * share
 */
__always_inline void add_rgbe(rgb8_t *sum, const __m256i t, const __m256 share) {
    const __m256i mask = _mm256_set1_epi32(0xFF);
    // 2^(exponent - 136), its bits put together. what is too small for a float is 0
    const __m256i exponent = _mm256_max_epi32(_mm256_sub_epi32(_mm256_and_si256(t, mask), _mm256_set1_epi32(136 - 127)), _mm256_setzero_si256());
    const __m256 scale = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23)), share);
    sum->r = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(t, 24)), scale, sum->r);
    sum->g = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(t, 16), mask)), scale, sum->g);
    sum->b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(t, 8), mask)), scale, sum->b);
}

/**
 * @brief where 8 directions are in a panorama, in pixels from the middle of its first one
 * @param panorama as environment_from_panorama() takes it, not empty
 * @param x, y, z any length but 0. nan and lengths of 0 give some place in it
 * @param place x and y
 */
__always_inline void panorama_place(const hdr_image_t &panorama, const __m256 x, const __m256 y, const __m256 z, __m256 (&place)[2]) {
    const float w = static_cast<float>(static_cast<int>(panorama.width)), h = static_cast<float>(static_cast<int>(panorama.height));
    const __m256 azimuth = angle_of(x, _mm256_xor_ps(z, _mm256_set1_ps(-0.0f)));
    const __m256 elevation = angle_of(y, _mm256_sqrt_ps(_mm256_fmadd_ps(x, x, _mm256_mul_ps(z, z))));

    // pixel centers are at +0.5. max(nan, v) is v
    const auto inside = [](const __m256 v, const float size) {
        return _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(-0.5f)), _mm256_set1_ps(size - 0.5f));
    };
    place[0] = inside(_mm256_fmadd_ps(azimuth, _mm256_set1_ps(w * 0.159154943f), _mm256_set1_ps(w * 0.5f - 0.5f)), w);
    place[1] = inside(_mm256_fnmadd_ps(elevation, _mm256_set1_ps(h * 0.318309886f), _mm256_set1_ps(h * 0.5f - 0.5f)), h);
}

/**
 * @brief the light at 8 places in a panorama, blended between the 4 pixels around each one
 * @param place from panorama_place()
 */
__always_inline rgb8_t panorama_at(const hdr_image_t &panorama, const __m256 (&place)[2]) {
    const int width = static_cast<int>(panorama.width), height = static_cast<int>(panorama.height);
    const __m256 px_floor = _mm256_floor_ps(place[0]);
    const __m256 py_floor = _mm256_floor_ps(place[1]);
    const __m256 fx = _mm256_sub_ps(place[0], px_floor);
    const __m256 fy = _mm256_sub_ps(place[1], py_floor);

    // its left and right edge belong together, at the top and the bottom it ends. px_floor is from -1 to width - 1
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i all = _mm256_set1_epi32(width);
    const __m256i last_row = _mm256_set1_epi32(height - 1);
    const __m256i column = _mm256_cvttps_epi32(px_floor);
    const __m256i row = _mm256_cvttps_epi32(py_floor);
    const __m256i left = _mm256_add_epi32(column, _mm256_and_si256(all, _mm256_cmpgt_epi32(_mm256_setzero_si256(), column)));
    const __m256i after = _mm256_add_epi32(left, one);
    const __m256i right = _mm256_andnot_si256(_mm256_cmpeq_epi32(after, all), after);
    const __m256i top = _mm256_mullo_epi32(_mm256_max_epi32(row, _mm256_setzero_si256()), all);
    const __m256i bottom = _mm256_mullo_epi32(_mm256_min_epi32(_mm256_add_epi32(row, one), last_row), all);

    // how much each of the 4 pixels counts
    const __m256 low_right = _mm256_mul_ps(fx, fy);
    const __m256 low_left = _mm256_sub_ps(fy, low_right);
    const __m256 high_right = _mm256_sub_ps(fx, low_right);
    const __m256 high_left = _mm256_sub_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), fy), high_right);
    rgb8_t sum = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    // two pixels next to each other are one load, which is what all lanes have nearly everywhere
    const bool wraps = !openrast::simd::all_lanes(_mm256_cmpgt_epi32(right, left));
    const auto add = [&](const __m256i start, const __m256 left_share, const __m256 right_share) {
        const uint32_t *pixels = panorama.pixels.data();
        const __m256i first = _mm256_add_epi32(start, left);
        openrast::simd::two8_t two;
        if (wraps) two = {openrast::simd::load8(pixels, first), openrast::simd::load8(pixels, _mm256_add_epi32(start, right))};
        else two = openrast::simd::load8_twice(pixels, first);
        add_rgbe(&sum, two.first, left_share);
        add_rgbe(&sum, two.second, right_share);
    };
    add(top, high_left, high_right);
    add(bottom, low_left, low_right);
    return sum;
}

/**
 * @brief the light of a panorama from 8 directions, see panorama_place()
 */
__always_inline rgb8_t panorama_sample(const hdr_image_t &panorama, const __m256 x, const __m256 y, const __m256 z) {
    __m256 place[2];
    panorama_place(panorama, x, y, z, place);
    return panorama_at(panorama, place);
}

} // namespace openrast
