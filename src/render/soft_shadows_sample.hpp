#pragma once

/**
 * @file
 * @brief looking up 8 places at a time in soft shadows
 */

#include "../rasterizer/simd/loads.hpp"
#include "soft_shadows.hpp"
#include <immintrin.h>
#include <cstddef>
#include <cstdint>

namespace openrast {

// surfaces this close to the ground (in steps of the grid) that face up are a part of it
constexpr float SOFT_FLOOR_HEIGHT = 0.02f;
constexpr float SOFT_FLOOR_UP = 0.99f; // the least y of their normal

/**
 * @brief what looking up soft_shadows_t takes that is the same for all pixels. places are counted in points of its grid,
 *        from the first one
 */
struct soft_lookup_t {
    const float *points = nullptr;  // null = there are no soft shadows
    const float *bounced = nullptr; // null = there is no light from other surfaces
    // the pixel at view[0] + view[1] * x + view[2] * y (pbr_frame_t::view) and its distance ahead of the camera lies at
    // camera - view * distance
    vec3f_t camera = {};
    vec3f_t view[3] = {};
    // turning a direction in the environment by this around the y axis gives it in world space
    float turn_cos = 1.0f, turn_sin = 0.0f;
    vec3f_t last = {};      // the last point along x, y and z
    int row = 0, layer = 0; // from a point to the next one along y and z

    const uint16_t *ground = nullptr; // null = there is no ground
    float height = 0.0f;         // of the ground
    struct {
        float scale, x, z; // the value for the place p is at p * scale + (x, z)
    } squares[SOFT_SQUARES] = {};
};

/**
 * @brief where 8 places are between the points of the grid
 */
struct soft_places8_t {
    alignas(32) int32_t first[8]; // the point before each along all three axes
    // how much the next point along x counts, and the 4 rows: this one, the next along y, along z, along both
    alignas(32) float right[8];
    alignas(32) float shares[4][8];
};

/**
 * @param x, y, z anything. outside of the grid they count as on its border
 */
__always_inline soft_places8_t soft_places(const soft_lookup_t &soft, const __m256 x, const __m256 y, const __m256 z) {
    const __m256 one = _mm256_set1_ps(1.0f);
    // the point before a place along an axis, and how far behind that it is. max(nan, 0) is 0
    const auto cell = [&one](const __m256 v, const float last, __m256 *first) {
        const __m256 end = _mm256_set1_ps(last);
        const __m256 inside = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), end);
        *first = _mm256_min_ps(_mm256_floor_ps(inside), _mm256_sub_ps(end, one));
        return _mm256_sub_ps(inside, *first);
    };
    __m256 x0, y0, z0;
    const __m256 fx = cell(x, soft.last.x, &x0);
    const __m256 fy = cell(y, soft.last.y, &y0);
    const __m256 fz = cell(z, soft.last.z, &z0);
    const __m256i point = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_cvttps_epi32(x0), _mm256_mullo_epi32(_mm256_cvttps_epi32(y0), _mm256_set1_epi32(soft.row))),
        _mm256_mullo_epi32(_mm256_cvttps_epi32(z0), _mm256_set1_epi32(soft.layer)));

    const __m256 before_y = _mm256_sub_ps(one, fy);
    const __m256 before_z = _mm256_sub_ps(one, fz);
    soft_places8_t out;
    _mm256_store_si256(reinterpret_cast<__m256i *>(out.first), point);
    _mm256_store_ps(out.right, fx);
    _mm256_store_ps(out.shares[0], _mm256_mul_ps(before_y, before_z));
    _mm256_store_ps(out.shares[1], _mm256_mul_ps(fy, before_z));
    _mm256_store_ps(out.shares[2], _mm256_mul_ps(before_y, fz));
    _mm256_store_ps(out.shares[3], _mm256_mul_ps(fy, fz));
    return out;
}

/**
 * @brief the points around 8 places, blended
 * @tparam FOURS a point has so many times 4 numbers, 2 or 3
 * @param out each of these numbers for the 8 places
 */
template <size_t FOURS>
__always_inline void soft_blend(const soft_lookup_t &soft, const float *points, const soft_places8_t &places, __m256 (&out)[FOURS][4]) {
    static_assert(FOURS == 2 || FOURS == 3, "8 numbers in one register, and 4 more in half of one");
    constexpr ptrdiff_t COUNT = ptrdiff_t{FOURS} * 4;
    // place by place with single loads, gathers are slower
    const ptrdiff_t starts[4] = {0, soft.row * COUNT, soft.layer * COUNT, (soft.row + soft.layer) * COUNT};
    __m256 eights[8];
    __m128 fours[8];
    for (int p = 0; p < 8; ++p) {
        const float *first = points + places.first[p] * COUNT;
        __m256 left = _mm256_setzero_ps(), right = _mm256_setzero_ps();
        __m128 left_four = _mm_setzero_ps(), right_four = _mm_setzero_ps();
        for (int r = 0; r < 4; ++r) {
            const float *point = first + starts[r];
            const __m256 share = _mm256_broadcast_ss(&places.shares[r][p]);
            left = _mm256_fmadd_ps(share, _mm256_loadu_ps(point), left);
            right = _mm256_fmadd_ps(share, _mm256_loadu_ps(point + COUNT), right);
            if constexpr (FOURS == 3) {
                left_four = _mm_fmadd_ps(_mm256_castps256_ps128(share), _mm_loadu_ps(point + 8), left_four);
                right_four = _mm_fmadd_ps(_mm256_castps256_ps128(share), _mm_loadu_ps(point + COUNT + 8), right_four);
            }
        }
        const __m256 next = _mm256_broadcast_ss(&places.right[p]);
        eights[p] = _mm256_fmadd_ps(next, _mm256_sub_ps(right, left), left);
        if constexpr (FOURS == 3) fours[p] = _mm_fmadd_ps(_mm256_castps256_ps128(next), _mm_sub_ps(right_four, left_four), left_four);
    }

    // the places 0 to 3 next to 4 to 7, then from the 4 numbers of each place to each number of all places
    for (size_t i = 0; i < FOURS; ++i) {
        __m256 rows[4];
        for (int p = 0; p < 4; ++p) {
            if (i == 0) rows[p] = _mm256_permute2f128_ps(eights[p], eights[p + 4], 0x20);
            if (i == 1) rows[p] = _mm256_permute2f128_ps(eights[p], eights[p + 4], 0x31);
            if constexpr (FOURS == 3) {
                if (i == 2) rows[p] = _mm256_set_m128(fours[p + 4], fours[p]);
            }
        }
        const __m256 low01 = _mm256_unpacklo_ps(rows[0], rows[1]), high01 = _mm256_unpackhi_ps(rows[0], rows[1]);
        const __m256 low23 = _mm256_unpacklo_ps(rows[2], rows[3]), high23 = _mm256_unpackhi_ps(rows[2], rows[3]);
        out[i][0] = _mm256_shuffle_ps(low01, low23, _MM_SHUFFLE(1, 0, 1, 0));
        out[i][1] = _mm256_shuffle_ps(low01, low23, _MM_SHUFFLE(3, 2, 3, 2));
        out[i][2] = _mm256_shuffle_ps(high01, high23, _MM_SHUFFLE(1, 0, 1, 0));
        out[i][3] = _mm256_shuffle_ps(high01, high23, _MM_SHUFFLE(3, 2, 3, 2));
    }
}

/**
 * @brief how much of the light gets to 8 places: [0] + dot([1] to [3], the normal in world space), not clamped. first weighted
 *        by how much light comes from where, then as if it came evenly from everywhere
 */
struct soft_light8_t {
    __m256 shares[2][4];
};

__always_inline soft_light8_t soft_shadows_at(const soft_lookup_t &soft, const soft_places8_t &places) {
    soft_light8_t out;
    static_assert(SOFT_POINT_NUMBERS == 8);
    soft_blend(soft, soft.points, places, out.shares);
    return out;
}

/**
 * @brief the light 8 places get from other surfaces: max([0] + dot([1] to [3], the normal in world space), 0) of every color
 */
struct soft_bounced8_t {
    __m256 colors[3][4];
};

/**
 * @note soft.bounced can't be null
 */
__always_inline soft_bounced8_t soft_bounced_at(const soft_lookup_t &soft, const soft_places8_t &places) {
    soft_bounced8_t out;
    static_assert(SOFT_BOUNCED_NUMBERS == 12);
    soft_blend(soft, soft.bounced, places, out.colors);
    return out;
}

/**
 * @brief how much of its light gets to 8 places on the ground, from 0 to 1
 * @param values soft_shadows_t::ground_light or something just like it
 * @param x, z anything, everything beyond the squares has all the light
 */
__always_inline __m256 soft_shadows_on_ground(const soft_lookup_t &soft, const uint16_t *values, const __m256 x, const __m256 z) {
    const auto place = [](const __m256 v, const float scale, const float start) { return _mm256_fmadd_ps(v, _mm256_set1_ps(scale), _mm256_set1_ps(start)); };
    const __m256 fine_x = place(x, soft.squares[0].scale, soft.squares[0].x);
    const __m256 fine_z = place(z, soft.squares[0].scale, soft.squares[0].z);
    const __m256 wide_x = place(x, soft.squares[1].scale, soft.squares[1].x);
    const __m256 wide_z = place(z, soft.squares[1].scale, soft.squares[1].z);
    constexpr float FINE = static_cast<float>(SOFT_SQUARE_SIZES[0]), WIDE = static_cast<float>(SOFT_SQUARE_SIZES[1]);
    const __m256 is_fine = _mm256_and_ps(_mm256_cmp_ps(_mm256_min_ps(fine_x, fine_z), _mm256_setzero_ps(), _CMP_GE_OQ),
                                         _mm256_cmp_ps(_mm256_max_ps(fine_x, fine_z), _mm256_set1_ps(FINE - 1.0f), _CMP_LE_OQ));

    // the border of the wide square has all the light, so everything beyond it can count as on the border
    const __m256 size = _mm256_blendv_ps(_mm256_set1_ps(WIDE), _mm256_set1_ps(FINE), is_fine);
    const __m256 one = _mm256_set1_ps(1.0f);
    const auto cell = [&](const __m256 v, __m256 *first) {
        const __m256 end = _mm256_sub_ps(size, one);
        const __m256 inside = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), end);
        *first = _mm256_min_ps(_mm256_floor_ps(inside), _mm256_sub_ps(end, one));
        return _mm256_sub_ps(inside, *first);
    };
    __m256 x0, z0;
    const __m256 fx = cell(_mm256_blendv_ps(wide_x, fine_x, is_fine), &x0);
    const __m256 fz = cell(_mm256_blendv_ps(wide_z, fine_z, is_fine), &z0);
    const __m256 start = _mm256_andnot_ps(is_fine, _mm256_set1_ps(FINE * FINE));
    const __m256i first = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_fmadd_ps(z0, size, x0), start));

    // two values next to each other are 32 bits
    const auto row = [&](const __m256i index) {
        const __m256i two = openrast::simd::load8<sizeof(uint16_t)>(values, index);
        const __m256 a = _mm256_cvtepi32_ps(_mm256_and_si256(two, _mm256_set1_epi32(0xFFFF)));
        const __m256 b = _mm256_cvtepi32_ps(_mm256_srli_epi32(two, 16));
        return _mm256_fmadd_ps(_mm256_sub_ps(b, a), fx, a);
    };
    const __m256 top = row(first);
    const __m256 bottom = row(_mm256_add_epi32(first, _mm256_cvttps_epi32(size)));
    return _mm256_min_ps(_mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(bottom, top), fz, top), _mm256_set1_ps(1.0f / 65535.0f)), one);
}

} // namespace openrast
